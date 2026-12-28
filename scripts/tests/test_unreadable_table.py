r"""
test_unreadable_table.py — offline checks: a table that could not be read is never saved over.

On 13 Nov 2026 Drive refused ONE read of processing_queue.parquet. The loader answered with an
empty table, the backfill added its new rows and saved that: 40,325 rows became 366, and for five
weeks documents that had been summarised were downloaded and read again.

The real Google client runs here against a Drive kept in memory (FakeDrive answers its HTTP
calls), so a refused read travels the same path as that day. No network, no waiting.

  1. every loader with its saver: refused for good, refused for a moment, missing, corrupt
  2. the jobs themselves: backfill, live ingest, annual-report / rating / concall readers, deep dive
  3. best-effort notes never stop a job, and never wipe their table either
  4. an annual report whose summary is already saved is recorded as done, not downloaded again

Run:
    python scripts/tests/test_unreadable_table.py
Exit code = number of failures.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import urllib.parse
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
os.environ.setdefault("GDRIVE_FOLDER_ID", "ROOT")

import httplib2                                   # noqa: E402
import pandas as pd                               # noqa: E402
from googleapiclient.discovery import build       # noqa: E402
from googleapiclient.errors import HttpError      # noqa: E402

import _extractor_base as base                    # noqa: E402
import backfill_company_docs as bcd               # noqa: E402
import cleanup_company_docs as cleanup             # noqa: E402
import company_deep_report as dive                # noqa: E402
import drive_io                                   # noqa: E402
import extract_annual_report as reader_ar         # noqa: E402
import extract_concall as reader_cc               # noqa: E402
import extract_rating as reader_rt                # noqa: E402
import ingest_company_docs as ingest              # noqa: E402
import provider_router                            # noqa: E402
import run_backfill as rb                         # noqa: E402
from backfill_coverage import build_coverage      # noqa: E402

TRACKER, FACTS = "processing_queue.parquet", "quarterly_facts.parquet"
SAVED, USAGE = "doc_reports.parquet", "gemini_usage.parquet"
PAGECHECK, SEEDS = "backfill_pagecheck.parquet", "drhp_seeds.parquet"
_FAILS: list[str] = []
SLEPT: list[float] = []
drive_io.time.sleep = SLEPT.append                # drive_call's waits, recorded instead of waited


def check(label, ok, extra=""):
    ok = bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {extra}" if extra and not ok else ""))
    if not ok:
        _FAILS.append(label)


class FakeDrive:
    """Google Drive in memory. It is the `http` object of the REAL client, so queries, uploads,
    chunked downloads and HttpErrors are the library's own."""

    _made = 0

    def __init__(self, **tables):
        FakeDrive._made += 1
        self.items: dict[str, dict] = {}
        self.seen: dict[tuple, int] = {}          # (kind, name) -> requests so far
        self.no: dict[tuple, tuple] = {}          # (kind, name) -> (refuse after, how many)
        self.api = build("drive", "v3", http=self, cache_discovery=False, static_discovery=True)
        self.root = f"root{FakeDrive._made}"      # own ids: one test never sees another's notes
        self.repo = self.put(self.root, "company_repo")
        self.index = self.put(self.repo, "_index")
        os.environ["GDRIVE_FOLDER_ID"] = self.root
        for name, frame in tables.items():
            self.put(self.index, f"{name}.parquet", frame)

    # ---- set-up and inspection
    def put(self, parent, name, data=None) -> str:
        if isinstance(data, pd.DataFrame):
            data = data.to_parquet(index=False)
        fid = f"f{FakeDrive._made}x{len(self.items)}"
        self.items[fid] = {"name": name, "parent": parent, "data": data}
        return fid

    def refuse(self, name, kind="read", after=0, times=None):
        """Refuse reads (or lookups) of `name` as Drive does when a minute's quota is used up:
        `after` more go through, then `times` are refused (None = all of them)."""
        self.no[(kind, name)] = (self.seen.get((kind, name), 0) + after, times)

    def answer(self):
        self.no.clear()

    def data(self, name):
        return next((f["data"] for f in self.items.values() if f["name"] == name), None)

    def table(self, name) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.data(name)))

    def pdfs(self) -> list[str]:
        return [f["name"] for f in self.items.values() if f["name"].endswith(".pdf")]

    # ---- the HTTP side
    def _refused(self, kind, name) -> bool:
        n = self.seen[(kind, name)] = self.seen.get((kind, name), 0) + 1
        after, times = self.no.get((kind, name), (n, 0))
        return n > after and (times is None or n <= after + times)

    @staticmethod
    def _reply(data: bytes, status=200):
        return httplib2.Response({"status": status, "content-length": str(len(data))}), data

    def _error(self, status, reason):
        return self._reply(json.dumps({"error": {"code": status, "message": "Quota exceeded for quota metric "
            "'Queries' and limit 'Queries per minute per user' of service 'drive.googleapis.com'.",
            "errors": [{"domain": "usageLimits", "reason": reason, "message": "x"}]}}).encode(), status)

    def request(self, uri, method="GET", body=None, headers=None, **_):
        url = urllib.parse.urlsplit(uri)
        fid = url.path.rsplit("/files", 1)[1].strip("/")
        if method == "GET" and not fid:                            # files().list
            q = dict(urllib.parse.parse_qsl(url.query))["q"]
            m = re.match(r"name='([^']*)' and '([^']*)' in parents", q)
            if not m:
                raise AssertionError(f"unexpected Drive query: {q}")
            if self._refused("lookup", m.group(1)):
                return self._error(403, "rateLimitExceeded")
            return self._reply(json.dumps({"files": [
                {"id": i} for i, f in self.items.items()
                if (f["name"], f["parent"]) == m.groups()]}).encode())
        if method == "GET":                                        # download
            if fid not in self.items:
                return self._error(404, "notFound")
            if self._refused("read", self.items[fid]["name"]):
                return self._error(403, "rateLimitExceeded")
            return self._reply(self.items[fid]["data"])
        if method == "PATCH":                                      # save over a file
            self.items[fid]["data"] = bytes(body)
        elif method == "POST":                                     # new folder, or new file
            kind = headers.get("content-type", "")
            if "boundary" in kind:
                edge = b"--" + re.search(r'boundary="([^"]+)"', kind).group(1).encode()
                meta, data = [p.partition(b"\n\n")[2][:-1] for p in body.split(edge)[1:3]]
            else:
                meta, data = body, None
            meta = json.loads(meta)
            fid = self.put(meta["parents"][0], meta["name"], data)
        else:
            raise AssertionError(f"unexpected {method} {uri}")
        return self._reply(json.dumps({"id": fid}).encode())


# ------------------------------------------------------------------ helpers

def tracker(n=500, **over) -> pd.DataFrame:
    """n finished concalls of five companies, as the tracker holds them."""
    return pd.DataFrame([{**{c: "" for c in base.QUEUE_COLS}, "doc_id": f"old{i}", "key": f"INEOLD{i % 5}",
                          "isin": f"INEOLD{i % 5}", "symbol": f"OLD{i % 5}", "doc_type": "concall", "title": "Transcript",
                          "announcement_date": "2026-08-01", "status": "done", "source": "backfill",
                          "discovered_at": "2026-08-02T00:00:00", "drive_file_id": f"gone{i}", **over}
                         for i in range(n)])


def frame(n, cols, **over) -> pd.DataFrame:
    """n rows of a shared table: names in the name columns, nothing in the rest (those hold numbers)."""
    names = {"isin", "quarter", "source_doc_id", "key", "doc_type", "name", "url", "ts", "last_checked_at"}
    return pd.DataFrame([{**{c: f"{c}{i}" if c in names else None for c in cols}, **over} for i in range(n)])


@contextlib.contextmanager
def patched(mod, **names):
    old = {n: getattr(mod, n) for n in names}
    for n, v in names.items():
        setattr(mod, n, v)
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(mod, n, v)


def run(fn, *args, argv=None):
    """Call fn. -> (why it stopped, or None when it ran to its end; what it printed)"""
    out, argv0 = io.StringIO(), sys.argv
    sys.argv = argv or argv0
    try:
        with contextlib.redirect_stdout(out):
            fn(*args)
        return None, out.getvalue()
    except SystemExit as e:
        return (str(e.code) if e.code else None), out.getvalue()
    finally:
        sys.argv = argv0


NO_WAIT = type("NoWait", (), {"sleep": staticmethod(lambda s: None)})
FREE_LOCK = {"acquire_lock": lambda *a, **k: True, "release_lock": lambda *a, **k: None}


def says_why(msg, name) -> bool:
    """The stop names the table and Google's own reason (the 13 Nov log line was cut before it)."""
    return bool(msg) and name in msg and "rateLimitExceeded" in msg


# ------------------------------------------------------------------ 1. loaders and savers

COLS = ["isin", "quarter", "source_doc_id"]
PAIRS = [
    ("_extractor_base queue", TRACKER,
     lambda d: base.load_queue(d.api, d.index), lambda d, f: base.save_queue(d.api, d.index, f)),
    ("_extractor_base load_parquet", FACTS,
     lambda d: base.load_parquet(d.api, d.index, FACTS, COLS), lambda d, f: base.save_parquet(d.api, d.index, FACTS, f)),
    ("_extractor_base load_table", FACTS,
     lambda d: base.load_table(d.api, d.index, FACTS, COLS), lambda d, f: base.save_parquet(d.api, d.index, FACTS, f)),
    ("extract_concall queue", TRACKER,
     lambda d: reader_cc.load_queue(d.api, d.index), lambda d, f: reader_cc.save_queue(d.api, d.index, f)),
    ("extract_concall tables", FACTS,
     lambda d: reader_cc._load_parquet(d.api, d.index, FACTS, COLS),
     lambda d, f: reader_cc._save_parquet(d.api, d.index, FACTS, f)),
    ("ingest_company_docs queue", TRACKER,
     lambda d: ingest.load_queue(d.api, d.index), lambda d, f: ingest.save_queue(d.api, d.index, f)),
]


def add_and_save(d, load, save):
    """What every job does: read the table, add one row, save it. -> (rows read, stop message)"""
    got = {}

    def job():
        f = load(d)
        got["rows"] = len(f)
        save(d, pd.concat([f, f.head(1) if len(f) else pd.DataFrame([{c: "new" for c in f.columns}])],
                          ignore_index=True))
    return got, run(job)[0]


def test_pairs():
    print("1. every loader with its saver")
    for label, name, load, save in PAIRS:
        def fresh():
            return FakeDrive(**{name[:-8]: tracker() if name == TRACKER else frame(500, COLS)})
        d = fresh()
        d.refuse(name)
        got, stop = add_and_save(d, load, save)
        check(f"{label}: refused for good -> the 500 stored rows stay", len(d.table(name)) == 500, f"{len(d.table(name))} left")
        check("  ... the job stops, naming the table and the reason", says_why(stop, name), stop)
        check("  ... after about a minute of trying (2+5+15+30 s)", sum(SLEPT[-4:]) == 52, SLEPT[-4:])
        check("  ... the loader itself still hands back an empty table", got.get("rows") == 0, got)
        d.answer()
        got, stop = add_and_save(d, load, save)
        check("  ... Drive answers again: saving works again", stop is None and len(d.table(name)) == 501, stop)

        d = fresh()
        d.refuse(name, times=2)
        got, stop = add_and_save(d, load, save)
        check("  refused twice, then fine: nobody notices", stop is None and len(d.table(name)) == 501, f"{stop} {len(d.table(name))}")

        d = FakeDrive()
        got, stop = add_and_save(d, load, save)
        check("  not on Drive yet: created, as before", stop is None and len(d.table(name)) == 1, stop)

        d = FakeDrive()
        d.put(d.index, name, b"PAR1 half a file")
        n = len(SLEPT)
        got, stop = add_and_save(d, load, save)
        check("  a damaged file is left for a person to restore, not saved over",
              d.data(name) == b"PAR1 half a file" and stop and name in stop, stop)
        check("  ... and not retried: it stays damaged", len(SLEPT) == n, SLEPT[n:])

        d = fresh()
        d.refuse(name, kind="lookup", times=5)
        try:
            run(load, d)
            raised = None
        except HttpError as e:
            raised = e
        check("  a lookup refused for good raises, as before", raised is not None)
        check("  ... and a caller that shrugs it off cannot save an empty table",
              says_why(run(save, d, pd.DataFrame(columns=COLS))[0], name) and len(d.table(name)) == 500)

    d = FakeDrive(processing_queue=tracker(), quarterly_facts=frame(500, COLS))
    d.refuse(TRACKER)
    run(ingest.load_queue, d.api, d.index)
    check("read by one script, saved by another in the same job: still refused",
          says_why(run(base.save_queue, d.api, d.index, tracker(1))[0], TRACKER) and len(d.table(TRACKER)) == 500)
    check("the other tables can still be saved",
          run(base.save_parquet, d.api, d.index, FACTS, frame(7, COLS))[0] is None and len(d.table(FACTS)) == 7)
    check("the stop is not an Exception: `except Exception` per document cannot turn it into 'error'",
          hasattr(drive_io, "UnreadableTable") and not issubclass(drive_io.UnreadableTable, Exception))


# ------------------------------------------------------------------ 2. the jobs

def url(symbol, fy):
    return f"https://www.bseindia.com/ar/{symbol}/{fy}.pdf"


def backfill_run(d, reports: dict, *argv, types="annual_report"):
    """run_backfill.main() over {symbol: [fy, ...]}. Only the web is faked.
    -> (why it stopped, printed text, urls downloaded, company pages opened)"""
    got, pages = [], []

    def page(session, symbol, bse_code=""):
        pages.append(symbol)
        ar = "".join(f"<a href='{url(symbol, fy)}'>Financial Year {fy}</a>" if fy != "DRHP" else
                     f"<a href='https://www.sebi.gov.in/filings/public-issues/{symbol}.pdf'>DRHP</a>"
                     for fy in reports[symbol])
        return (f"<div id='documents'><div class='documents annual-reports'>{ar}</div>"
                f"<div class='documents concalls'><ul><li><div>Aug 2026</div>"
                f"<a href='https://x/{symbol}/call.pdf'>Transcript</a></li></ul></div>"
                f"<div class='documents credit-ratings'><a href='https://x/{symbol}/rating.pdf'>"
                f"Rating update 12 Aug 2026 from crisil</a></div></div>")

    def fetch(session, link):
        got.append(link)
        return b"%PDF-1.4", "application/pdf", ".pdf"

    order = [{"symbol": s, "isin": f"INE{s}", "name": s, "tier": "tail"} for s in reports]
    with patched(rb, get_drive=lambda: d.api, build_company_order=lambda *a: order), \
            patched(bcd, screener_session=lambda: None, fetch_company_page=page, fetch_document=fetch, time=NO_WAIT):
        stop, out = run(rb.main, argv=["run_backfill.py", "--types", types, "--years", "10", "--no-lock",
                                       "--sleep", "0", *argv])
    return stop, out, got, pages


class Pool:
    """Gemini, faked: one long answer for every document."""

    def __init__(self, *a, **k):
        self.calls = 0

    def probe_models(self):
        pass

    def call_pdf(self, pdf, prompt):
        self.calls += 1
        return "# Q1 FY27 concall\n\n" + "Revenue grew and the margin held. " * 200, "fake-model"

    def summary(self):
        return {"by_model": {}, "buckets": [{"key_idx": 0, "model": "m", "ok": 1}], "buckets_alive": 1,
                "buckets_dead_today": 0, "buckets_parked": 0, "buckets_total": 1, "elapsed_s": 0}


def test_jobs():
    print("2. the jobs")
    three = {"A": [2024], "B": [2024], "C": [2024]}

    # The run of 13 November: reads 1 and 2 are the run's own, then one per company.
    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER, after=3, times=1)
    stop, out, got, _ = backfill_run(d, three)
    check("backfill, ONE refused read (13 Nov): all 500 rows kept, 3 added",
          stop is None and len(d.table(TRACKER)) == 503, f"{len(d.table(TRACKER))} rows left, stop={stop}")

    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER, after=3)
    stop, out, got, _ = backfill_run(d, three)
    check("backfill, refused for good at the 2nd company: 500 + the 1st company's row stay",
          len(d.table(TRACKER)) == 501, f"{len(d.table(TRACKER))} rows left")
    check("  ... it stops there and downloads nothing it could not record",
          says_why(stop, TRACKER) and got == [url("A", 2024)], f"{stop} {got}")

    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER)
    stop, out, got, pages = backfill_run(d, three)
    check("backfill, refused from the start: stops before opening a company page",
          says_why(stop, TRACKER) and not pages and len(d.table(TRACKER)) == 500, f"{stop} {pages}")

    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER, kind="lookup", after=4)        # the run's own two, company A's read and save; B's read is refused
    n = len(SLEPT)
    stop, out, got, pages = backfill_run(d, three)
    check("backfill, lookups refused half-way: stops at that company, no minute lost on each next one",
          stop and pages == ["A", "B"] and sum(SLEPT[n:]) == 52 and len(d.table(TRACKER)) == 501,
          f"{stop} pages={pages} waited={sum(SLEPT[n:])}")

    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER)
    opened = []
    item = {"doc_id": "n1", "symbol": "NEW", "company_name": "New", "doc_type": "concall", "title": "t",
            "description": "", "announcement_date": datetime.now().date(), "pdf_url": "https://x/n1.pdf"}
    with patched(ingest, get_drive=lambda: d.api, load_portfolio_isins=lambda *a: set(), time=NO_WAIT,
                 screener_session=lambda: None, fetch_feed_page=lambda *a: opened.append(1) or "<html>",
                 parse_feed_html=lambda *a: [dict(item)], download_pdf=lambda *a: b"%PDF-1.4", **FREE_LOCK):
        stop, out = run(ingest.main, argv=["ingest_company_docs.py", "--feed", "concall"])
        check("live ingest: tracker kept, stops before opening a feed",
              len(d.table(TRACKER)) == 500 and says_why(stop, TRACKER) and not opened,
              f"{len(d.table(TRACKER))} rows left, stop={stop}")
        d.answer()
        stop, out = run(ingest.main, argv=["ingest_company_docs.py", "--feed", "concall"])
        check("  ... and the next run picks the document up", stop is None and len(d.table(TRACKER)) == 501, stop)

    # These two save at the end even when they had nothing to do.
    for label, mod in (("annual-report reader", reader_ar), ("rating reader", reader_rt)):
        d = FakeDrive(processing_queue=tracker(), gemini_usage=frame(50, base.GEMINI_USAGE_COLS))
        d.refuse(TRACKER)
        with patched(mod, get_drive=lambda: d.api, load_api_keys=lambda: ["k"],
                     load_portfolio_isins=lambda *a: {"INE1"}, **FREE_LOCK), \
                patched(provider_router, make_extraction_pool=lambda *a, **k: Pool()):
            stop, out = run(mod.main, argv=[mod.__name__ + ".py"])
        check(f"{label} with nothing to read: the tracker is not replaced by an EMPTY one",
              len(d.table(TRACKER)) == 500 and says_why(stop, TRACKER), f"{len(d.table(TRACKER))} rows left, stop={stop}")

    def concall_run(**refusal):
        d = FakeDrive(quarterly_facts=frame(400, reader_cc.QFACTS_COLS))
        pdf = d.put(d.index, "call.pdf", b"%PDF-1.4")
        d.put(d.index, TRACKER, pd.concat([tracker(), tracker(1, doc_id="new1", key="INENEW", isin="INENEW", symbol="NEW",
                                                              status="pending", drive_file_id=pdf)], ignore_index=True))
        d.refuse(FACTS, after=1, **refusal)          # read once at the start; this is the read before the save
        with patched(reader_cc, get_drive=lambda: d.api, load_keys_multi=lambda *a: ["k"], BucketPool=Pool,
                     prime_pool_from_health=lambda *a: None):
            stop, out = run(reader_cc.main, argv=["extract_concall.py", "--backfill", "--no-lock"])
        q = d.table(TRACKER)
        return d, stop, out, str(q[q["doc_id"] == "new1"]["status"].iloc[0])

    d, stop, out, status = concall_run()
    check("concall reader, facts table refused for good: its 400 rows stay", len(d.table(FACTS)) == 400, f"{len(d.table(FACTS))} left")
    check("  ... the concall stays waiting (not 'error', which is never read again)",
          status == "pending" and says_why(stop, FACTS), f"{status} {stop}")
    d, stop, out, status = concall_run(times=2)
    check("  ... refused twice, then fine: summarised as usual",
          (stop, status, len(d.table(FACTS))) == (None, "done", 401), f"{stop} {status} {len(d.table(FACTS))} {out[-300:]}")

    d = FakeDrive(processing_queue=tracker())
    d.refuse(TRACKER)
    freed = []

    class WentOn(Exception):
        pass

    def next_step(*a, **k):
        raise WentOn

    with patched(dive, resolve_isin=lambda *a, **k: ("INE1", "SYM", "Name", ""), _folder_id=lambda *a: d.index,
                 drive_download=next_step), \
            patched(base, acquire_lock=lambda *a, **k: True, release_lock=lambda *a, **k: freed.append(1)), \
            patched(bcd, get_drive=lambda: d.api, screener_session=lambda: None, time=NO_WAIT,
                    fetch_company_page=lambda *a, **k: f"<div id='documents'><div class='documents annual-reports'>"
                                                       f"<a href='{url('SYM', 2024)}'>Financial Year 2024</a></div></div>",
                    fetch_document=lambda *a: (b"%PDF-1.4", "application/pdf", ".pdf")):
        try:
            stop, went_on = run(dive.process_one, d.api, d.root, None, None, None, None, None, "SYM")[0], False
        except WentOn:
            stop, went_on = None, True
    check("deep dive: its document top-up is skipped, the dive itself goes on",
          went_on and freed == [1] and len(d.table(TRACKER)) == 500, f"stop={stop} freed={freed} {len(d.table(TRACKER))} rows left")


# ------------------------------------------------------------------ 3. best-effort notes

def test_notes():
    print("3. best-effort notes: never stop the job, never wipe their table")
    d = FakeDrive(doc_reports=frame(300, base.DOC_REPORT_COLS), gemini_usage=frame(50, base.GEMINI_USAGE_COLS, ts="2099-01-01"))
    d.refuse(SAVED)
    d.refuse(USAGE)
    stop, out = run(base.save_doc_report, d.api, d.index, {"doc_id": "n", "isin": "I", "doc_type": "annual_report"}, "text " * 900)
    check("saving a summary to doc_reports: 300 saved summaries stay, the reader goes on",
          stop is None and len(d.table(SAVED)) == 300, f"{len(d.table(SAVED))} left, stop={stop}")
    check("  ... and the log says so", "doc_reports" in out and "rateLimitExceeded" in out, out)
    stop, out = run(base.persist_gemini_usage, d.api, d.index, Pool().summary(), "concall", "backfill")
    check("usage log: 50 rows stay, the reader goes on", stop is None and len(d.table(USAGE)) == 50, f"{len(d.table(USAGE))} left, stop={stop}")
    d.answer()
    run(base.save_doc_report, d.api, d.index, {"doc_id": "n", "isin": "I", "doc_type": "annual_report"}, "text " * 900)
    check("  ... the next summary is saved as usual", len(d.table(SAVED)) == 301, len(d.table(SAVED)))

    d = FakeDrive(processing_queue=tracker(), backfill_pagecheck=frame(80, rb.load_pagecheck.__globals__["PAGECHECK_COLS"]),
                  drhp_seeds=frame(60, rb.load_seeds.__globals__["SEED_COLS"]))
    d.refuse(PAGECHECK)
    d.refuse(SEEDS)
    stop, out, got, _ = backfill_run(d, {"A": [2024, "DRHP"]})
    check("backfill, its two side ledgers refused: the run ends normally, the report is recorded",
          stop is None and len(d.table(TRACKER)) == 501, f"stop={stop}")
    check("  ... and both ledgers keep their rows", (len(d.table(PAGECHECK)), len(d.table(SEEDS))) == (80, 60),
          f"{len(d.table(PAGECHECK))}, {len(d.table(SEEDS))}")


# ------------------------------------------------------------------ 4. reports already summarised

def saved(*reports, isin=None) -> pd.DataFrame:
    """doc_reports.parquet with a summary for each (symbol, fy)."""
    return pd.DataFrame([{**{c: "" for c in base.DOC_REPORT_COLS}, "source_doc_id": bcd._doc_id(url(s, fy)),
                          "isin": isin or f"INE{s}", "symbol": s, "doc_type": "annual_report", "period": f"FY{fy % 100}",
                          "report_md": "text " * 900, "chars": 4500, "processed_at": "2026-09-20T10:00:00"}
                         for s, fy in reports] or None, columns=base.DOC_REPORT_COLS)


def test_saved_reports():
    print("4. an annual report whose summary is saved is not downloaded again")
    d = FakeDrive(processing_queue=tracker(), doc_reports=pd.concat([saved(("A", 2024)), saved(("B", 2024), isin="INEOTHER")]))
    stop, out, got, _ = backfill_run(d, {"A": [2024, 2023], "B": [2024]})
    q = d.table(TRACKER).set_index("doc_id")
    a24 = q.loc[bcd._doc_id(url("A", 2024))]
    check("saved: not downloaded, the tracker gets it back as done", url("A", 2024) not in got and a24["status"] == "done", got)
    check("  ... with the day it was really read, no file, and its period",
          (a24["processed_at"], a24["drive_file_id"], a24["period"], a24["source"], a24["isin"])
          == ("2026-09-20T10:00:00", "", "FY24", "backfill", "INEA"), a24.to_dict())
    check("the same company's other year is downloaded and waits to be read",
          url("A", 2023) in got and q.loc[bcd._doc_id(url("A", 2023))]["status"] == "pending", got)
    check("a summary saved for ANOTHER company does not count", url("B", 2024) in got, got)
    check("nothing else in the tracker changed", len(q) == 503 and stop is None, f"{len(q)} {stop}")
    check("the log counts it", re.search(r"[Aa]lready summarised\D+1\b", out), out[-700:])
    view = build_coverage(d.table(TRACKER)).set_index(["key", "doc_type"]).loc[("INEA", "annual_report")]
    check("the coverage view counts it as read, inside the covered years",
          (view["n_done"], view["n_pending"], view["covered_latest_date"]) == (1, 1, "2024-03-31"), view.to_dict())
    waiting = set(q.loc[q["status"] == "pending", "drive_file_id"])
    d.put(d.index, "stray.pdf", b"%PDF-1.4")
    finished = cleanup.summarised_files(d.api, d.repo)
    check("the cleanup still deletes only files of finished rows", len(waiting) == 2 and not finished & (waiting | set(d.pdfs())),
          f"{waiting} {finished}")

    stop, out, got, _ = backfill_run(d, {"A": [2024, 2023], "B": [2024]}, "--all")
    check("the next run knows all three: no download, no second row", not got and len(d.table(TRACKER)) == 503, got)

    d = FakeDrive(doc_reports=saved(("A", 2024), ("A", 2023)), processing_queue=pd.concat([tracker(), pd.DataFrame([
        {**tracker(1).iloc[0], "doc_id": bcd._doc_id(url("A", fy)), "key": "INEA", "isin": "INEA", "symbol": "A",
         "doc_type": "annual_report", "announcement_date": f"{fy}-03-31", "status": s}
        for fy, s in ((2024, "expired"), (2023, "error"))])], ignore_index=True))
    stop, out, got, _ = backfill_run(d, {"A": [2024, 2023]})
    check("a row the tracker still has is left to the tracker: expired -> downloaded again, error -> left alone",
          got == [url("A", 2024)] and len(d.table(TRACKER)) == 502, got)

    five = list(range(2020, 2025))
    d = FakeDrive(processing_queue=tracker(), doc_reports=saved(*[("A", y) for y in five]))
    stop, out, got, pages = backfill_run(d, {"A": five, "B": five, "C": five}, "--target-pending", "5", "--fresh-hours", "48")
    check("five saved reports use up none of the limit of 5: the next company's five are pulled, then it stops",
          got == [url("B", y) for y in sorted(five, reverse=True)] and pages == ["A", "B"], f"{pages} {got}")

    d = FakeDrive(processing_queue=tracker(), doc_reports=saved(("A", 2024)))
    d.refuse(SAVED)
    stop, out, got, _ = backfill_run(d, {"A": [2024]}, types="concall,annual_report,rating")
    check("the list of saved summaries is refused: no annual report this run, so none is read twice",
          stop is None and url("A", 2024) not in got and "saved summaries" in out, f"{stop} {got}")
    check("  ... concalls and ratings are fetched as usual, and the list keeps its rows",
          got == ["https://x/A/call.pdf", "https://x/A/rating.pdf"] and len(d.table(SAVED)) == 1, got)
    d.answer()
    d.refuse(SAVED, kind="lookup")
    stop, out, got, _ = backfill_run(d, {"A": [2024]})
    check("  ... same when the list cannot even be looked up", stop is None and not got and "saved summaries" in out, f"{stop} {got}")

    d = FakeDrive(processing_queue=tracker())
    stop, out, got, _ = backfill_run(d, {"A": [2024]})
    check("no such list on Drive: downloads as before", got == [url("A", 2024)] and stop is None, got)

    d = FakeDrive(processing_queue=tracker(), doc_reports=saved(("A", 2024)))
    before = {i: f["data"] for i, f in d.items.items()}
    stop, out, got, _ = backfill_run(d, {"A": [2024, 2023]}, "--dry-run")
    lines = {fy: next((ln for ln in out.splitlines() if f"Financial Year {fy}" in ln), "") for fy in (2024, 2023)}
    check("dry run: marks the saved one, writes and downloads nothing",
          "summary saved" in lines[2024] and "summary saved" not in lines[2023] and not got
          and before == {i: f["data"] for i, f in d.items.items()}, lines)

    d = FakeDrive(processing_queue=tracker(), doc_reports=saved(("A", 2024)))
    got = []
    with patched(bcd, screener_session=lambda: None, time=NO_WAIT,
                 fetch_company_page=lambda *a, **k: f"<div id='documents'><div class='documents annual-reports'>"
                                                    f"<a href='{url('A', 2024)}'>Financial Year 2024</a></div></div>",
                 fetch_document=lambda s, link: got.append(link) or (b"%PDF-1.4", "application/pdf", ".pdf")):
        run(lambda: bcd.backfill("A", "INEA", {"annual_report"}, drive=d.api, repo_id=d.repo, index_id=d.index))
    check("a deep dive or a hand-run fetch (no list passed) works as before", got == [url("A", 2024)], got)


for test in (test_pairs, test_jobs, test_notes, test_saved_reports):
    try:
        test()
    except Exception as e:                        # noqa: BLE001 - one broken part must not hide the rest
        check(f"{test.__name__} ran to its end", False, f"{type(e).__name__}: {e}")

print()
print("ALL PASS" if not _FAILS else f"FAILURES: {len(_FAILS)}")
for f in _FAILS:
    print(f"  FAIL  {f}")
sys.exit(len(_FAILS))
