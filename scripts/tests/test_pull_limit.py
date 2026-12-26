r"""
test_pull_limit.py — offline checks for the limit on PDFs waiting at a time (no Drive, no network).

run_backfill.py --target-pending N stops pulling once N documents wait to be read. On 22 Dec 2026
it did not hold: 263 annual-report rows whose PDF was long gone filled 263 of the 300 places, and
on 21 Dec, with the Drive full, 655 reports were pulled in one run because a PDF that could not be
saved was not counted.

  1. waiting_by_type: which rows count as waiting
  2. a run pulls up to the limit, and never when enough documents already wait
  3. a pulled PDF that cannot be saved counts, so a full Drive stops the run at the limit
  4. backfill_company_docs reports how many pulled PDFs it could not save
  5. the workflow passes the limit, and --fresh-hours equals the reader's --max-age-hours

Run:
    python scripts/tests/test_pull_limit.py
Exit code = number of failures.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import pandas as pd                               # noqa: E402

import backfill_company_docs as bcd               # noqa: E402
import run_backfill as rb                         # noqa: E402

_FAILS: list[str] = []


def check(label, ok, extra=""):
    ok = bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {extra}" if extra and not ok else ""))
    if not ok:
        _FAILS.append(label)


def row(n, status="pending", source="backfill", doc_type="annual_report", hours=1.0):
    at = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    return [{"doc_id": f"{doc_type}-{status}-{source}-{hours}-{i}", "key": "K", "isin": "K",
             "symbol": "S", "doc_type": doc_type, "status": status, "source": source,
             "discovered_at": at, "announcement_date": "2020-03-31", "title": "x",
             "drive_file_id": "f", "pdf_url": "http://x"} for i in range(n)]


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


def pull(queue_rows, per_company, *argv, companies=100):
    """Run run_backfill.main() with everything outside it faked. per_company = the counts one
    company returns. -> (companies pulled, documents pulled, printed text)."""
    calls = []

    def fake_backfill(**kw):
        calls.append(kw["symbol"])
        return dict(per_company)

    order = [{"symbol": f"C{i}", "isin": f"INE{i}", "name": f"Co {i}", "tier": "tail"}
             for i in range(companies)]
    out = io.StringIO()
    argv0, sys.argv = sys.argv, ["run_backfill.py", "--types", "annual_report", "--years", "10",
                                 "--max-companies", "100", "--sleep", "0", *argv]
    os.environ.setdefault("GDRIVE_FOLDER_ID", "ROOT")
    try:
        with patched(rb, get_drive=lambda: None, get_or_create_subfolder=lambda *a: "folder",
                     acquire_lock=lambda *a, **k: True, release_lock=lambda *a, **k: None,
                     load_queue=lambda *a: pd.DataFrame(queue_rows), save_queue=lambda *a: None,
                     build_coverage=lambda q: q, coverage_lookup=lambda c: {},
                     load_saved_reports=lambda *a: {},
                     save_coverage=lambda *a: None, load_pagecheck=lambda *a: pd.DataFrame(),
                     upsert_pagecheck=lambda a, b: pd.DataFrame(b), save_pagecheck=lambda *a: None,
                     build_company_order=lambda *a: order), \
                patched(bcd, backfill=fake_backfill), contextlib.redirect_stdout(out):
            rb.main()
    finally:
        sys.argv = argv0
    docs = len(calls) * (per_company.get("new", 0) + per_company.get("save_fail", 0))
    return len(calls), docs, out.getvalue()


SAVED = {"found": 10, "new": 10, "downloaded": 10, "dup": 0, "download_fail": 0}
DRIVE_FULL = {"found": 10, "new": 0, "downloaded": 0, "dup": 0, "download_fail": 0, "save_fail": 10}
LIMIT = ("--target-pending", "40", "--fresh-hours", "48")
DEAD = row(263, hours=700)                        # queued in November, PDF gone, never readable

print("1. which rows count as waiting")
q = pd.DataFrame(DEAD + row(4) + row(3, hours=47) + row(5, hours=49) + row(9, status="done")
                 + row(6, source="live") + row(2, source=" Backfill ") + row(7, doc_type="rating"))
check("fresh only: 4 + 3 + 2 annual reports, 7 ratings",
      rb.waiting_by_type(q, 48) == {"annual_report": 9, "rating": 7}, str(rb.waiting_by_type(q, 48)))
check("0 hours = every waiting row, as before (263 + 5 more)",
      rb.waiting_by_type(q) == {"annual_report": 277, "rating": 7}, str(rb.waiting_by_type(q)))
nodate = pd.DataFrame(row(2) + row(3))
nodate.loc[2:, "discovered_at"] = ""
check("a row with an empty date does not count as fresh",
      rb.waiting_by_type(nodate, 48) == {"annual_report": 2}, str(rb.waiting_by_type(nodate, 48)))
check("empty queue", rb.waiting_by_type(pd.DataFrame(), 48) == {})

print("2. a run pulls up to the limit")
n, docs, out = pull(DEAD + row(4), SAVED, *LIMIT)
check("4 waiting, 10 reports a company: stops after 4 companies (40 pulled)", (n, docs) == (4, 40), f"{n}, {docs}")
check("the log says how many wait and how many it may pull", "4 pending; fetch up to ~36 more" in out, out[-500:])
n, docs, out = pull(DEAD + row(40), SAVED, *LIMIT)
check("40 waiting: pulls nothing", (n, docs) == (0, 0) and "skip fetch" in out, f"{n}, {docs}")
n, docs, _ = pull([*DEAD, *row(39)], SAVED, *LIMIT)
check("39 waiting: one more company, a few over the limit at most", (n, docs) == (1, 10), f"{n}, {docs}")
n, docs, _ = pull(DEAD, SAVED, *LIMIT)
check("only dead rows: the pull goes on (the old count would have stopped it for good)", n == 4, str(n))
n, docs, _ = pull(DEAD, SAVED, "--target-pending", "40")
check("same queue without --fresh-hours: nothing is pulled - why the limit needs it", n == 0, str(n))
n, docs, _ = pull(DEAD + row(4), SAVED, "--target-pending", "300")
check("without the new flag the old behaviour is unchanged: 300 - 267 = 33 more", (n, docs) == (4, 40), f"{n}, {docs}")

print("3. a full Drive stops the run at the limit")
n, docs, out = pull(DEAD, DRIVE_FULL, *LIMIT)
check("every save fails: stops after 40 pulls, not 100 companies", (n, docs) == (4, 40), f"{n} companies, {docs} pulls")

print("4. pulled but not saved is counted")
docs3 = [{"doc_type": "annual_report", "doc_id": f"d{i}", "title": f"AR {i}", "pdf_url": f"http://x/{i}",
          "announcement_date": f"20{20 + i}-03-31"} for i in range(3)]
saved: list = []


def upload(drive, folder, name, data, mime, existing_id=None):
    if "d1" in name:
        raise RuntimeError("HttpError 403 storageQuotaExceeded")
    return "file-" + name


with patched(bcd, screener_session=lambda: None, fetch_company_page=lambda *a, **k: "<html>",
             parse_company_documents=lambda *a, **k: [dict(d) for d in docs3],
             load_queue=lambda *a: pd.DataFrame(), save_queue=lambda d, i, q: saved.append(q),
             get_or_create_subfolder=lambda *a: "f", upload_bytes=upload,
             fetch_document=lambda *a, **k: (b"%PDF-1", "application/pdf", ".pdf"),
             time=type("T", (), {"sleep": staticmethod(lambda s: None)})), \
        contextlib.redirect_stdout(io.StringIO()):
    c = bcd.backfill(symbol="S", isin="INE1", want_types={"annual_report"}, drive=object(),
                     repo_id="r", index_id="i")
check("2 saved, 1 not saved", (c["new"], c.get("save_fail")) == (2, 1), str(c))
check("only the saved ones enter the queue", len(saved) == 1 and sorted(saved[0]["doc_id"]) == ["d0", "d2"], str(saved))

print("5. the workflow uses the limit")
wf = open(os.path.join(os.path.dirname(SCRIPTS), ".github", "workflows", "backfill_nightly.yml"),
          encoding="utf-8").read()
ar = re.search(r"run_backfill\.py --types annual_report[^\n]*\n[^\n]*", wf).group(0)
reader = re.search(r"extract_annual_report\.py.*?--max-age-hours (\d+)", wf, re.S).group(1)
check("annual reports: --target-pending 40", "--target-pending 40" in ar, ar)
check(f"--fresh-hours equals the reader's --max-age-hours ({reader})", f"--fresh-hours {reader}" in ar, ar)
others = [m for m in re.findall(r"run_backfill\.py --types (?:concall|rating)[^\n]*\n[^\n]*", wf)]
check("concalls and ratings keep their own limits (600 and 100)",
      len(others) == 2 and "--target-pending 600" in others[0] and "--target-pending 100" in others[1]
      and not any("--fresh-hours" in o for o in others), str(others))

print()
print(f"{'ALL PASS' if not _FAILS else 'FAILURES: ' + str(len(_FAILS))}")
for f in _FAILS:
    print(f"  FAIL  {f}")
sys.exit(len(_FAILS))
