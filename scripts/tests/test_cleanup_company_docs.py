r"""
test_cleanup_company_docs.py — offline checks for the PDF retention cleanup (no Drive, no network).

cleanup_company_docs.py finds PDFs with two Drive-WIDE listings (all folders, all PDFs)
instead of walking the project tree folder by folder. The login's Drive also holds files
outside the project folder, and deletes are permanent, so the checks are about WHICH files
are picked:

  1. same picks as the old folder-by-folder walk (re-implemented here as the reference), on a
     fake Drive with files inside AND outside the project root, at 2, 1 and 0 days
  2. --dry-run deletes nothing and prints only in-project paths
  3. a real run deletes exactly the reference set; everything outside the root, every non-PDF
     and every young PDF is still there; mark_expired_rows gets exactly the deleted ids
  4. a folder under a trashed folder is not part of the tree, however Drive reports it
  5. safety stop: a folder listing that lacks company_repo/ deletes nothing and exits 1
  6. a failed delete is counted, the other deletes still happen, the failed id is not marked
  7. the listings wait out a 500 and a rate-limit 403 (drive_io.drive_call)
  8. no company_repo/ at all: the old "nothing to clean" exit, no Drive-wide listing made
  9. PDFs already summarised (every queue row done/superseded) go at any age, whatever their
     type; unread or failed ones, files an unread row shares, files without a queue row and
     files outside the project do not; an unreadable queue leaves exactly the 2-day rule

Run:
    python scripts/tests/test_cleanup_company_docs.py
Exit code = number of failures.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import httplib2                                   # noqa: E402
from googleapiclient.errors import HttpError      # noqa: E402

import pandas as pd                               # noqa: E402

import _extractor_base                            # noqa: E402
import drive_io                                   # noqa: E402
import cleanup_company_docs as ccd                # noqa: E402

FOLDER = "application/vnd.google-apps.folder"
PDF = "application/pdf"
_FAILS: list[str] = []


def check(label, ok, extra=""):
    """extra (often a whole captured log) is printed only when the check fails."""
    ok = bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {extra}" if extra and not ok else ""))
    if not ok:
        _FAILS.append(label)


def http_error(status: int, reason: str | None = None) -> HttpError:
    content = b"" if reason is None else json.dumps({"error": {"code": status, "errors": [
        {"message": "x", "domain": "usageLimits", "reason": reason}]}}).encode()
    return HttpError(httplib2.Response({"status": status}), content, uri="https://x/files")


def days_ago(d: float) -> str:
    t = datetime.now(timezone.utc) - timedelta(days=d)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


# ------------------------------------------------------------------ fake Drive

class _Req:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class FakeDrive:
    """In-memory Drive that answers exactly the queries the cleanup (and the reference
    walk) sends; any other query raises, so a changed query cannot pass unnoticed.
    Pages hold 3 rows to force pagination."""

    PAGE = 3

    def __init__(self, implicit_trash: bool = True):
        self.items: dict[str, dict] = {}
        self.implicit_trash = implicit_trash    # Drive v3: a trashed parent trashes the child
        self.deleted: list[str] = []
        self.fail_delete: set[str] = set()
        self.list_calls: list[str] = []
        self.list_errors: list[Exception] = []  # raised, one per list call, before answering
        self.hide_from_wide_listing: set[str] = set()

    def add(self, fid, name, mime, parent=None, age_days=10.0, trashed=False):
        self.items[fid] = {"id": fid, "name": name, "mimeType": mime, "size": "1000000",
                           "modifiedTime": days_ago(age_days),
                           "parents": [parent] if parent else [], "trashed": trashed}
        return fid

    def _trashed(self, it) -> bool:
        if it["trashed"]:
            return True
        if not self.implicit_trash:
            return False
        return any(self._trashed(self.items[p]) for p in it["parents"] if p in self.items)

    def _match(self, q: str):
        live = [it for it in self.items.values() if not self._trashed(it)]
        m = re.fullmatch(r"name='([^']*)' and '([^']*)' in parents "
                         r"and mimeType='application/vnd\.google-apps\.folder' "
                         r"and trashed=false", q)
        if m:                                   # find_subfolder
            return [it for it in live if it["name"] == m.group(1)
                    and m.group(2) in it["parents"] and it["mimeType"] == FOLDER]
        m = re.fullmatch(r"name='([^']*)' and '([^']*)' in parents and trashed=false", q)
        if m:                                   # find_file
            return [it for it in live if it["name"] == m.group(1)
                    and m.group(2) in it["parents"]]
        m = re.fullmatch(r"'([^']*)' in parents and trashed=false", q)
        if m:                                   # the old walk's list_children
            return [it for it in live if m.group(1) in it["parents"]]
        if q == f"mimeType='{FOLDER}' and trashed=false":
            return [it for it in live if it["mimeType"] == FOLDER
                    and it["id"] not in self.hide_from_wide_listing]
        if q == "trashed=false and (mimeType='application/pdf' or name contains '.pdf')":
            return [it for it in live
                    if it["mimeType"] == PDF or ".pdf" in it["name"].lower()]
        raise AssertionError(f"unexpected Drive query: {q}")

    def files(self):
        return self

    def list(self, q, fields=None, pageSize=None, pageToken=None):
        def run():
            self.list_calls.append(q)
            if self.list_errors:
                raise self.list_errors.pop(0)
            rows = self._match(q)
            start = int(pageToken or 0)
            out = {"files": [dict(it) for it in rows[start:start + self.PAGE]]}
            if start + self.PAGE < len(rows):
                out["nextPageToken"] = str(start + self.PAGE)
            return out
        return _Req(run)

    def delete(self, fileId):
        def run():
            if fileId in self.fail_delete:
                raise http_error(403, "insufficientFilePermissions")
            self.deleted.append(fileId)
            del self.items[fileId]
            return ""
        return _Req(run)


def build_drive(implicit_trash: bool = True) -> FakeDrive:
    d = FakeDrive(implicit_trash)
    # ---- the project: ROOT and everything under it
    d.add("ROOT", "signals-india", FOLDER, "MYDRIVE")
    d.add("repo", "company_repo", FOLDER, "ROOT")
    d.add("isin1", "INE001", FOLDER, "repo")
    d.add("docs1", "documents", FOLDER, "isin1")
    d.add("p_old", "concall_old.pdf", PDF, "docs1", 10)
    d.add("p_3d", "deck_3d.pdf", PDF, "docs1", 3)
    d.add("p_36h", "rating_36h.pdf", PDF, "docs1", 1.5)
    d.add("p_new", "results_new.pdf", PDF, "docs1", 0.05)
    d.add("p_octet", "ar_wrong_type.pdf", "application/octet-stream", "docs1", 10)
    d.add("p_upper", "SCAN.PDF", "application/octet-stream", "docs1", 10)
    d.add("p_noext", "download", PDF, "docs1", 10)
    d.add("n_md", "company_page.md", "text/markdown", "isin1", 400)
    d.add("n_pdfmd", "notes.pdf.md", "text/markdown", "docs1", 400)
    d.add("n_parquet", "queue.parquet", "application/octet-stream", "repo", 400)
    d.add("isin2", "INE002", FOLDER, "repo")
    d.add("docs2", "documents", FOLDER, "isin2")
    d.add("p_old2", "concall_old.pdf", PDF, "docs2", 30)          # same name, other company
    d.add("logs", "logs", FOLDER, "ROOT")
    d.add("deep1", "a", FOLDER, "logs")
    d.add("deep2", "b", FOLDER, "deep1")
    d.add("p_deep", "stray.pdf", PDF, "deep2", 5)
    d.add("p_root", "at_root.pdf", PDF, "ROOT", 5)
    d.add("bin", "old_stuff", FOLDER, "ROOT", trashed=True)
    d.add("bin_sub", "inner", FOLDER, "bin")
    d.add("p_bin", "binned.pdf", PDF, "bin_sub", 50)
    d.add("p_trashed", "trashed_itself.pdf", PDF, "docs1", 50, trashed=True)
    # ---- NOT the project: the rest of the login's Drive
    d.add("personal", "Personal", FOLDER, "MYDRIVE")
    d.add("x_tax", "tax_return.pdf", PDF, "personal", 400)
    d.add("taxsub", "2019", FOLDER, "personal")
    d.add("x_stmt", "bank_statement.pdf", PDF, "taxsub", 900)
    d.add("x_mydrive", "passport_scan.pdf", PDF, "MYDRIVE", 700)
    d.add("x_orphan", "shared_with_me.pdf", PDF, None, 300)        # no parent visible
    d.add("lookalike", "company_repo", FOLDER, "personal")         # same NAMES, wrong place
    d.add("look_isin", "INE001", FOLDER, "lookalike")
    d.add("look_docs", "documents", FOLDER, "look_isin")
    d.add("x_look", "concall_old.pdf", PDF, "look_docs", 10)
    d.add("x_sibling", "signals-india", FOLDER, "MYDRIVE")         # same name as the root
    d.add("x_sib_pdf", "sibling.pdf", PDF, "x_sibling", 10)
    return d


OUTSIDE = {"x_tax", "x_stmt", "x_mydrive", "x_orphan", "x_look", "x_sib_pdf"}
OUTSIDE_NAMES = ("tax_return", "bank_statement", "passport_scan", "shared_with_me",
                 "sibling.pdf", "Personal", "2019")


def reference_walk(drive, root_id, retain_days):
    """The OLD method, kept as the reference: visit every folder under the root,
    one listing per folder. -> (ids to delete, {id: printed path}, scanned, kept, folders)."""
    picks, shown, scanned, kept, folders = set(), {}, 0, 0, 0
    to_visit = [(root_id, "")]
    while to_visit:
        fid, path = to_visit.pop()
        folders += 1
        token = None
        while True:
            resp = drive.files().list(q=f"'{fid}' in parents and trashed=false",
                                      pageToken=token).execute()
            for f in resp["files"]:
                if f["mimeType"] == FOLDER:
                    to_visit.append((f["id"], f"{path}{f['name']}/"))
                    continue
                if not (f["mimeType"] == PDF or f["name"].lower().endswith(".pdf")):
                    continue
                scanned += 1
                if ccd.hours_old(f["modifiedTime"]) <= retain_days * 24:
                    kept += 1
                    continue
                picks.add(f["id"])
                shown[f["id"]] = f"{path}{f['name']}"
            token = resp.get("nextPageToken")
            if not token:
                break
    return picks, shown, scanned, kept, folders


def run_main(drive, *argv):
    """Run cleanup main() on the fake Drive. -> (stdout, exit code, ids given to
    mark_expired_rows or None when it was not called)."""
    marked = []
    saved = (ccd.get_drive, ccd.mark_expired_rows, sys.argv, os.environ.get("GDRIVE_FOLDER_ID"))
    ccd.get_drive = lambda: drive
    ccd.mark_expired_rows = lambda drv, repo_id, ids: marked.append((repo_id, set(ids)))
    sys.argv = ["cleanup_company_docs.py", *argv]
    os.environ["GDRIVE_FOLDER_ID"] = "ROOT"
    buf, code = io.StringIO(), 0
    try:
        with contextlib.redirect_stdout(buf):
            try:
                ccd.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
    finally:
        ccd.get_drive, ccd.mark_expired_rows, sys.argv = saved[0], saved[1], saved[2]
        if saved[3] is None:
            os.environ.pop("GDRIVE_FOLDER_ID", None)
        else:
            os.environ["GDRIVE_FOLDER_ID"] = saved[3]
    return buf.getvalue(), code, (marked[0] if marked else None)


def would_delete(out: str) -> list[str]:
    return sorted(re.findall(r"would delete: (.*) \(\d+d old\)", out))


def summary(out: str, label: str) -> int | None:
    m = re.search(rf"^{re.escape(label)}\s*: (\d+)$", out, re.M)
    return int(m.group(1)) if m else None


# ------------------------------------------------- 1+2 same picks, dry run

print("1. same picks as the folder-by-folder walk (dry run)")
for days in (2, 1, 0):
    ref_ids, ref_shown, ref_scanned, ref_kept, ref_folders = reference_walk(
        build_drive(), "ROOT", days)
    d = build_drive()
    out, code, marked = run_main(d, "--dry-run", "--retain-days", str(days))
    check(f"{days}d: exit 0", code == 0, f"exit {code}")
    check(f"{days}d: would-delete list equals the walk's ({len(ref_ids)} files)",
          would_delete(out) == sorted(ref_shown.values()),
          f"new={would_delete(out)} walk={sorted(ref_shown.values())}")
    check(f"{days}d: Raw docs scanned = {ref_scanned}",
          summary(out, "Raw docs scanned") == ref_scanned, out[-200:])
    check(f"{days}d: Kept = {ref_kept}", summary(out, f"Kept (<= {days}d)") == ref_kept)
    check(f"{days}d: Would delete = {len(ref_ids)}",
          summary(out, "Would delete") == len(ref_ids))
    check(f"{days}d: 'Walked {ref_folders} folders' line unchanged",
          f"Walked {ref_folders} folders (entire Drive tree under project root)." in out)

print("2. dry run touches nothing and prints nothing from outside the project")
d = build_drive()
before = set(d.items)
out, code, marked = run_main(d, "--dry-run", "--retain-days", "0")
check("no delete call", d.deleted == [])
check("no file gone", set(d.items) == before)
check("mark_expired_rows not called", marked is None)
check("no outside name in the output", not any(n in out for n in OUTSIDE_NAMES), out)
check("only 4 kinds of Drive query: company_repo + _index lookups, all folders, all PDFs",
      set(d.list_calls) == {
          f"name='company_repo' and 'ROOT' in parents and mimeType='{FOLDER}' and trashed=false",
          f"name='_index' and 'repo' in parents and mimeType='{FOLDER}' and trashed=false",
          f"mimeType='{FOLDER}' and trashed=false",
          "trashed=false and (mimeType='application/pdf' or name contains '.pdf')"},
      str(sorted(set(d.list_calls))))
ref2 = reference_walk(build_drive(), "ROOT", 2)[0]
check("fixture sanity: the 2-day reference is the 8 expected files",
      ref2 == {"p_old", "p_3d", "p_octet", "p_upper", "p_noext", "p_old2", "p_deep",
               "p_root"}, str(sorted(ref2)))

# ------------------------------------------------------------- 3 real run

print("3. a real run deletes exactly the walk's set")
for days in (2, 0):
    ref_ids = reference_walk(build_drive(), "ROOT", days)[0]
    d = build_drive()
    before = set(d.items)
    out, code, marked = run_main(d, "--retain-days", str(days))
    check(f"{days}d: deleted ids == walk's ids ({len(ref_ids)})", set(d.deleted) == ref_ids,
          f"deleted={sorted(d.deleted)}")
    check(f"{days}d: each deleted once", len(d.deleted) == len(set(d.deleted)))
    check(f"{days}d: nothing outside the project deleted", not (set(d.deleted) & OUTSIDE))
    check(f"{days}d: every outside file still exists", OUTSIDE <= set(d.items))
    check(f"{days}d: only those files are gone", before - set(d.items) == ref_ids)
    check(f"{days}d: non-PDFs untouched",
          {"n_md", "n_pdfmd", "n_parquet"} <= set(d.items))
    check(f"{days}d: trashed PDFs not touched", {"p_bin", "p_trashed"} <= set(d.items))
    check(f"{days}d: mark_expired_rows got company_repo + exactly the deleted ids",
          marked == ("repo", ref_ids), str(marked))
    check(f"{days}d: summary 'Deleted (trashed) : {len(ref_ids)}'",
          summary(out, "Deleted (trashed)") == len(ref_ids))
d = build_drive()
run_main(d)
check("default (no flag) = 2 days", set(d.deleted) == reference_walk(build_drive(), "ROOT", 2)[0])
check("default keeps the 36-hour and the new PDF", {"p_36h", "p_new"} <= set(d.items))

# ------------------------------------------------------- 4 trashed folders

print("4. a folder under a trashed folder is not in the tree")
d = build_drive(implicit_trash=False)      # Drive reporting the child as NOT trashed
run_main(d, "--retain-days", "0")
check("PDF under a trashed folder survives even if reported not-trashed",
      "p_bin" in d.items and "p_bin" not in d.deleted)
check("same picks as the walk in that mode",
      set(d.deleted) == reference_walk(build_drive(implicit_trash=False), "ROOT", 0)[0])
tree = ccd.project_folders(build_drive(), "ROOT")
check("tree = root + 8 project folders, no outside or trashed folder",
      set(tree) == {"ROOT", "repo", "isin1", "docs1", "isin2", "docs2", "logs", "deep1",
                    "deep2"}, str(sorted(tree)))
check("display paths as the walk printed them",
      tree["docs1"] == "company_repo/INE001/documents/" and tree["deep2"] == "logs/a/b/"
      and tree["ROOT"] == "")

# ---------------------------------------------------------- 5 safety stop

print("5. safety stop when the folder listing is short")
d = build_drive()
d.hide_from_wide_listing = {"repo"}
before = set(d.items)
out, code, marked = run_main(d, "--retain-days", "0")
check("exit 1", code == 1, f"exit {code}")
check("nothing deleted", d.deleted == [] and set(d.items) == before)
check("says why", "listing incomplete" in out and "Nothing deleted" in out, out[-160:])
check("mark_expired_rows not called", marked is None)
d = build_drive()
d.hide_from_wide_listing = {"isin1"}       # a partial gap below company_repo
out, code, marked = run_main(d, "--retain-days", "0")
check("partial gap: only reachable folders are cleaned, nothing outside",
      code == 0 and not (set(d.deleted) & OUTSIDE)
      and set(d.deleted) == {"p_old2", "p_deep", "p_root"}, str(sorted(d.deleted)))

# ------------------------------------------------------- 6 failed delete

print("6. a failed delete")
d = build_drive()
d.fail_delete = {"p_old"}
out, code, marked = run_main(d)
ref_ids = reference_walk(build_drive(), "ROOT", 2)[0]
check("the other deletes still happen", set(d.deleted) == ref_ids - {"p_old"})
check("Errors : 1", summary(out, "Errors") == 1, out[-200:])
check("failed id not passed to mark_expired_rows", marked == ("repo", ref_ids - {"p_old"}))
check("ERROR line names the in-project path",
      "ERROR deleting company_repo/INE001/documents/concall_old.pdf" in out)

# ------------------------------------------------------- 7 listing retry

print("7. the listings wait out a 500 and a rate-limit 403")
_sleeps: list[float] = []
_real_sleep = drive_io.time.sleep
drive_io.time.sleep = _sleeps.append


def failing_drive(errors_at: dict[int, Exception]) -> FakeDrive:
    """A fake Drive whose Nth list call (1-based) fails once with the given error."""
    drv = build_drive()
    plain_list, n = drv.list, {"calls": 0}

    def flaky_list(q, **kw):
        n["calls"] += 1
        if n["calls"] in errors_at:
            drv.list_errors.append(errors_at[n["calls"]])
        return plain_list(q, **kw)

    drv.list = flaky_list
    return drv


try:
    out0, _, _ = run_main(build_drive(), "--dry-run", "--retain-days", "0")
    # call 1 = the company_repo lookup; 2.. = folder pages, then PDF pages
    d = failing_drive({2: http_error(500), 5: http_error(403, "rateLimitExceeded")})
    out, code, _ = run_main(d, "--dry-run", "--retain-days", "0")
    check("run completes", code == 0, f"exit {code}")
    check("same would-delete list as a clean run", would_delete(out) == would_delete(out0))
    check("two retries logged", out.count("drive retry") == 2, out[:300])
    check("waited 2 s before each retry", _sleeps == [2, 2], str(_sleeps))
    d = failing_drive({3: http_error(403, "insufficientPermissions")})
    try:
        run_main(d, "--retain-days", "0")
        raised = False
    except HttpError:
        raised = True
    check("a permission 403 is not retried: the run stops, nothing deleted",
          raised and d.deleted == [])
finally:
    drive_io.time.sleep = _real_sleep

# ----------------------------------------------------- 8 no company_repo

print("8. no company_repo/: nothing to clean")
d = FakeDrive()
d.add("ROOT", "signals-india", FOLDER, "MYDRIVE")
d.add("personal", "Personal", FOLDER, "MYDRIVE")
d.add("x_tax", "tax_return.pdf", PDF, "personal", 400)
out, code, marked = run_main(d, "--retain-days", "0")
check("exit 0, old message", code == 0 and "nothing to clean" in out, out[-120:])
check("no Drive-wide listing made, nothing deleted",
      len(d.list_calls) == 1 and d.deleted == [], str(d.list_calls))

# ---------------------------------------------- 9 PDFs already summarised

print("9. PDFs already summarised go at any age, nothing else does")

HOUR = 1 / 24
QUEUE = [  # (drive_file_id, doc_type, status)
    ("ar_done", "annual_report", "done"), ("ar_super", "annual_report", "superseded"),
    ("ar_pend", "annual_report", "pending"), ("ar_err", "annual_report", "error"),
    ("con_done", "concall", "done"), ("deck_done", "presentation", "done"),
    ("rat_done", "rating", "done"), ("res_done", "results", "done"),
    ("con_pend", "concall", "pending"), ("rat_expired", "rating", "expired"),
    ("ar_shared", "annual_report", "done"), ("ar_shared", "annual_report", "pending"),
    ("ar_twotype", "annual_report", "done"), ("ar_twotype", "presentation", "done"),
    ("two_open", "concall", "done"), ("two_open", "presentation", "error"),
    ("ar_old_pend", "annual_report", "pending"), ("ar_old_done", "annual_report", "done"),
    ("x_ar", "annual_report", "done"), (None, "annual_report", "done"), ("", "concall", "pending"),
]


SUMMARISED = {"ar_done", "ar_super", "con_done", "deck_done", "rat_done", "res_done", "ar_twotype"}


def queue_bytes(rows=QUEUE, cols=("drive_file_id", "doc_type", "status")) -> bytes:
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=["drive_file_id", "doc_type", "status"])[list(cols)].to_parquet(buf)
    return buf.getvalue()


def queue_drive(with_queue: bool = True) -> FakeDrive:
    """build_drive() + one-hour-old reports in every queue state (and two 3-day-old ones)."""
    drv = build_drive()
    for fid in (*SUMMARISED, "ar_pend", "ar_err", "con_pend", "rat_expired", "ar_shared",
                "two_open", "ar_norow"):
        drv.add(fid, f"{fid}.pdf", PDF, "docs1", HOUR)
    drv.add("ar_old_pend", "ar_old_pend.pdf", PDF, "docs1", 3)
    drv.add("ar_old_done", "ar_old_done.pdf", PDF, "docs1", 3)
    drv.add("x_ar", "my_own_copy.pdf", PDF, "personal", HOUR)      # outside the project
    drv.add("idx", "_index", FOLDER, "repo")
    if with_queue:
        drv.add("qfile", "processing_queue.parquet", "application/octet-stream", "idx", HOUR)
    return drv


def with_queue_reads(fn, *results):
    """Run fn() with the queue download answered by results (bytes, or an error to raise);
    the last one repeats."""
    todo, real = list(results), _extractor_base.download_bytes

    def fake(drv, fid):
        assert fid == "qfile", f"unexpected download: {fid}"
        r = todo.pop(0) if len(todo) > 1 else todo[0]
        if isinstance(r, Exception):
            raise r
        return r

    _extractor_base.download_bytes = fake
    try:
        return fn()
    finally:
        _extractor_base.download_bytes = real


by_age = reference_walk(queue_drive(), "ROOT", 2)[0]
check("fixture sanity: the age rule alone takes the two 3-day-old reports, no 1-hour one",
      {"ar_old_pend", "ar_old_done"} <= by_age
      and not by_age & (SUMMARISED | {"ar_pend"}), str(sorted(by_age)))

d = queue_drive()
before = set(d.items)
out, code, marked = with_queue_reads(lambda: run_main(d, "--dry-run"), queue_bytes())
early = sorted(re.findall(r"would delete: (.*) \(0d old, already summarised\)", out))
check("dry run: exactly the summarised PDFs, of all five types, are listed as such",
      early == sorted(f"company_repo/INE001/documents/{f}.pdf" for f in SUMMARISED), str(early))
check("dry run: the age-rule lines are the old walk's, unchanged",
      len(would_delete(out)) == len(by_age), out[-400:])
check("dry run: nothing deleted, nothing marked",
      d.deleted == [] and set(d.items) == before and marked is None)
check("dry run: counts and space add up",
      summary(out, "Would delete") == len(by_age | SUMMARISED)
      and summary(out, "  of these, already summarised and under 2d") == len(SUMMARISED)
      and f"space to free : {len(by_age | SUMMARISED) / 1000:.2f} GB" in out, out[-300:])
check("dry run: the outside file is not printed", "my_own_copy" not in out)

d = queue_drive()
out, code, marked = with_queue_reads(lambda: run_main(d), queue_bytes())
check("real run: deletes the age rule's files + the summarised PDFs, nothing else",
      set(d.deleted) == by_age | SUMMARISED, str(sorted(d.deleted)))
for fid, why in (("ar_pend", "unread report"), ("ar_err", "failed report"),
                 ("con_pend", "unread concall"), ("rat_expired", "expired rating"),
                 ("ar_shared", "report an unread row still needs"),
                 ("two_open", "file a failed row of another type still needs"),
                 ("ar_norow", "PDF with no queue row"),
                 ("x_ar", "summarised PDF outside the project")):
    check(f"real run: 1-hour-old {why} is kept", fid in d.items and fid not in d.deleted)
check("real run: every other outside file still exists", OUTSIDE <= set(d.items))
check("real run: mark_expired_rows gets every deleted id", marked == ("repo", set(d.deleted)))
check("real run: space freed is printed",
      f"space freed : {len(d.deleted) / 1000:.2f} GB" in out, out[-300:])

for label, drv, reads in (
        ("queue download fails", queue_drive(), [http_error(404)]),
        ("queue is not a parquet file", queue_drive(), [b"garbage"]),
        ("queue has no status column", queue_drive(),
         [queue_bytes(cols=("drive_file_id", "doc_type"))]),
        ("queue is empty", queue_drive(), [queue_bytes(rows=[])]),
        ("no queue file", queue_drive(with_queue=False), [b"never read"])):
    out, code, marked = with_queue_reads(lambda: run_main(drv), *reads)
    check(f"{label}: exactly the 2-day rule, exit 0",
          code == 0 and set(drv.deleted) == by_age, f"exit {code}, {sorted(drv.deleted)}")

_sleeps.clear()
drive_io.time.sleep = _sleeps.append
try:
    d = queue_drive()
    out, code, marked = with_queue_reads(
        lambda: run_main(d), http_error(403, "rateLimitExceeded"), queue_bytes())
    check("a rate limit while reading the queue is waited out",
          _sleeps == [2] and {"ar_done", "ar_super"} <= set(d.deleted), str(_sleeps))
finally:
    drive_io.time.sleep = _real_sleep

# the unchanged mark_expired_rows, fed finished AND unread ids: only unread rows change
saved_fns = {n: getattr(_extractor_base, n) for n in
             ("acquire_lock", "release_lock", "download_bytes", "save_parquet")}
written: list[pd.DataFrame] = []
_extractor_base.acquire_lock = lambda *a, **k: True
_extractor_base.release_lock = lambda *a, **k: None
_extractor_base.download_bytes = lambda drv, fid: queue_bytes()
_extractor_base.save_parquet = lambda drv, idx, name, df: written.append(df.copy())
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ccd.mark_expired_rows(queue_drive(), "repo", {"ar_done", "ar_super", "ar_old_pend"})
finally:
    for n, fn in saved_fns.items():
        setattr(_extractor_base, n, fn)
after = {(r.drive_file_id, r.status) for r in written[0].itertuples()} if written else set()
check("queue after a run: the unread row is expired, finished rows keep their status",
      len(written) == 1 and len(written[0]) == len(QUEUE)
      and {("ar_old_pend", "expired"), ("ar_done", "done"), ("ar_super", "superseded")} <= after,
      str(sorted(map(str, after))))

print()
print(f"{'ALL PASS' if not _FAILS else 'FAILURES: ' + str(len(_FAILS))}")
for f in _FAILS:
    print(f"  FAIL  {f}")
sys.exit(len(_FAILS))
