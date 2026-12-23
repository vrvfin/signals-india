"""
Storage hygiene — DRIVE-WIDE hard PDF retention.

USER RULE (2026-06-12): every PDF anywhere under the project Drive root dies
after RETAIN_DAYS (2), REGARDLESS of which process stored it and regardless of
queue status. PDFs are transient inputs — the lasting value lives in the
markdown summaries, company pages and parquet indexes, which are never touched
(only files that are PDFs by mime type or .pdf extension are deleted).

The whole tree under GDRIVE_FOLDER_ID is covered, not just
company_repo/<ISIN>/documents/. Queue rows whose PDF was deleted are marked
status="expired" (under the shared _extract.lock) so they never become
zombies; a re-fetch queues a fresh copy if ever needed.

SUMMARISED = DELETED (user 2026-12-22: "each time a pdf is summarised, it gets
deleted ... and 2 days rule take care of any miss"). The processing queue is the
tracker: a row turns done only after its summary is saved, so its PDF goes at the
next cleanup whatever its age. The 2-day rule stays for everything else: unread,
failed, not in the queue, or missed. On 22 Dec 5.9 of the 6.3 GB of PDFs were
already summarised, and on 21 Dec the account had been 100% full.
Nothing reads a stored PDF again after done: the extractors take pending rows
only, and the deep dive, ratings and deck backfill go back to pdf_url.

HOW THE PDFs ARE FOUND (2026-11-11). Until then the tree was walked one
files.list per folder: 8,778 folders, ~22 minutes and ~8,800 Drive calls a
run, ~30 runs a day. Now it is two Drive-wide listings:
  1. every folder the login can see -> the project tree is built in memory by
     following parent links DOWN from GDRIVE_FOLDER_ID;
  2. every PDF the login can see.
A PDF is a candidate ONLY when its parent folder is in the tree from step 1.
The login's Drive holds files outside the project folder and a Drive-wide
listing sees them: they are never deleted, never marked and never printed.
A short or failed folder listing can only shrink the tree, so the failure
direction is "a PDF lives until the next run", never "a file outside the
project is deleted".

Usage:
    python scripts/cleanup_company_docs.py
    python scripts/cleanup_company_docs.py --retain-days 14
    python scripts/cleanup_company_docs.py --dry-run     # list, delete nothing
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from drive_io import drive_call  # the two listings wait out a short outage / rate limit

SCOPES = ["https://www.googleapis.com/auth/drive"]
RETAIN_DAYS = 2
FINISHED_STATUSES = ("done", "superseded")  # summary saved: the PDF is not needed again
FOLDER_MIME = "application/vnd.google-apps.folder"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ---------- Drive helpers ----------

def get_drive():
    import json
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    cs_path = Path(os.environ["GDRIVE_OAUTH_CLIENT_SECRET_PATH"])
    cred_data = json.loads(cs_path.read_text())

    # Service account key — used in GitHub Actions (no browser flow needed)
    if cred_data.get("type") == "service_account":
        from google.oauth2 import service_account
        creds = service_account.Credentials.from_service_account_file(
            str(cs_path), scopes=SCOPES
        )
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    # Saved OAuth token (Credentials.to_json() format) — has refresh_token directly
    if "refresh_token" in cred_data:
        creds = Credentials.from_authorized_user_file(str(cs_path), SCOPES)
        if not creds.valid:
            creds.refresh(Request())
            cs_path.write_text(creds.to_json())
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    # Standard OAuth installed-app flow (proper client_secrets.json)
    token_path = Path(os.environ["GDRIVE_OAUTH_TOKEN_PATH"])
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                creds = None
        if not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file(str(cs_path), SCOPES)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def find_subfolder(drive, parent_id, name):
    q = (f"name='{name}' and '{parent_id}' in parents "
         f"and mimeType='application/vnd.google-apps.folder' and trashed=false")
    found = drive.files().list(q=q, fields="files(id)").execute().get("files", [])
    return found[0]["id"] if found else None


def list_all(drive, q, fields, label):
    """Every item the login can see that matches q — DRIVE-WIDE, not one folder
    (paginated). Read-only; each page goes through drive_io.drive_call."""
    out, page_token = [], None
    while True:
        resp = drive_call(
            lambda: drive.files().list(
                q=q, fields=f"nextPageToken, files({fields})",
                pageSize=1000, pageToken=page_token,
            ).execute(),
            label=label)
        out.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return out


def project_folders(drive, root_id):
    """{folder id: display path} for root_id and every non-trashed folder under it.

    ONE Drive-wide folder listing; the tree is then built in memory by following
    parent links DOWN from root_id. A folder is in the result only if Drive
    itself chains it to root_id through non-trashed folders — the same set the
    old folder-by-folder walk visited. Folders elsewhere in the login's Drive
    are read and dropped here; they never reach the caller."""
    children: dict[str, list[dict]] = {}
    for f in list_all(drive, f"mimeType='{FOLDER_MIME}' and trashed=false",
                      "id,name,parents", "list folders"):
        for p in f.get("parents") or []:
            children.setdefault(p, []).append(f)
    paths = {root_id: ""}
    to_visit = [root_id]
    while to_visit:
        fid = to_visit.pop()
        for c in children.get(fid, []):
            if c["id"] not in paths:
                paths[c["id"]] = f"{paths[fid]}{c['name']}/"
                to_visit.append(c["id"])
    return paths


def summarised_files(drive, repo_id) -> set[str]:
    """Drive file ids of PDFs that have been summarised: every queue row that points at
    the file is done or superseded. One unread or failed row keeps the file.

    READ-ONLY and fail-soft: on any problem the set is empty, so only the age rule
    applies and a finished PDF lives until the next run."""
    try:
        import io
        import pandas as pd
        from _extractor_base import find_file, download_bytes

        def read_queue():
            index_id = find_subfolder(drive, repo_id, "_index")
            fid = (find_file(drive, index_id, "processing_queue.parquet")
                   if index_id else None)
            return download_bytes(drive, fid) if fid else None

        raw = drive_call(read_queue, label="read queue")
        if raw is None:
            log("  no processing queue found - only the age rule applies.")
            return set()
        q = pd.read_parquet(io.BytesIO(raw),
                            columns=["drive_file_id", "status"])
        file_id = q["drive_file_id"].astype(str).str.strip()
        finished = q["status"].astype(str).isin(FINISHED_STATUSES)
        return set(file_id[finished]) - set(file_id[~finished])
    except Exception as e:
        log(f"  queue not readable ({str(e)[:100]}) - only the age rule applies.")
        return set()


def mark_expired_rows(drive, repo_id, deleted_ids: set[str]) -> None:
    """Pending queue rows whose PDF was just deleted -> status='expired'.
    Shared-parquet write — taken under the same _extract.lock the extractors
    use (CLAUDE.md global rule #4). Fail-soft: a missed marking only means the
    extractor logs that row as Skipped (download fail) until the next pass."""
    if not deleted_ids:
        return
    index_id = find_subfolder(drive, repo_id, "_index")
    if not index_id:
        return
    try:
        import io
        import sys
        import pandas as pd
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from _extractor_base import (acquire_lock, release_lock, find_file,
                                     download_bytes, save_parquet)
        if not acquire_lock(drive, index_id, "_extract.lock", "cleanup"):
            log("  queue busy (_extract.lock) — expired-marking deferred to next run.")
            return
        try:
            # FULL frame read (load_parquet would subset columns and the save
            # below would then truncate the queue schema).
            qfid = find_file(drive, index_id, "processing_queue.parquet")
            q = (pd.read_parquet(io.BytesIO(download_bytes(drive, qfid)))
                 if qfid else pd.DataFrame())
            if q.empty or "drive_file_id" not in q.columns:
                return
            hit = (q["status"].astype(str).eq("pending")
                   & q["drive_file_id"].astype(str).isin(deleted_ids))
            if hit.any():
                q.loc[hit, "status"] = "expired"
                save_parquet(drive, index_id, "processing_queue.parquet", q)
                log(f"  queue: {int(hit.sum())} pending row(s) marked expired "
                    f"(PDF removed by retention).")
        finally:
            release_lock(drive, index_id, "_extract.lock")
    except Exception as e:
        log(f"  expired-marking failed ({str(e)[:100]}) — rows stay pending "
            f"(extractor will log them as Skipped).")


def hours_old(modified_time_iso: str) -> float:
    dt = datetime.fromisoformat(modified_time_iso.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - dt).total_seconds() / 3600


# ---------- Main ----------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retain-days", type=int, default=RETAIN_DAYS)
    parser.add_argument("--dry-run", action="store_true",
                        help="List what would be deleted; delete nothing.")
    args = parser.parse_args()

    print("Phase 2 / Stage A — Storage hygiene")
    print("-" * 56)
    cutoff_h = args.retain_days * 24
    log(f"Raw PDFs: delete older than {args.retain_days}d"
        f"{'  (DRY RUN)' if args.dry_run else ''}")
    log("PDFs already summarised: delete at any age.")
    log("Daily digests (_daily/*.md): kept forever — not touched.")

    drive = get_drive()
    folder_id = os.environ["GDRIVE_FOLDER_ID"]

    repo_id = find_subfolder(drive, folder_id, "company_repo")
    if not repo_id:
        print("company_repo/ does not exist yet — nothing to clean.")
        return

    # HARD RETENTION, DRIVE-WIDE (user 2026-06-12): the ENTIRE project tree is
    # covered; only PDFs are candidates; a summarised PDF goes at once (user
    # 2026-12-22), age decides for the rest. Rows whose PDF dies unread are
    # marked 'expired' afterwards.
    paths = project_folders(drive, folder_id)   # {folder id: display path}
    if repo_id not in paths:
        # company_repo/ was found by its parent a moment ago, so a tree without
        # it means the folder listing came back short. Delete nothing.
        print("Folder listing does not place company_repo/ under the project root "
              "- listing incomplete. Nothing deleted; the next run retries.")
        sys.exit(1)

    finished = summarised_files(drive, repo_id)
    scanned = deleted = kept = errors = early = freed = 0
    deleted_ids: set[str] = set()
    # The search is DRIVE-WIDE. A PDF is a candidate only when Drive says its
    # parent is a folder of the project tree; everything else is skipped
    # unseen — never deleted, never marked, never printed (CI logs are public).
    for f in list_all(drive,
                      "trashed=false and "
                      "(mimeType='application/pdf' or name contains '.pdf')",
                      "id,name,mimeType,modifiedTime,parents,size", "list PDFs"):
        parent = next((p for p in f.get("parents") or [] if p in paths), None)
        if parent is None:
            continue
        path = paths[parent]
        is_pdf = (f.get("mimeType") == "application/pdf"
                  or str(f.get("name", "")).lower().endswith(".pdf"))
        if not is_pdf:
            continue
        scanned += 1
        try:
            age_h = hours_old(f["modifiedTime"])
        except Exception:
            continue
        old = age_h > cutoff_h
        if not old and f["id"] not in finished:
            kept += 1
            continue
        if args.dry_run:
            log(f"  would delete: {path}{f['name']} ({age_h/24:.0f}d old"
                f"{'' if old else ', already summarised'})")
        else:
            try:
                # permanent delete (frees quota immediately)
                drive.files().delete(fileId=f["id"]).execute()
                deleted_ids.add(f["id"])
            except Exception as e:
                errors += 1
                log(f"  ERROR deleting {path}{f['name']}: {str(e)[:100]}")
                continue
        deleted += 1
        early += not old
        freed += int(f.get("size") or 0)
    log(f"Walked {len(paths)} folders (entire Drive tree under project root).")

    if not args.dry_run:
        mark_expired_rows(drive, repo_id, deleted_ids)

    print("-" * 56)
    print(f"Raw docs scanned : {scanned}")
    print(f"Kept (<= {args.retain_days}d) : {kept}")
    print(f"{'Would delete' if args.dry_run else 'Deleted (trashed)'} : {deleted}")
    print(f"  of these, already summarised and under {args.retain_days}d : {early}")
    print(f"  space {'to free' if args.dry_run else 'freed'} : {freed / 1e9:.2f} GB")
    if errors:
        print(f"Errors           : {errors}")


if __name__ == "__main__":
    main()
