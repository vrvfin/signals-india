r"""
test_pf_pages_mail.py — offline checks for the travel mail (no Drive, no mail, no Chrome).

  1. end date: 3 Jan sends, 4 Jan does not even open Drive
  2. send once: the same build is not mailed twice; a new build is; --force overrides
  3. one bad or missing page is named in the mail and the run ends red; the others still go
  4. a failed send is not remembered as sent; --no-send and --dry-run send and write nothing
  5. size split, print copy, "older" note; the output never contains a stock name

Run:
    python scripts/tests/test_pf_pages_mail.py
Exit code = number of failures.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import types
from datetime import date, datetime

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPTS)
os.environ.setdefault("GDRIVE_FOLDER_ID", "ROOT")

import _extractor_base as EB                       # noqa: E402
import mailer                                      # noqa: E402
import pf_pages_mail as M                          # noqa: E402

FAILS = 0


def check(name, ok):
    global FAILS
    FAILS += not ok
    print(("PASS " if ok else "FAIL ") + name)


class Drive:
    """just enough of the Drive client: files().get(modifiedTime)."""
    def __init__(self, times):
        self.t, self.store, self.opened = dict(times), {}, 0

    def files(self):
        return self

    def get(self, fileId, fields):
        return types.SimpleNamespace(execute=lambda: {"modifiedTime": self.t[fileId]})


def world(times, pdf=None, send=True, now="2026-12-29 18:45"):
    dr, sent = Drive(times), []

    def open_drive():
        dr.opened += 1
        return dr, "repo", lambda d, p, n: "folder"

    def send_email(subject, html, attachments=None, **k):
        if send:
            sent.append((subject, html, [a[0] for a in attachments]))
        return send

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            t = datetime.strptime(now, "%Y-%m-%d %H:%M")
            return t.replace(tzinfo=tz)

    M.datetime = Now
    M.GS._drive = open_drive
    EB.find_file = lambda d, f, n: n if (n in dr.t or n in dr.store) else None
    EB.download_bytes = lambda d, i: dr.store.get(i, b"SECRETSTOCK " + i.encode())
    EB.upload_bytes = lambda d, f, n, data, mt, existing_id=None: dr.store.__setitem__(n, data)
    M.find_chrome = lambda: "chrome"
    M.to_pdf = pdf or (lambda html, chrome, **k: (b"%PDF" + html.encode(), 42, 60))
    mailer.send_email = send_email
    return dr, sent


def go(*argv):
    a = types.SimpleNamespace(until=M.UNTIL, dry_run="--dry-run" in argv, out=None,
                              no_send="--no-send" in argv, force="--force" in argv)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = M.run(a)
    return rc, buf.getvalue()


T1 = {p: "2026-12-29T12:18:00.000Z" for p, _ in M.PAGES}
T2 = {p: "2026-12-30T12:18:00.000Z" for p, _ in M.PAGES}

# 1. end date
check("3 Jan still sends, 4 Jan does not",
      not M.expired(date(2027, 1, 3), M.UNTIL) and M.expired(date(2027, 1, 4), M.UNTIL))
dr, sent = world(T1, now="2027-01-04 18:45")
rc, _ = go()
check("4 Jan: nothing sent, Drive not opened", rc == 0 and not sent and dr.opened == 0)

# 2. send once
dr, sent = world(T1)
rc, out = go()
check("first run sends one mail with three PDFs", rc == 0 and len(sent) == 1 and len(sent[0][2]) == 3)
check("output has no page content (stock names)", "SECRETSTOCK" not in out)
rc, _ = go()
check("same build is not sent again", rc == 0 and len(sent) == 1)
go("--force")
check("--force sends again", len(sent) == 2)
dr.t = dict(T2)
go()
check("a new build is sent", len(sent) == 3)

# 3. bad pages
dr, sent = world({p: t for p, t in T1.items() if p != "gallery_pf_weekly.html"})
rc, _ = go()
check("missing page: two PDFs, named in the mail, run red",
      rc == 1 and len(sent[0][2]) == 2 and "PF weekly</b>: not attached" in sent[0][1])


def partly(html, chrome, **k):
    if "monthly" in html:
        raise RuntimeError("only 40 of 42 charts were drawn")
    return b"%PDF", 42, 60


dr, sent = world(T1, pdf=partly)
rc, _ = go()
check("undrawn charts: that PDF is left out and named", rc == 1 and len(sent[0][2]) == 2
      and "only 40 of 42" in sent[0][1])


def none(html, chrome, **k):
    raise RuntimeError("x")


dr, sent = world(T1, pdf=none)
rc, _ = go()
check("no PDF at all: red, no mail, not remembered", rc == 1 and not sent and not dr.store)

# 4. nothing remembered or sent when it should not be
dr, sent = world(T1, send=False)
rc, _ = go()
check("failed send: red and not remembered", rc == 1 and not dr.store)
for flag in ("--dry-run", "--no-send"):
    dr, sent = world(T1)
    rc, _ = go(flag)
    check(f"{flag}: nothing sent or written", rc == 0 and not sent and not dr.store)

# 5. pure parts
check("small PDFs go in one mail", M.plan_mails([5_000_000] * 3) == [[0, 1, 2]])
check("big PDFs go one per mail", M.plan_mails([7_000_000] * 3) == [[0], [1], [2]])
page = ('<head></head><div class="chart" id="ch0"></div><div class="chart" id="ch1"></div>'
        f"<script>height:440 {M._OBSERVE}</script>")
copy, n = M.print_copy(page)
check("print copy draws all charts at once", n == 2 and M._OBSERVE not in copy
      and "drawn=" in copy and "height:440" not in copy)
check("weekly/monthly copy hides the text, daily keeps it",
      "display:none" in M.print_copy(page, True)[0] and "display:none" not in copy)
try:
    M.print_copy("<head></head>")
    check("a changed gallery template is refused", False)
except ValueError:
    check("a changed gallery template is refused", True)
import build_gallery                               # noqa: E402
check("the live gallery template still fits", M.print_copy(build_gallery._TPL)[0] != "")
ist = M.GS.IST
html = M.body([{"label": "A", "built": datetime(2026, 12, 30, 18, tzinfo=ist), "charts": 1},
               {"label": "B", "built": datetime(2026, 12, 29, 18, tzinfo=ist), "charts": 1}])
check("a page from an earlier day is marked older", html.count("older: not rebuilt") == 1)

print(f"\n{FAILS} failure(s)")
sys.exit(FAILS)
