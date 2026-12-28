r"""
pf_pages_mail.py — mail the PF chart pages as PDFs while the user travels (until 3 Jan 2027).

galleries.yml already builds gallery_pf / _weekly / _monthly.html after Phase 1 and stores
them on Drive company_repo/_galleries/. Mail apps do not run the JavaScript that draws the
charts, so each page is printed to a PDF with headless Chrome and attached.

  1) stop when today (IST) is after --until
  2) read the pages' Drive times; the same set already mailed -> nothing to do
     (pf_mail_state.json; "Chart galleries" runs a second time after the late guru screen)
  3) print a TEMPORARY COPY of each page: all charts drawn at once, phone width, a stock
     list on page 1; weekly / monthly carry name + chart only (their text repeats PF daily)
  4) mail them; over MAX_MAIL_MB in total -> one mail per PDF

Privacy: the pages show holdings and the CI log is public, so this prints counts only.

Usage:
    python scripts/pf_pages_mail.py --dry-run                 # lists, writes and sends nothing
    python scripts/pf_pages_mail.py --no-send --out DIR       # makes the PDFs for review
    python scripts/pf_pages_mail.py [--until 2027-01-03] [--force]
Plan: .claude/plans/pf-pages-mail.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import gallery_sync as GS                           # noqa: E402  (loads .env)

PAGES = [("gallery_pf.html", "PF daily"),
         ("gallery_pf_weekly.html", "PF weekly"),
         ("gallery_pf_monthly.html", "PF monthly")]
STATE = "pf_mail_state.json"
UNTIL = "2027-01-03"
MAX_MAIL_MB = 18                                    # Gmail: 25 MB after ~35% mail encoding
PAGE_W, PAGE_H, CHART_H = 480, 1110, 300            # px: a phone-shaped PDF page
CHROME_TIMEOUT_S = 180

_OBSERVE = "document.querySelectorAll('.chart').forEach(el=>io.observe(el));"
_CSS = f"""<style>
 @page{{size:{PAGE_W}px {PAGE_H}px;margin:0}}
 body{{width:{PAGE_W}px;box-sizing:border-box;padding:8px;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
 .grid{{display:block}} .card{{break-before:page;margin-bottom:12px;overflow-wrap:anywhere}}
 .chart{{height:{CHART_H}px;break-inside:avoid}} .hd{{break-after:avoid}}
 .card div{{overflow:visible!important}} .card table{{table-layout:auto}}
 .card table{{overflow-wrap:normal}} .card td,.card th{{white-space:normal!important;padding-left:2px!important;padding-right:2px!important}}
 .idx{{columns:2;font-size:14px;line-height:26px;margin:14px 8px}} .idx a{{display:block;color:#1a3d6e}}
</style></head>"""
# weekly / monthly: the text under each stock repeats PF daily, so name + chart only
_CSS_CHARTS_ONLY = """<style>
 .card{break-before:auto;break-inside:avoid} .card>*:not(.hd):not(.chart){display:none!important}
</style></head>"""
# chart moved up under the stock's name; a tappable stock list on the first page; then draw
# everything now (the page draws on scroll) and report the count in the PDF title
_DRAW = """let bad=0;const ix=document.createElement('div');ix.className='idx';
document.querySelectorAll('.card').forEach((c,i)=>{c.id='st'+i;
 const h=c.querySelector('.hd'),ch=c.querySelector('.chart'); if(!h)return; if(ch)h.after(ch);
 const a=document.createElement('a'),b=h.querySelector('b');a.href='#st'+i;
 a.textContent=(i+1)+'. '+(b?b.textContent:h.textContent);ix.appendChild(a);});
document.querySelector('.grid').before(ix);
// each chart becomes a picture: a live canvas can print blank (seen 28 Dec 2026). It counts
// as drawn only when candle-coloured pixels are there and the newest bar is in view.
let ch=null;const mkChart=LightweightCharts.createChart;
const LC={...LightweightCharts,createChart:(...a)=>(ch=mkChart(...a))};
function shot(el){
 const id=el.id.slice(2),n=((D[id]||{}).c||[]).length;
 mk(id); ch.takeScreenshot(); ch.timeScale().fitContent();   // refit once the axis has its width
 const cv=ch.takeScreenshot(),px=cv.getContext('2d').getImageData(0,0,cv.width,cv.height).data;
 let hit=0;for(let k=0;k<px.length;k+=4){const r=px[k],g=px[k+1],b=px[k+2];
  if((r===38&&g===166&&b===154)||(r===239&&g===83&&b===80))hit++;}
 const vis=ch.timeScale().getVisibleLogicalRange();
 const im=new Image();im.src=cv.toDataURL();im.style.width='100%';
 el.replaceChildren(im);
 return n>0&&hit>50&&vis&&vis.to>=n-1;
}
document.querySelectorAll('.chart').forEach(el=>{try{if(!shot(el))bad++;}catch(e){bad++;}});
document.title='drawn='+(document.querySelectorAll('.chart').length-bad);"""


def log(m):
    print(datetime.now().strftime("%H:%M:%S"), m, flush=True)


def expired(today: date, until: str) -> bool:
    return today > date.fromisoformat(until)


def marker(times: dict) -> str:
    """identity of one evening's build: every page's Drive time."""
    return "|".join(f"{p}={times.get(p) or 'missing'}" for p, _ in PAGES)


def plan_mails(sizes: list[int], limit: float = MAX_MAIL_MB * 1e6) -> list[list[int]]:
    """indexes of the PDFs per mail: one mail, or one per PDF when too big together."""
    return [list(range(len(sizes)))] if sum(sizes) <= limit else [[i] for i in range(len(sizes))]


def print_copy(html: str, charts_only: bool = False) -> tuple[str, int]:
    """-> (page changed for printing, number of charts it must draw)."""
    if html.count(_OBSERVE) != 1 or html.count("</head>") != 1:
        raise ValueError("gallery template changed: cannot prepare the print copy")
    n = len(re.findall(r'class="chart"', html))
    css = _CSS.replace("</head>", _CSS_CHARTS_ONLY) if charts_only else _CSS
    html = html.replace("</head>", css).replace(_OBSERVE, _DRAW)
    html = html.replace("LightweightCharts.createChart(el", "LC.createChart(el")
    return html.replace("height:440", f"height:{CHART_H}"), n


def find_chrome() -> str:
    names = ["google-chrome", "google-chrome-stable", "chromium", "chrome"]
    paths = [os.environ.get("CHROME_PATH"), *map(shutil.which, names),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("Chrome not found (set CHROME_PATH)")


def to_pdf(html: str, chrome: str, charts_only: bool = False) -> tuple[bytes, int, int]:
    """-> (pdf, charts drawn, pdf pages). Raises unless every chart was drawn."""
    import fitz
    copy, want = print_copy(html, charts_only)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src, out = os.path.join(tmp, "page.html"), os.path.join(tmp, "page.pdf")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(copy)
        cmd = [chrome, "--headless=new", "--disable-gpu", "--no-first-run",
               f"--user-data-dir={os.path.join(tmp, 'profile')}",
               f"--window-size={PAGE_W},{PAGE_H}", "--force-device-scale-factor=2",
               "--virtual-time-budget=20000", "--no-pdf-header-footer",
               f"--print-to-pdf={out}", "file:///" + src.replace("\\", "/").lstrip("/")]
        if os.environ.get("GITHUB_ACTIONS"):        # throwaway runner, our own page
            cmd.insert(1, "--no-sandbox")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=CHROME_TIMEOUT_S, check=True)
        with open(out, "rb") as fh:
            pdf = fh.read()
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        m = re.fullmatch(r"drawn=(\d+)", doc.metadata.get("title") or "")
        got, pages = (int(m.group(1)) if m else 0), doc.page_count
    if got != want or not want:
        raise RuntimeError(f"only {got} of {want} charts were drawn")
    return pdf, got, pages


def body(rows: list[dict]) -> str:
    """the mail text. rows: label, built (IST datetime or None), charts, error."""
    newest = max((r["built"].date() for r in rows if r.get("built")), default=None)
    out = []
    for r in rows:
        if r.get("error"):
            out.append(f"<li><b>{r['label']}</b>: not attached ({r['error']})</li>")
            continue
        old = " — <b>older: not rebuilt in the latest run</b>" if r["built"].date() < newest else ""
        out.append(f"<li><b>{r['label']}</b>: {r['charts']} charts, built "
                   f"{r['built']:%a %d %b, %H:%M} IST{old}</li>")
    return ("<p>Your portfolio charts are attached as PDFs. PF daily has the full notes; weekly and "
            "monthly are charts only. Tap a stock on page 1 to jump to it.</p><ul>" + "".join(out) +
            "</ul><p style='color:#777;font-size:12px'>Travel mail; it stops by itself "
            "after 3 Jan 2027.</p>")


def run(a) -> int:
    from _extractor_base import download_bytes, find_file, upload_bytes
    from drive_io import drive_call
    today = datetime.now(GS.IST).date()
    if expired(today, a.until):
        log(f"STATUS: past the end date {a.until} — nothing sent"); return 0
    d, repo, sub = GS._drive()
    fid = drive_call(lambda: sub(d, repo, GS.FOLDER), label="galleries folder")
    ids, times = {}, {}
    for page, _ in PAGES:
        ids[page] = drive_call(lambda: find_file(d, fid, page), label=page)
        if ids[page]:
            times[page] = drive_call(lambda: d.files().get(
                fileId=ids[page], fields="modifiedTime").execute(), label=page)["modifiedTime"]
    sid = drive_call(lambda: find_file(d, fid, STATE), label=STATE)
    state = json.loads(drive_call(lambda: download_bytes(d, sid), label=STATE)) if sid else {}
    mk = marker(times)
    done = state.get("sent") == mk
    for page, label in PAGES:
        log(f"  {label}: {GS._ist(times.get(page))}")
    log("this build was already mailed" if done else "this build has not been mailed")
    if a.dry_run:
        log("DRY RUN: nothing printed, sent or written"); return 0
    if done and not (a.force or a.no_send):
        log("STATUS: already mailed — nothing sent"); return 0

    chrome, rows, files = find_chrome(), [], []
    for page, label in PAGES:
        if not ids[page]:
            rows.append({"label": label, "error": "page missing on Drive"}); continue
        built = datetime.fromisoformat(times[page].replace("Z", "+00:00")).astimezone(GS.IST)
        html = drive_call(lambda: download_bytes(d, ids[page]), label=page).decode("utf-8")
        try:
            pdf, n, pages = to_pdf(html, chrome, charts_only=page != "gallery_pf.html")
        except Exception as e:                       # noqa: BLE001  one bad page: say so
            why = str(e) if isinstance(e, (RuntimeError, ValueError)) else type(e).__name__
            log(f"  {label}: FAILED ({why})")
            rows.append({"label": label, "error": why}); continue
        log(f"  {label}: {n} charts, {pages} pages, {len(pdf) / 1e6:.1f} MB")
        rows.append({"label": label, "built": built, "charts": n})
        files.append((f"{label.replace(' ', '_')}_{built:%d%b%Y}.pdf", pdf, "pdf"))
    if not files:
        log("STATUS: FAILED — no PDF could be made"); return 1
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for name, pdf, _ in files:
            with open(os.path.join(a.out, name), "wb") as fh:
                fh.write(pdf)
    failed = len(files) < len(PAGES)
    if a.no_send:
        log(f"STATUS: {len(files)} PDFs made, nothing sent"); return int(failed)

    import mailer
    batches = plan_mails([len(f[1]) for f in files])
    day = max(r["built"] for r in rows if r.get("built"))
    for i, idx in enumerate(batches, 1):
        part = f" ({i}/{len(batches)})" if len(batches) > 1 else ""
        if not mailer.send_email(f"Portfolio charts {day:%a %d %b}{part}", body(rows),
                                 attachments=[files[j] for j in idx]):
            log("STATUS: FAILED — mail not sent"); return 1
    data = json.dumps({"sent": mk, "at_ist": f"{datetime.now(GS.IST):%Y-%m-%d %H:%M}"}).encode()
    drive_call(lambda: upload_bytes(d, fid, STATE, data, "application/json",
                                    existing_id=sid), label=STATE)
    log(f"STATUS: sent {len(files)} PDFs in {len(batches)} mail(s)")
    return int(failed)


def main():
    ap = argparse.ArgumentParser(description="mail the PF chart pages as PDFs")
    ap.add_argument("--until", default=UNTIL, help="last day to send, IST (YYYY-MM-DD)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-send", action="store_true", help="make the PDFs, send nothing")
    ap.add_argument("--out", help="also save the PDFs here (local review)")
    ap.add_argument("--force", action="store_true", help="send even if this build was mailed")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
