r"""
research_desk_app.py — the Research Desk page (local only). Start it with research_chat.bat.

Three tabs: Chat · Company summary · Table. All the work is in research_desk.py.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import build_research_table as T  # noqa: E402
import research_desk as D  # noqa: E402

OUT_DIR = Path(r"D:\EMA_Screener\Reports\signals-india\research_desk")

# saved copies: dates, targets and upside never break in the middle of a number
SAVE_CSS = ("<style>table{table-layout:auto!important} td,th{word-break:normal!important;overflow-wrap:normal!important;"
            "padding:4px 6px!important;font-size:8.5pt!important}</style>\n\n")

st.set_page_config(page_title="Research Desk", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Opening your research (about 20 seconds the first time)…")
def desk(stamp: tuple) -> D.Desk:
    return D.Desk()


def get_desk() -> D.Desk:
    return desk(tuple(f.stat().st_mtime if f.exists() else 0 for f in (T.CHUNKS, T.CHECKS)))          # tonight's refresh is picked up on the next click


def safe(md: str) -> str:
    """Streamlit reads $...$ as maths and ~~ as strike-through; broker text is full of both."""
    return md.replace("$", r"\$").replace("~", r"\~")


def show_sources(sources: list[dict], key: str, cited: set[int] | None = None) -> None:
    files = [(n, s) for n, s in enumerate(sources, 1) if cited is None or n in cited]
    with st.expander(f"Sources ({len(files)})"):
        for n, s in files:
            a, b = st.columns([8, 1])
            a.markdown(safe(f"**[{n}]** {s['label']}" + (f"  \n{s['file']}" if s["file"] else "")))
            if s["path"] and Path(s["path"]).suffix.lower() == ".pdf" and Path(s["path"]).exists():
                if b.button("Open PDF", key=f"{key}_{n}"):
                    os.startfile(s["path"])        # noqa: S606 — the user's own file, on this PC
            with a.popover("Text used"):
                st.text(s["text"][:4000])


def notes(items: list[str]) -> None:
    for x in items:
        st.caption(safe("⚠ " + x))


# ------------------------------------------------------------------------------------ chat
def tab_chat(d: D.Desk) -> None:
    hist = st.session_state.setdefault("hist", [])
    if not hist:
        st.markdown("Ask about a company, compare companies, or ask about a theme. Name the company in your question; "
                    "follow-up questions keep it.")
        st.caption("Examples: What are brokers saying about Syrma margins? · Compare Polycab and KEI · "
                   "Who are the competitors of Kaynes? · What is the outlook for smart meters?")
    for n, h in enumerate(hist):
        with st.chat_message("user"):
            st.write(safe(h["q"]))
        with st.chat_message("assistant"):
            if h["isins"]:
                st.caption("About: " + ", ".join(d.name(i) for i in h["isins"])
                           + (" · compared with " + ", ".join(d.name(i) for i in h["peers"]) if h["peers"] else ""))
            st.markdown(safe(h["answer"]))
            notes(h["notes"] + ([h["error"]] if h.get("error") else []))
            cited, _ = D.check_citations(h["answer"], len(h["sources"]))
            show_sources(h["sources"], f"c{n}", cited or None)


# ------------------------------------------------------------------------------------ summary
def pick_company(d: D.Desk, key: str) -> str | None:
    text = st.text_input("Company", key=f"{key}_q", placeholder="Name, symbol or ISIN — a typo is fine")
    if not text.strip():
        return None
    found = d.find(text.strip())
    if not found and st.checkbox("Not found here. Search the web for the brand name (Screener, Yahoo)", key=f"{key}_web"):
        found = d.find(text.strip(), web=True)
    if not found:
        st.warning("No listed company matches that.")
        return None
    label = {c["isin"]: f"{c['name']} ({c['symbol']})" for c in found}
    return st.selectbox("Which one?", list(label), format_func=label.get, key=f"{key}_s") if len(label) > 1 else found[0]["isin"]


def peers_box(d: D.Desk, isin: str) -> None:
    comp = d.competitors(isin)
    with st.expander(f"Competitors used ({len(comp)}) — change them here", expanded=False):
        for c in comp:
            a, b = st.columns([8, 1])
            a.markdown(safe(f"**{c['name']}** · {c['documents']} document(s)  \n{c['why']}"))
            if b.button("Remove", key=f"rm_{isin}_{c['isin']}"):
                d.set_peer(isin, c["isin"], "clear" if c["why"] == "added by you" else "remove")
                st.rerun()
        a, b = st.columns([8, 1])
        new = a.text_input("Add a competitor", key=f"add_{isin}", placeholder="Name or symbol")
        hit = d.find(new)[:1] if new.strip() else []
        if hit and hit[0]["isin"] != isin:
            a.caption(f"Adds: {hit[0]['name']}")
            if b.button("Add", key=f"addb_{isin}"):
                d.set_peer(isin, hit[0]["isin"], "add")
                st.rerun()
        gone = d._overrides()
        gone = gone[(gone["isin"] == isin) & (gone.action == "remove")]
        if len(gone):
            st.caption("Removed by you: " + ", ".join(d.name(i) for i in gone.peer))
            if st.button("Bring them back", key=f"back_{isin}"):
                for i in gone.peer:
                    d.set_peer(isin, i, "clear")
                st.rerun()


def tab_summary(d: D.Desk) -> None:
    isin = pick_company(d, "sum")
    if not isin:
        return
    of = d.on_file(isin)
    st.markdown(f"**{d.name(isin)}** · {of['documents']} research document(s) from {of['brokers']} source(s)"
                + (f" · latest {D._date(of['last'])}" if of["documents"] else ""))
    peers_box(d, isin)
    docs = st.session_state.setdefault("docs", {})
    if st.button("Write the summary" if isin not in docs else "Write it again", type="primary"):
        with st.spinner("Reading everything on file and writing (usually one to two minutes)…"):
            docs[isin] = d.summary(isin)
    r = docs.get(isin)
    if not r:
        return
    from format_deepdive_pdf import _build_full_html, md_to_pdf
    stem = f"{d.symbol(isin) or isin}_summary_{datetime.now():%d%b%Y}"
    a, b, _ = st.columns([1, 1, 4])
    html = _build_full_html(d.name(isin), d.symbol(isin), isin, SAVE_CSS + r["md"], "", "Research Summary")
    a.download_button("Save as HTML", html, f"{stem}.html", "text/html")
    if b.button("Save as PDF"):
        try:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            p = OUT_DIR / f"{stem}.pdf"
            data = md_to_pdf(SAVE_CSS + r["md"], d.name(isin), d.symbol(isin), isin, title="Research Summary")
            try:
                p.write_bytes(data)
            except PermissionError:                    # the last one is still open in a PDF viewer
                p = OUT_DIR / f"{stem}_{datetime.now():%H%M%S}.pdf"
                p.write_bytes(data)
            st.success(f"Saved: {p}")
            os.startfile(p)                        # noqa: S606
        except Exception as e:
            st.error(f"The PDF was not made ({type(e).__name__}: {str(e)[:160]}). Save as HTML still works.")
    st.markdown(safe(r["md"]))
    cited, _ = D.check_citations(r["md"].split("## 8. Sources")[0], len(r["sources"]))
    show_sources(r["sources"], f"s_{isin}", cited or None)


# ------------------------------------------------------------------------------------ table
def tab_table(d: D.Desk) -> None:
    t = d.table
    a, b, c, e = st.columns([3, 2, 2, 2])
    text = a.text_input("Company, symbol or file name contains", key="t_q")
    brokers = b.multiselect("Broker", sorted(x for x in t.broker.unique() if x), key="t_b")
    stance = c.multiselect("View", ["Positive", "Neutral", "Negative"], key="t_s")
    since = e.date_input("From date", value=None, key="t_d")
    only = st.checkbox("Only rows with a target price", value=True, key="t_o")
    m = pd.Series(True, index=t.index)
    if text.strip():
        rx = re.escape(text.strip())
        m &= t.company.str.contains(rx, case=False) | t.symbol.str.fullmatch(rx, case=False) | t.file_name.str.contains(rx, case=False)
    if brokers:
        m &= t.broker.isin(brokers)
    if stance:
        m &= t.stance.isin(stance)
    if since:
        m &= t.date >= since.isoformat()
    if only:
        m &= t.target_status.isin(["ok", "range"])
    f = t[m]
    st.caption(f"{len(f):,} of {len(t):,} rows · {f.doc_hash.nunique():,} documents"
               + (" · first 2,000 shown, Excel has them all" if len(f) > 2000 else ""))
    show = ["date", "broker", "company", "symbol", "rating", "target_price", "target_high", "currency", "check", "target_saved", "check_note", "upside", "thesis",
            "guidance", "positives", "risks", "doc_type", "file_name"]
    st.dataframe(f[show].head(2000), use_container_width=True, hide_index=True, height=560)
    picked = (text, tuple(brokers), tuple(stance), str(since), only)
    if st.button("Prepare Excel"):
        st.session_state["xlsx"] = (picked, T.excel_bytes(f))
    if st.session_state.get("xlsx", (None,))[0] == picked:          # filters changed since -> prepare again
        st.download_button("Download Excel", st.session_state["xlsx"][1], f"research_table_{datetime.now():%d%b%Y}.xlsx")


def main() -> None:
    st.title("📚 Research Desk")
    if not T.CHUNKS.exists():
        st.error("The research store is missing. Run: python scripts/research_rag.py build")
        return
    d = get_desk()
    st.caption(f"{d.table.doc_hash.nunique():,} documents · store refreshed "
               f"{datetime.fromtimestamp(T.CHUNKS.stat().st_mtime):%d %b %Y %H:%M} · runs only on this PC")
    chat, summ, table = st.tabs(["Chat", "Company summary", "Table"])
    with chat:
        tab_chat(d)
        q = st.chat_input("Ask your research…")
        if q:
            with st.chat_message("user"):
                st.write(safe(q))
            with st.status("Reading the question", expanded=False) as box:
                r = d.ask(q, st.session_state["hist"], say=lambda m: box.update(label=safe(m + "…")))
            st.session_state["hist"].append(dict(r, q=q))
            st.rerun()
        if st.session_state["hist"] and st.button("Start a new chat"):
            st.session_state["hist"] = []
            st.rerun()
    with summ:
        tab_summary(d)
    with table:
        tab_table(d)


main()
