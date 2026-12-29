"""All details of a company, folded under its chart.

Nightly: reads the per-company tables already on Drive and saves ONE small table,
company_repo/_index/stock_details.parquet (symbol, built, html). The chart pages read only
that table, so ~20 tables are read once a night and not once per page. No Gemini, no web.

  python scripts/stock_details.py --dry-run [--tables DIR] [--out DIR]

If any source table cannot be read nothing is written: the pages keep the previous table,
and every card says the day it was put together.

Left out on purpose: mgmt_credibility. On 29 Dec 2026, 62% of its "DELIVERED" rows only
repeated the promised number as the actual one.
"""
import argparse
import io
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from html import escape

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
TABLE = "stock_details.parquet"
SOURCES = ("company_classification", "company_facts", "valuation", "ratings", "rating_concerns",
           "rating_sensitivity", "guidance_progress", "ar_red_flags", "gf3_operational_visibility",
           "gf4_quality_flags", "fraud_tracker", "announcement_ledger", "results_calendar",
           "catalyst_index", "ppt_highlights", "deep_dive_index", "narrative_index",
           "listing_dates", "financials_3stmt")
SECTIONS = ("Business", "Key ratios", "Yearly numbers", "Credit rating", "Guidance so far",
            "Red flags", "Exchange news", "Orders and what's next")
CALL_FLAGS = {"weak visibility", "no near-term guidance", "no near-term financial guidance",
              "promotional commentary", "margin visibility weak", "guidance ambiguous",
              "contradictory commentary"}
CHECKS = {"cfo_below_pat_2y": "cash from operations below profit for 2 years",
          "wc_blowup": "sharp rise in working capital",
          "weak_interest_cover": "profit barely covers interest",
          "roce_declining": "falling return on capital",
          "high_leverage": "high debt",
          "receivables_rising": "customers taking longer to pay"}
YEARLY = (("Sales", "Sales, Rs cr", 0), ("Operating Profit", "Operating profit, Rs cr", 0),
          ("OPM %", "Operating margin, %", 0), ("Net Profit", "Net profit, Rs cr", 0),
          ("EPS", "EPS, Rs", 1), ("CFO", "Cash from operations, Rs cr", 0),
          ("FCF", "Free cash flow, Rs cr", 0), ("Borrowings", "Debt, Rs cr", 0),
          ("Net Worth", "Net worth, Rs cr", 0), ("roce_pct", "ROCE, %", 0))
STATUS = {"AHEAD": "ahead", "ON_TRACK": "on track", "BEHIND": "behind", "AT_RISK": "at risk",
          "ACHIEVED": "reached"}
BLANK = {"", "na", "n/a", "nan", "none", "null", "-", "data_missing", "<na>", "nat"}


def log(m):
    print(f"{datetime.now(IST):%H:%M:%S} {m}", flush=True)


# ───────────────────────────── small helpers ────────────────────────────────
def txt(v, n=0) -> str:
    """Clean text, "" when blank; cut at a word end when longer than n."""
    s = re.sub(r"\s+", " ", str(v if v is not None else "").replace("\u2011", "-")).strip()
    if s.lower() in BLANK:
        return ""
    return s if not n or len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def day(v) -> str:
    try:
        d = datetime.strptime(str(v)[:10], "%Y-%m-%d")
    except ValueError:
        return ""
    return f"{d.day} {d:%b %Y}"


def qkey(q) -> int:
    """'Q2 FY27' -> a number that grows by 1 a quarter; 'FY27' = its last quarter; else 0."""
    m = re.search(r"(?:Q([1-4])\s*)?FY\s*(\d{2,4})", str(q or ""), re.I)
    return (int(m[2]) % 100) * 4 + int(m[1] or 4) if m else 0


def qnow(d) -> int:
    fy = d.year + (d.month >= 4)
    return (fy % 100) * 4 + ((d.month - 4) % 12) // 3 + 1


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>" if items else ""


def first(rows, key):
    """Rows without repeats of key(row), order kept."""
    seen, out = set(), []
    for r in rows:
        k = key(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


# ───────────────────────────── the sections ─────────────────────────────────
def business(x) -> str:
    c, l = x.one("company_classification"), x.one("listing_dates")
    kind = first([t for t in (txt(c.get(k)) for k in ("subsector", "industry", "sector")) if t], str.lower)
    out = [f"<b>{escape(' · '.join(kind))}</b>"] if kind else []
    peers = [p.strip() for p in txt(c.get("peers")).split(",") if p.strip()][:6]
    if peers:
        out.append("Peers: " + escape(", ".join(p + (f" (P/E {x.pe[p]:.0f})" if x.pe.get(p) else "") for p in peers)))
    if day(l.get("listing_date")):
        out.append("Listed " + day(l.get("listing_date")))
    return "<br>".join(out)


def ratios(x) -> str:
    s, v, f = x.one("summary"), x.one("valuation"), x.one("company_facts")
    pairs = [("P/E", num(f.get("pe")) or num(s.get("pe")), "{:.1f}"), ("P/B", num(f.get("pb")), "{:.1f}"),
             ("ROCE", num(s.get("roce_pct")), "{:.0f}%"), ("ROE", num(s.get("roe_pct")), "{:.0f}%")]
    bal = [(p, v) for p, v in x.years().items() if "Borrowings" in v and v.get("Net Worth", 0) > 0]
    if bal:
        p, b = bal[-1]
        pairs.append((f"Debt to equity ({p})", b["Borrowings"] / b["Net Worth"], "{:.2f}"))
    pairs += [("Dividend yield", num(s.get("dividend_yield_pct")), "{:.1f}%"),
              ("Promoter holding", num(s.get("promoter_holding_pct")), "{:.1f}%"),
              ("Sales growth 3y", num(s.get("sales_growth_3y")), "{:+.0f}% a year"),
              ("5y", num(s.get("sales_growth_5y")), "{:+.0f}% a year"),
              ("Profit growth 3y", num(s.get("profit_growth_3y")), "{:+.0f}% a year")]
    out = [f"{k} <b>{fm.format(n)}</b>" for k, n, fm in pairs if n is not None]
    if not out:
        return ""
    cheap = []                              # the table stores cheapness: 100 = lowest P/E
    a, seg = num(v.get("pe_pctile_segment")), txt(v.get("mcap_segment"))
    if a is not None and seg:
        cheap.append(f"higher than {100 - a:.0f}% of {seg.lower()} companies")
    b = num(v.get("pe_pctile_own3y"))
    if b is not None:
        cheap.append(f"higher than {100 - b:.0f}% of its own last 3 years")
    return (" · ".join(out) + (f"<br>P/E is {' and '.join(cheap)}" if cheap else "")
            + (f"<br><i>Ratios read {day(s.get('fetched_at'))}</i>" if day(s.get("fetched_at")) else ""))


def yearly(x) -> str:
    y = x.years()
    # a half-year balance sheet has only a few of these lines: full years and the last 12 months only
    cols = [p for p, v in y.items() if p != "TTM" and "Sales" in v][-5:] + [p for p in y if p == "TTM"]
    rows = [(lab, [y[p].get(k) for p in cols], dp) for k, lab, dp in YEARLY if any(k in y[p] for p in cols)]
    if len(rows) < 3:
        return ""
    cell = lambda v, dp: "–" if v is None else f"{v:,.{dp}f}"
    return ("<table><tr><th></th>" + "".join(f"<th>{'Last 12 months' if c == 'TTM' else escape(c)}</th>" for c in cols) + "</tr>"
            + "".join(f"<tr><td>{lab}</td>" + "".join(f"<td>{cell(v, dp)}</td>" for v in r) + "</tr>" for lab, r, dp in rows)
            + "</table>")


def dated(z) -> bool:
    """False when the rating letter gave no date: the table then holds the day it was read."""
    return str(z.get("rating_date"))[:10] != str(z.get("processed_at"))[:10]


def rated(z) -> str:
    return day(z.get("rating_date")) if dated(z) else f"no date given, read {day(z.get('rating_date'))}"


def rating(x) -> str:
    new = lambda z: (dated(z), str(z.get("rating_date")))
    r = [z for z in x.all("ratings") if txt(z.get("rating")) and txt(z.get("agency"))]
    r.sort(key=lambda z: (*new(z), num(z.get("rated_amount_cr")) or 0), reverse=True)
    out = []
    for z in first(r, lambda z: txt(z["agency"]).lower().replace("é", "e"))[:3]:
        act, ol = txt(z.get("rating_action")).lower(), txt(z.get("outlook")).lower()
        out.append(f"{escape(txt(z['agency']))}: <b>{escape(txt(z['rating']))}</b>"
                   + (f", {ol} outlook" if ol in ("stable", "positive", "negative") else "")
                   + (f", {escape(act)}" if act else "") + f" ({rated(z)})")
    if not out:
        return ""
    for name, col, title, want in (("rating_concerns", "concern", "Concerns", None),
                                   ("rating_sensitivity", "trigger", "Could be cut if", "down")):
        w = [z for z in x.all(name) if txt(z.get(col)) and (not want or txt(z.get("direction")).lower() == want)]
        if w:
            last = max(map(new, w))
            w = [z for z in w if new(z) == last]
            w.sort(key=lambda z: {"high": 0, "medium": 1}.get(txt(z.get("severity")).lower(), 2))
            w = first(w, lambda z: txt(z[col]).lower())[:2 if want else 3]
            out.append(f"{title} ({rated(w[0])}): " + escape("; ".join(txt(z[col], 160).rstrip(".") for z in w)))
    return ul(out)


def guidance(x) -> str:
    """Recent guidance against reported numbers, like for like only."""
    w = []
    for z in x.all("guidance_progress"):
        m, t = txt(z.get("metric")), txt(z.get("guided_text"), 110)
        if txt(z.get("status")) not in STATUS or not t or num(z.get("actual_to_date")) is None:
            continue
        if qkey(z.get("guid_quarter")) < x.q - 4 or "PROXY" in str(z.get("actual_source")):
            continue
        if m == "margin" and not (re.search(r"ebitda|operating|opm|pbdit", t, re.I) and "OPM" in str(z.get("actual_source"))):
            continue
        if m not in ("margin", "revenue"):              # order book: the reported side is mostly missing
            continue
        if txt(z.get("guided_unit")) != "%" and re.search(r"usd|\$|eur|€|million|billion|\bmn\b|\bbn\b", t, re.I):
            continue                                     # not in Rs crore: not like for like
        w.append((z, m, t))
    w.sort(key=lambda a: -qkey(a[0].get("guid_quarter")))
    out = []
    for z, m, t in first(w, lambda a: (a[1], num(a[0].get("guided_value"))))[:4]:
        t = re.sub(r"^(LVL|ABS|GRW):\s*", "", t)
        u = "%" if txt(z.get("guided_unit")) == "%" else " Rs cr"
        lab = {"margin": "Operating margin", "revenue": "Sales growth" if u == "%" else "Sales"}[m]
        out.append(f"{lab}: guided {escape(t)} ({escape(txt(z['guid_quarter']))}); "
                   f"so far <b>{num(z['actual_to_date']):,.0f}{u}</b> after {num(z['periods_elapsed']) or 0:.0f} of "
                   f"{num(z['periods_total']) or 0:.0f} quarters, {STATUS[txt(z['status'])]}")
    return ul(out)


def flags(x) -> str:
    out = []
    f = x.one("fraud_tracker")
    c = [CHECKS[k] for k in re.split(r"[;,|]\s*", txt(f.get("forensic_flags"))) if k in CHECKS]
    if c:
        out.append("Our accounts check: " + "; ".join(c))
    w = [z for z in x.all("ar_red_flags") if qkey(z.get("fy_year")) >= x.q - 11 and txt(z.get("evidence"))
         and txt(z.get("severity")).lower() == "high"]
    w.sort(key=lambda z: -qkey(z["fy_year"]))
    for z in first(w, lambda z: txt(z["evidence"]).lower()[:60])[:4]:
        out.append(f"Annual report {escape(txt(z['fy_year']))}: {escape(txt(z['evidence'], 200))}")
    w = [z for z in x.all("gf4_quality_flags") if qkey(z.get("quarter")) >= x.q - 4
         and txt(z.get("flag_type")).lower().replace("\u202f", " ") in CALL_FLAGS
         and not re.match(r"none\b", txt(z.get("evidence")), re.I)]
    if w:
        last = max(qkey(z["quarter"]) for z in w)
        w = first([z for z in w if qkey(z["quarter"]) == last], lambda z: txt(z["flag_type"]).lower())
        out.append(f"{escape(txt(w[0]['quarter']))} call: " + escape("; ".join(
            txt(z["flag_type"]).lower() + (f" ({txt(z['evidence'], 120)})" if txt(z.get("evidence")) else "") for z in w[:3])))
    return ul(out)


def news(x) -> str:
    since = str(x.today - timedelta(days=365))
    w = [z for z in x.all("announcement_ledger") if since <= str(z.get("ann_date"))[:10] and txt(z.get("summary"))
         and txt(z.get("materiality")).lower() in ("high", "med")]
    w.sort(key=lambda z: str(z["ann_date"]), reverse=True)
    out = []
    w = [z for z in w if not (txt(z.get("event_type")) == "results" and re.search(r"board meeting|trading window", txt(z["summary"])[:160], re.I))]
    for z in first(w, lambda z: (str(z["ann_date"])[:10], txt(z.get("event_type"))))[:6]:
        val = num(z.get("order_value_cr"))
        out.append(f"{day(z['ann_date'])}, {escape(txt(z.get('event_type')).replace('_', ' ') or 'update')}"
                   + (f" <b>Rs {val:,.0f} cr</b>" if val and txt(z.get("order_currency")) == "INR" and txt(z.get("event_type")) == "order_win" else "")
                   + ": " + escape(re.sub(r"^(?:This filing|The filing|This announcement) ", "It ", txt(z["summary"], 190))))
    return ul(out)


def ahead(x) -> str:
    out = []
    d = sorted(str(z.get("meeting_date"))[:10] for z in x.all("results_calendar") if str(z.get("meeting_date"))[:10] >= str(x.today))
    if d:
        out.append(f"Next results: <b>{day(d[0])}</b>")
    w = [z for z in x.all("gf3_operational_visibility") if txt(z.get("visibility_driver")).lower() == "order book"
         and txt(z.get("quantified")).lower() == "yes" and txt(z.get("commentary")) and qkey(z.get("quarter")) >= x.q - 4]
    if w:
        last = max(qkey(z["quarter"]) for z in w)
        w = first([z for z in w if qkey(z["quarter"]) == last], lambda z: txt(z["commentary"]).lower())[:3]
        out.append(f"Order book, {escape(txt(w[0]['quarter']))} call: " + escape("; ".join(txt(z["commentary"], 160).rstrip(".") for z in w)))
    c = sorted(x.all("catalyst_index"), key=lambda z: str(z.get("as_of")))
    t = [t for t in (txt(p, 130).rstrip(".") for p in str(c[-1].get("what_to_track") or "").split("|")) if t] if c else []
    if t and str(c[-1].get("as_of"))[:10] >= str(x.today - timedelta(days=30)):
        out.append(f"To track ({day(c[-1]['as_of'])}): " + escape("; ".join(t[:3])))
    w = [z for z in x.all("ppt_highlights") if qkey(z.get("quarter")) >= x.q - 4 and txt(z.get("statement"))]
    if w:
        last = max(qkey(z["quarter"]) for z in w)
        w = first([z for z in w if qkey(z["quarter"]) == last], lambda z: txt(z["statement"]).lower())[:3]
        out.append(f"Presentation, {escape(txt(w[0]['quarter']))}: " + escape("; ".join(txt(z["statement"], 140).rstrip(".") for z in w)))
    for n, col, what in (("narrative_index", "generated_at", "Company story"), ("deep_dive_index", "last_update", "Deep dive")):
        r = sorted(x.all(n), key=lambda z: str(z.get(col)))
        if r:
            out.append(f"{what} report written {day(r[-1].get(col))} (in the dashboard)")
    return ul(out)


MAKERS = dict(zip(SECTIONS, (business, ratios, yearly, rating, guidance, flags, news, ahead)))


# ───────────────────────────── one company ──────────────────────────────────
class Company:
    def __init__(self, sym, data, pe, today):
        self.sym, self.data, self.pe, self.today, self.q = sym, data, pe, today, qnow(today)
        self._y = None

    def all(self, name) -> list:
        return list(self.data.get(name, {}).get(self.sym, ()))

    def one(self, name) -> dict:
        r = self.all(name)
        return r[-1] if r else {}

    def years(self) -> dict:
        """{period: {line item: value}}, oldest first, last 12 months at the end."""
        if self._y is None:
            y = {}
            for r in self.all("financials_3stmt"):
                v = num(r["value"])
                if v is not None:
                    y.setdefault(r["period"], {})[r["line_item"]] = v
            k = {}
            for p in y:
                try:
                    k[p] = datetime.max if p == "TTM" else datetime.strptime(p, "%b %Y")
                except ValueError:
                    pass
            self._y = {p: y[p] for p in sorted(k, key=k.get)}
        return self._y


def group(name, d, sym_of) -> dict:
    """{symbol: rows}. The exchange symbol of the ISIN wins, since some tables hold a name there."""
    if d is None or d.empty:
        return {}
    s = d["symbol"].fillna("").astype(str).str.strip().str.upper() if "symbol" in d else pd.Series("", index=d.index)
    if "isin" in d:
        s = d["isin"].map(sym_of).fillna(s)
    if name == "financials_3stmt":
        keep = d["period_type"].isin(["annual", "ttm"]) & d["line_item"].isin([k for k, _, _ in YEARLY])
        d, s = d.loc[keep, ["line_item", "period", "value"]], s[keep]
    out = {}
    for k, r in zip(s, d.to_dict("records")):
        if k:
            out.setdefault(k, []).append(r)
    return out


def build(tables, today) -> pd.DataFrame:
    c = tables["company_classification"]
    c = c[c["symbol"].fillna("").astype(str).str.strip() != ""]
    sym_of = dict(zip(c["isin"], c["symbol"].astype(str).str.strip().str.upper()))
    data = {n: group(n, d, sym_of) for n, d in tables.items()}
    s = tables["company_facts"]
    pe = {str(k).upper(): v for k, v in zip(s["symbol"], pd.to_numeric(s["pe"], errors="coerce")) if v > 0}
    rows, bad = [], {}
    for sym in sorted(set(sym_of.values()) | set(data["summary"])):
        x, parts, missing = Company(sym, data, pe, today), [], []
        for name, fn in MAKERS.items():
            try:
                h = fn(x)
            except Exception as e:                          # noqa: BLE001
                bad.setdefault(f"{name}: {type(e).__name__}: {str(e)[:80]}", []).append(sym)
                h = ""
            parts.append(f'<div class="ads"><h4>{name}</h4>{h}</div>') if h else missing.append(name)
        if not parts:
            continue
        if missing:
            parts.append(f'<div class="adn">Not available: {escape(", ".join(m if i == 0 else m[0].lower() + m[1:] for i, m in enumerate(missing)))}</div>')
        rows.append({"symbol": sym, "built": str(today), "sections": len(MAKERS) - len(missing), "html": "".join(parts)})
    for k, v in bad.items():
        log(f"  section left out for {len(v)} stocks ({', '.join(v[:3])}): {k}")
    out = pd.DataFrame(rows, columns=["symbol", "built", "sections", "html"])
    out.attrs["errors"] = sum(map(len, bad.values()))
    return out


# ───────────────────────────── for the chart pages ──────────────────────────
class Details:
    """Missing table or stock = nothing added, never an error."""

    def __init__(self, table=None):
        ok = table is not None and len(table) and {"symbol", "built", "html"} <= set(table.columns)
        self.by = {r.symbol: r for r in table.itertuples()} if ok else {}

    @classmethod
    def from_reader(cls, reader):
        try:
            return cls(reader(TABLE))
        except Exception as e:                              # noqa: BLE001
            log(f"  company details unavailable, pages built without them: {type(e).__name__}: {str(e)[:80]}")
            return cls()

    def card(self, sym) -> str:
        r = self.by.get(str(sym).upper())
        return "" if r is None else (f'<details class="ad"><summary>All details <span>put together {day(r.built)}</span>'
                                     f'</summary>{r.html}</details>')


def main() -> int:
    ap = argparse.ArgumentParser(description="all details of a company, folded under its chart")
    ap.add_argument("--dry-run", action="store_true", help="read and build, write nothing to Drive")
    ap.add_argument("--tables", default="", help="read the source tables from this folder instead of Drive")
    ap.add_argument("--out", default="", help="also write the table here (allowed in a dry run)")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                   # noqa: BLE001
            pass
    import build_gallery as BG                              # Drive helpers
    drive = None if a.tables else BG._drive()
    tables = {}
    for n in SOURCES + ("summary",):
        try:
            d = (pd.read_parquet(os.path.join(a.tables, n + ".parquet")) if a.tables else BG._read_parquet(
                drive, BG._folder(drive, "fundamentals" if n == "summary" else "company_repo/_index"), n + ".parquet"))
        except Exception as e:                              # noqa: BLE001
            d = pd.DataFrame()
            log(f"  {n}: {type(e).__name__}: {str(e)[:100]}")
        if d.empty:
            log(f"{n} could not be read or is empty: stopping, the previous table stays")
            return 1
        tables[n] = d
    out = build(tables, datetime.now(IST).date())
    buf = io.BytesIO()
    out.to_parquet(buf, index=False)
    log(f"{len(out):,} stocks, {out['html'].str.len().mean() / 1000:.1f} KB each on average, file {len(buf.getvalue()) / 1e6:.1f} MB, "
        f"{out.attrs['errors']} section errors")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        out.to_parquet(os.path.join(a.out, TABLE), index=False)
    if a.dry_run:
        log("DRY RUN: nothing written to Drive")
        return 0
    from _extractor_base import upload_bytes, find_file
    from drive_io import drive_call
    idx = BG._folder(drive or BG._drive(), "company_repo/_index")
    drive = drive or BG._drive()
    drive_call(lambda: upload_bytes(drive, idx, TABLE, buf.getvalue(), "application/octet-stream",
                                    find_file(drive, idx, TABLE)), label=TABLE)
    log(f"saved {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
