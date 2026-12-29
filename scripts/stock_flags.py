"""
stock_flags.py — daily trading facts per stock, shown as one line on every chart card.

  circuit limit     NSE sec_list_<DDMMYYYY>.csv (the list for the NEXT session) and
                    eq_band_changes_<DDMMYYYY>.csv (changes that APPLY FROM that date; NSE
                    publishes them the evening before)
  MTF allowed       NSE monthly C_CATG_<MMMYYYY>.T01: category 1 in the stock's own series =
                    eligible (NSE's MTF FAQ, SEBI circular of 30 Nov 2022). A broker's own list
                    can be shorter.
  watch lists       NSE REG_IND<ddmmyy>.csv: ASM long/short term, GSM, ESM, insolvency (100 = none)
  size class        AMFI half-yearly list (top 100 large, 101-250 mid, rest small)
  promoter trades   Drive data/flows/insider.parquet (NSE insider filings): market purchases,
                    market sales and block deals of the last 365 days, repeats removed,
                    impossible values re-priced at that day's NSE close

DRIVE  company_repo/_index/stock_flags.parquet          one row per stock, rewritten daily
       company_repo/_index/stock_flags_changes.parquet  date, symbol, what, old, new
       company_repo/_index/stock_flags_trades.parquet   promoter trades with their checked value,
                                                        so old closing prices are fetched once
SAFE   a source that cannot be read keeps its last good values WITH their old date;
       nothing is ever shown as "no" because a file was missing.
Public data only, no Gemini, no trading.

    python scripts/stock_flags.py --dry-run --out DIR   # reads everything, writes only DIR
    python scripts/stock_flags.py                       # also saves to Drive
"""
from __future__ import annotations

import argparse
import html as _html
import io
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

TABLE, CHANGES = "stock_flags.parquet", "stock_flags_changes.parquet"
TRADES = "stock_flags_trades.parquet"               # promoter trades already checked
IST = timezone(timedelta(hours=5, minutes=30))
NSE = "https://nsearchives.nseindia.com/content/"
AMFI_PAGE = "https://www.amfiindia.com/otherdata/categorisation-of-stocks"
SERIES = ("EQ", "BE", "BZ", "SM", "ST", "SZ")      # shares only; the first one found wins
T2T = {"BE", "BZ", "ST", "SZ"}
PROMOTER = {"promoters", "promoter", "promoter group", "promoter and director",
            "promoter immediate relative"}
WINDOW = 365                                        # days of promoter trades
BAND_NEWS = 180                                     # days a circuit change stays on the card
MIN_ROWS = {"band": 2500, "watch": 2500, "mtf": 2000, "size": 4000}   # fewer = a broken file
REG_COLS = {"GSM": "gsm", "Long_Term_Additional_Surveillance_Measure (Long Term ASM)": "asm_lt",
            "Short_Term_Additional_Surveillance_Measure (Short Term ASM)": "asm_st", "ESM": "esm",
            "Insolvency_Resolution_Process(IRP)": "irp"}
PARTS = {"band": ["series", "band", "band_asof"],
         "watch": ["asm_lt", "asm_st", "gsm", "esm", "irp", "watch_asof"],
         "mtf": ["mtf", "mtf_asof"], "size": ["size_class", "size_asof"],
         "promoter": ["prom_buy_cr", "prom_sell_cr", "prom_buys", "prom_sells", "prom_last",
                      "prom_net_pct", "prom_asof"]}


def log(m):
    print(datetime.now().strftime("%H:%M:%S"), m, flush=True)


# ───────────────────────────── parsers (no network) ─────────────────────────
def _one_series(d: pd.DataFrame) -> pd.DataFrame:
    """One row per symbol: the ordinary share series, EQ before trade-to-trade."""
    d = d[d["series"].isin(SERIES)].copy()
    d["_o"] = d["series"].map({s: i for i, s in enumerate(SERIES)})
    return d.sort_values(["symbol", "_o"]).drop_duplicates("symbol").drop(columns="_o")


def parse_bands(raw: bytes) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), dtype=str, encoding_errors="replace")
    d.columns = [c.strip().lower() for c in d.columns]
    d = pd.DataFrame({"symbol": d["symbol"].str.strip().str.upper(), "series": d["series"].str.strip(),
                      "band": d["band"].str.strip()})
    d["band"] = d["band"].where(~d["band"].str.lower().eq("no band"), "none")
    return _one_series(d[d["band"].str.fullmatch(r"\d+|none", na=False)])


def parse_changes(raw: bytes, day: str) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), dtype=str, encoding_errors="replace", on_bad_lines="skip")
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"symbol", "series", "from", "to"} <= set(d.columns):
        return pd.DataFrame(columns=["date", "symbol", "what", "old", "new"])
    d = d[d["series"].astype(str).str.strip().isin(SERIES)]
    f = lambda c: d[c].astype(str).str.strip().str.replace(r"(?i)^no band$", "none", regex=True)
    return pd.DataFrame({"date": day, "symbol": d["symbol"].astype(str).str.strip().str.upper(),
                         "what": "band", "old": f("from"), "new": f("to")})


def parse_category(raw: bytes) -> pd.DataFrame:
    rows = [x.split(",") for x in raw.decode("utf-8", "replace").splitlines() if x.startswith("20,")]
    d = pd.DataFrame([(r[1].strip().upper(), r[2].strip(), r[3].strip(), r[4].strip()) for r in rows
                      if len(r) >= 5], columns=["symbol", "series", "isin", "cat"])
    return d[d["series"].isin(SERIES)].reset_index(drop=True)


def parse_watch(raw: bytes) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), dtype=str, encoding_errors="replace")
    d.columns = [c.strip() for c in d.columns]
    miss = [c for c in REG_COLS if c not in d.columns]
    if miss:
        raise ValueError(f"watch list columns changed: {miss}")
    o = pd.DataFrame({"symbol": d["Symbol"].astype(str).str.strip().str.upper(),
                      "series": d["Series"].astype(str).str.strip()})
    for a, b in REG_COLS.items():
        v = pd.to_numeric(d[a], errors="coerce")
        o[b] = v.where(v != 100).astype("Float64")            # 100 = not on the list
    return _one_series(o).drop(columns="series")


def parse_amfi(raw: bytes) -> tuple[pd.DataFrame, str]:
    d = pd.read_excel(io.BytesIO(raw), header=None, dtype=str)
    m = re.search(r"ended\s+(\d{1,2})\w*\s+([A-Za-z]+)\s+(\d{4})", " ".join(d.iloc[:2].fillna("").astype(str).values.ravel()))
    if not m:
        raise ValueError("AMFI list: no 'ended <date>' in the title")
    day = pd.to_datetime(" ".join(m.groups()), dayfirst=True).strftime("%Y-%m-%d")
    h = next(i for i in range(6) if d.iloc[i].astype(str).str.contains("ISIN", case=False).any())
    head = [str(x) for x in d.iloc[h]]
    col = lambda *w: next(i for i, x in enumerate(head) if all(k in x.lower() for k in w))
    b = d.iloc[h + 1:]
    o = pd.DataFrame({"isin": b[col("isin")], "bse_symbol": b[col("bse", "symbol")],
                      "nse_symbol": b[col("nse", "symbol")], "size_class": b[col("categ")]})
    o = o[o["size_class"].astype(str).str.contains("cap", case=False)]
    o["size_class"] = o["size_class"].str.extract(r"(?i)(large|mid|small)")[0].str.lower()
    return o.reset_index(drop=True), day


# ───────────────────────────── promoter trades ──────────────────────────────
def promoter_trades(ins: pd.DataFrame, today: date, days: int = WINDOW) -> pd.DataFrame:
    """Market trades of promoters, repeats removed. value_cr is as filed (checked later)."""
    d = ins.copy()
    d["ts"] = pd.to_datetime(d["broadcast_ist"], errors="coerce")
    d = d[(d["ts"] >= pd.Timestamp(today - timedelta(days=days)))
          & d["personCategory"].astype(str).str.strip().str.lower().isin(PROMOTER)
          & d["secType"].astype(str).str.strip().str.lower().str.match(r"equity|shares?$")]
    mode = d["acqMode"].astype(str).str.strip().str.lower()
    deal = d["tdpTransactionType"].astype(str).str.strip().str.lower()
    side = pd.Series("", index=d.index)
    side[mode.str.startswith("market purchase")] = "buy"
    side[mode.eq("market sale")] = "sell"
    side[mode.eq("block deal") & deal.eq("buy")] = "buy"
    side[mode.eq("block deal") & deal.eq("sell")] = "sell"
    d["side"] = side
    d = d[d["side"] != ""].sort_values("ts")
    d["symbol"] = d["symbol"].astype(str).str.strip().str.upper()
    d["who"] = d["acqName"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    d["qty"] = pd.to_numeric(d["secAcq"], errors="coerce")
    d["value"] = pd.to_numeric(d["secVal"], errors="coerce").fillna(0.0)
    d = d[d["qty"] > 0]
    d["day"] = pd.to_datetime(d["acqtoDt"], errors="coerce", dayfirst=True).fillna(d["ts"].dt.normalize())
    # the same trade filed again: same person, side, dates and quantity, or the same
    # holding before and after (a corrected date or value) -> the latest filing counts
    d = d.drop_duplicates(["symbol", "who", "side", "acqfromDt", "acqtoDt", "qty"], keep="last")
    ba = d["befAcqSharesNo"].astype(str) + ">" + d["afterAcqSharesNo"].astype(str)
    real = pd.to_numeric(d["befAcqSharesNo"], errors="coerce").ne(pd.to_numeric(d["afterAcqSharesNo"], errors="coerce"))
    d = d[~(d.assign(ba=ba).duplicated(["symbol", "who", "side", "ba", "qty"], keep="last") & real)]
    # the company's share count as this filing implies it (holding / holding %)
    n = lambda c: pd.to_numeric(d[c], errors="coerce")
    big = n("afterAcqSharesNo") >= n("befAcqSharesNo")
    no = n("afterAcqSharesNo").where(big, n("befAcqSharesNo"))
    pc = (n("afterAcqSharesPer") if "afterAcqSharesPer" in d else no * 0).where(
        big, n("befAcqSharesPer") if "befAcqSharesPer" in d else no * 0)
    d["filed_shares"] = (no / pc * 100).where(pc >= 0.5)
    return d[["symbol", "ts", "day", "acqName", "side", "qty", "value", "filed_shares"]].reset_index(drop=True)


def suspicious(t: pd.DataFrame, close: pd.Series) -> pd.Series:
    """Rows whose filed price is worth checking: far from the stock's other filings or
    from its latest close. Only a reason to look, never a verdict."""
    px = t["value"] / t["qty"]
    med = px.where(px > 0).groupby(t["symbol"]).transform("median")
    ref = t["symbol"].map(close)
    far = lambda a, b, k: (a > b * k) | (a < b / k)
    return (px <= 0) | far(px, med, 1.7) | far(px, ref, 4) | ref.isna()


def settle_values(t: pd.DataFrame, check: pd.Series, day_close) -> pd.DataFrame:
    """day_close(date) -> Series symbol->close of that session (or the one before).
    Filed price within 0.5-2x of that close: kept. Below: quantity x close. More than 5x
    above: not ordinary shares (bonds are filed as 'Equity' too) -> left out."""
    t = t.copy()
    t["basis"] = t["basis"].fillna("filed") if "basis" in t else "filed"
    for i in t.index[check]:
        s = day_close(t.at[i, "day"].date())
        c = s.get(t.at[i, "symbol"]) if s is not None else None
        px = t.at[i, "value"] / t.at[i, "qty"]
        if c is None or pd.isna(c) or c <= 0:
            t.at[i, "basis"] = "filed, not checked" if px > 1 else "left out: no usable value"
        elif px > 5 * c:
            t.at[i, "basis"] = "left out: not shares"
        elif not (0.5 * c <= px <= 2 * c):
            t.at[i, "value"], t.at[i, "basis"] = t.at[i, "qty"] * c, "quantity x close"
    return t


def pct_of_company(t: pd.DataFrame, mcap: dict, close: pd.Series) -> pd.Series:
    """Each trade as % of the company = % of its market cap AT THAT TIME. Dividing old rupees
    by today's market cap would read 78% for a stock whose price has collapsed since.
    Today's share count is used, unless the filing's own count shows a split or bonus since."""
    now = t["symbol"].map(mcap).astype(float) * 1e7 / t["symbol"].map(close).astype(float)
    k = now / t["filed_shares"]
    split = pd.concat([(k / r - 1).abs() for r in (0.1, 0.2, 0.5, 1.5, 2, 3, 4, 5, 6, 10, 20)], axis=1).min(axis=1) < 0.04
    return t["qty"] / now.where(~split, t["filed_shares"]) * 100


def promoter_totals(t: pd.DataFrame, mcap: dict, close: pd.Series) -> pd.DataFrame:
    t = t[~t["basis"].str.startswith("left out")]
    pct = pct_of_company(t, mcap, close)
    g = t.assign(cr=t["value"] / 1e7, net=pct.where(t["side"] == "buy", -pct))
    s = lambda side, f: getattr(g[g["side"] == side].groupby("symbol")["cr"], f)()
    o = pd.DataFrame({"prom_buy_cr": s("buy", "sum"), "prom_sell_cr": s("sell", "sum"),
                      "prom_buys": s("buy", "count"), "prom_sells": s("sell", "count"),
                      "prom_last": g.groupby("symbol")["day"].max().dt.strftime("%Y-%m-%d")}).fillna(
        {"prom_buy_cr": 0, "prom_sell_cr": 0, "prom_buys": 0, "prom_sells": 0})
    o["prom_net_pct"] = g.groupby("symbol")["net"].sum(min_count=1)
    return o.rename_axis("symbol").reset_index()


# ───────────────────────────── table + change log ───────────────────────────
def build(parts: dict, old: pd.DataFrame) -> pd.DataFrame:
    """parts: {name: frame with 'symbol'}. A missing part keeps the old values and date."""
    syms = set().union(*[set(p["symbol"]) for p in parts.values()], set(old.get("symbol", [])))
    t = pd.DataFrame({"symbol": sorted(syms)})
    for name, cols in PARTS.items():
        src = parts.get(name, old)
        have = [c for c in cols if c in src.columns]
        if have:
            t = t.merge(src[["symbol"] + have].drop_duplicates("symbol"), on="symbol", how="left")
        for c in cols:
            if c not in t.columns:
                t[c] = None
    return t


def _s(v):
    return "" if v is None or pd.isna(v) else str(int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def table_changes(old: pd.DataFrame, new: pd.DataFrame, day: str) -> pd.DataFrame:
    """Day-to-day changes of everything NSE has no change file for."""
    cols = ["date", "symbol", "what", "old", "new"]
    if old.empty:
        return pd.DataFrame(columns=cols)
    a, b = old.set_index("symbol"), new.set_index("symbol")
    both = a.index.intersection(b.index)
    out = []
    for c, asof in (("mtf", "mtf_asof"), ("asm_lt", "watch_asof"), ("asm_st", "watch_asof"),
                    ("gsm", "watch_asof"), ("esm", "watch_asof"), ("size_class", "size_asof")):
        for s in both:
            if pd.isna(a.at[s, asof]) or pd.isna(b.at[s, asof]) or a.at[s, asof] == b.at[s, asof]:
                continue                                       # not known before, or nothing newer
            x, y = _s(a.at[s, c]), _s(b.at[s, c])
            if x != y:
                out.append((day, s, c, x, y))
    return pd.DataFrame(out, columns=cols)


# ───────────────────────────── the card line ────────────────────────────────
def _chip(txt, bg="#eceff1", fg="#333", tip=""):
    return (f'<span title="{_html.escape(tip)}" style="background:{bg};color:{fg};padding:1px 7px;'
            f'border-radius:6px;font-size:12px;font-weight:600;margin:0 4px 3px 0;display:inline-block">{txt}</span>')


RED, AMBER, GREEN = ("#ffcdd2", "#7f0000"), ("#ffe0b2", "#6d3200"), ("#c8e6c9", "#0b3d0e")


def _d(s):
    return pd.Timestamp(s).strftime("%d %b %Y").lstrip("0")


def _cr(v):
    return f"₹{v:,.0f} cr" if v >= 10 else f"₹{v:,.1f} cr" if v >= 0.1 else "under ₹0.1 cr"


def line(r: dict, chg: tuple | None = None, today: date | None = None) -> str:
    """One row of the table -> the chips. chg = (date, old, new) of the last circuit change."""
    ok = lambda k: r.get(k) is not None and not pd.isna(r.get(k))
    c = []
    if ok("band"):
        b = str(r["band"])
        t = "No fixed circuit" if b == "none" else f"Circuit {b}%"
        if chg:
            nm = lambda x: "none" if x == "none" else f"{x}%"
            when = "from " if today and pd.Timestamp(chg[0]).date() > today else "since "
            t += f" (was {nm(chg[1])}, {when}{pd.Timestamp(chg[0]).strftime('%d %b').lstrip('0')})"
        c.append(_chip(t, *(RED if b in ("2", "5") else AMBER if b == "10" else ("#eceff1", "#333")),
                       tip=f"NSE list of {_d(r['band_asof'])}, for the next session"))
    else:
        c.append(_chip("Circuit: not known", tip="not in NSE's list; stocks listed only on BSE are not covered"))
    if ok("mtf"):
        y = bool(r["mtf"])
        c.append(_chip("MTF yes" if y else "MTF no", *(GREEN if y else AMBER),
                       tip=f"NSE category list, {pd.Timestamp(r['mtf_asof']).strftime('%b %Y')}. "
                           "Your broker's own list can differ"))
    else:
        c.append(_chip("MTF: not known"))
    if ok("prom_asof"):
        num = lambda k: float(r[k]) if ok(k) else 0.0         # blank = none filed
        b, s = num("prom_buy_cr"), num("prom_sell_cr")
        nb, ns = int(num("prom_buys")), int(num("prom_sells"))
        if nb or ns:
            t = " · ".join(x for x in (f"bought {_cr(b)}" if nb else "", f"sold {_cr(s)}" if ns else "") if x)
            if ok("prom_net_pct"):
                p = float(r["prom_net_pct"])
                t += f" (net {p:+.2f}% of mcap)" if abs(p) >= 0.005 else " (net about 0% of mcap)"
            flat = ok("prom_net_pct") and abs(float(r["prom_net_pct"])) < 0.005
            c.append(_chip(f"Promoters 1y: {t}", *(("#eceff1", "#333") if flat else GREEN if b > s else RED),
                           tip=f"market trades filed with NSE, {nb} buys and {ns} sales, last {_d(r['prom_last'])}; "
                               "gifts, transfers inside the family and pledges not counted; "
                               "% = share of the company at the time of each trade"))
        else:
            c.append(_chip("Promoters 1y: no market trades filed"))
    else:
        c.append(_chip("Promoters 1y: not known"))
    if ok("size_class"):
        c.append(_chip(f"{str(r['size_class']).title()} cap (AMFI)", tip=f"AMFI list, six months to {_d(r['size_asof'])}"))
    if ok("watch_asof"):
        w = [f"{n} stage {int(r[k])}" for k, n in (("asm_lt", "ASM long-term"), ("asm_st", "ASM short-term"),
                                                  ("gsm", "GSM"), ("esm", "ESM")) if ok(k)]
        w += ["Insolvency process"] if ok("irp") else []
        w += ["Trade-to-trade (no intraday)"] if r.get("series") in T2T else []
        tip = f"NSE list of {_d(r['watch_asof'])}"
        c += [_chip(x, *RED, tip=tip) for x in w] or [_chip("No watch list", tip=tip)]
    return f'<div class="row flags" style="margin-top:3px">{"".join(c)}</div>'


class Flags:
    """The table by symbol, for the chart pages. Missing table = no line, never an error."""

    def __init__(self, table=None, changes=None, today=None):
        self.today = today or datetime.now(IST).date()
        ok = table is not None and len(table) and "symbol" in table.columns
        self.by = {r["symbol"]: r for r in table.to_dict("records")} if ok else {}
        self.chg = {}
        if ok and changes is not None and len(changes):
            x = changes[(changes["what"] == "band")
                        & (changes["date"] >= str(self.today - timedelta(days=BAND_NEWS)))].sort_values("date", kind="stable")
            self.chg = {r.symbol: (r.date, r.old, r.new) for r in x.itertuples()}

    @classmethod
    def from_drive(cls, reader):
        """reader(name) -> DataFrame."""
        try:
            return cls(reader(TABLE), reader(CHANGES))
        except Exception as e:                              # noqa: BLE001
            log(f"  stock flags unavailable, pages built without them: {type(e).__name__}: {str(e)[:80]}")
            return cls()

    def card(self, sym) -> str:
        try:
            r = self.by.get(str(sym).upper())
            if r is None:
                return ""
            g = self.chg.get(r["symbol"])
            return line(r, g if g and g[2] == str(r.get("band")) else None, self.today)
        except Exception as e:                              # noqa: BLE001
            log(f"  stock flags skipped for {sym}: {type(e).__name__}: {str(e)[:80]}")
            return ""


# ───────────────────────────── network ──────────────────────────────────────
class Web:
    def __init__(self):
        from curl_cffi import requests as R
        self.s = R.Session(impersonate="chrome")
        try:
            self.s.get("https://www.nseindia.com", timeout=15)
        except Exception as e:                              # noqa: BLE001
            log(f"  NSE warm-up failed: {str(e)[:60]}")

    def get(self, url) -> bytes | None:
        """bytes, or None when the file does not exist (404). Other failures raise."""
        err = ""
        for w in (0, 3, 10):
            time.sleep(w)
            try:
                r = self.s.get(url, timeout=40)
            except Exception as e:                          # noqa: BLE001
                err = str(e)[:80]
                continue
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            err = f"HTTP {r.status_code}"
        raise RuntimeError(f"{url.split('/')[-1]}: {err}")

    def latest(self, fmt, today, back=8) -> tuple[bytes, str]:
        for i in range(back):
            d = today - timedelta(days=i)
            b = self.get(NSE + d.strftime(fmt)) if d.weekday() < 5 or i == 0 else None
            if b:
                return b, str(d)
        raise RuntimeError(f"no {fmt} in the last {back} days")


def fetch_parts(web: Web, today: date) -> dict:
    """-> {part: frame}; a part that fails is left out (and logged)."""
    def band():
        b, day = web.latest("equities/sec_list_%d%m%Y.csv", today)
        return parse_bands(b).assign(band_asof=day)

    def watch():
        b, day = web.latest("cm/REG_IND%d%m%y.csv", today)
        return parse_watch(b).assign(watch_asof=day)

    def mtf():
        first = today.replace(day=1)
        for m in (first, (first - timedelta(days=1)).replace(day=1)):
            b = web.get(NSE + f"nsccl/C_CATG_{m.strftime('%b%Y').upper()}.T01")
            if b:
                return parse_category(b).assign(mtf_asof=str(m))
        raise RuntimeError("no category file for this month or the last")

    def size():
        page = (web.get(AMFI_PAGE) or b"").decode("utf-8", "replace")
        links = list(dict.fromkeys(re.findall(r'https://[^"\\<> ]+?\.xlsx', page)))
        want = [u for u in links if re.search(rf"({today.year}|{today.year - 1})", u)]
        best = None
        for u in want[:6]:
            b = web.get(u)
            if not b:
                continue
            try:
                t, day = parse_amfi(b)
            except Exception as e:                          # noqa: BLE001
                log(f"  AMFI file skipped ({str(e)[:60]})")
                continue
            if best is None or day > best[1]:
                best = (t, day)
        if best is None:
            raise RuntimeError(f"no readable AMFI list ({len(links)} links on the page)")
        return best[0].assign(size_asof=best[1])

    out, jobs = {}, {"band": band, "watch": watch, "mtf": mtf, "size": size}
    with ThreadPoolExecutor(4) as ex:
        futs = {k: ex.submit(f) for k, f in jobs.items()}
        for k, f in futs.items():
            try:
                d = f.result()
                if len(d) < MIN_ROWS[k]:
                    raise ValueError(f"only {len(d)} rows")
                out[k] = d
                log(f"  {k}: {len(d):,} rows, dated {d.filter(like='_asof').iloc[0, 0]}")
            except Exception as e:                          # noqa: BLE001
                log(f"  {k}: FAILED, last good values stay: {type(e).__name__}: {str(e)[:120]}")
    return out


def by_symbol(parts: dict) -> dict:
    """Category and size lists -> one row per chart symbol."""
    out = dict(parts)
    if "mtf" in parts:
        c = parts["mtf"]
        if "band" in parts:                                 # the series the stock trades in today
            c = c.merge(parts["band"][["symbol", "series"]], on=["symbol", "series"])
        c = _one_series(c)
        out["mtf"] = c.assign(mtf=c["cat"].eq("1"))[["symbol", "mtf", "mtf_asof"]]
    if "size" in parts:
        z = parts["size"]
        ok = lambda s: s.astype(str).str.strip().str.upper().where(lambda x: ~x.isin(["-", "", "NAN", "NONE"]))
        z = z.assign(n=ok(z["nse_symbol"]), b=ok(z["bse_symbol"]))
        a = z[z["n"].notna()].rename(columns={"n": "symbol"})
        b = z[z["n"].isna() & z["b"].notna() & ~z["b"].isin(a["symbol"])].rename(columns={"b": "symbol"})
        out["size"] = pd.concat([a, b])[["symbol", "size_class", "size_asof"]].drop_duplicates("symbol")
    return out


def closes(raw: bytes) -> pd.Series:
    d = pd.read_csv(io.BytesIO(raw), dtype=str)
    d.columns = [c.strip().upper() for c in d.columns]
    d = pd.DataFrame({"symbol": d["SYMBOL"].str.strip().str.upper(), "series": d["SERIES"].str.strip(),
                      "close": pd.to_numeric(d["CLOSE_PRICE"], errors="coerce")})
    return _one_series(d).set_index("symbol")["close"]


def recall(t: pd.DataFrame, known: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Values settled on an earlier run -> (trades, which rows are already settled)."""
    k = ["symbol", "ts", "day", "acqName", "side", "qty"]
    if known is None or known.empty:
        return t, pd.Series(False, index=t.index)
    known = known[known["basis"] != "filed, not checked"].drop_duplicates(k)
    m = t[k].merge(known[k + ["value", "basis"]], on=k, how="left")
    m.index = t.index
    done = m["basis"].notna()
    return t.assign(value=m["value"].where(done, t["value"]), basis=m["basis"]), done


def promoter_part(web: Web, ins: pd.DataFrame, mcap: dict, listed: set, today: date, known=None):
    t, done = recall(promoter_trades(ins, today), known)
    cache = {}

    def day_close(d):
        for i in range(6):                                  # holiday: the session before
            x = d - timedelta(days=i)
            if x.weekday() < 5:
                if x not in cache:
                    b = web.get(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{x:%d%m%Y}.csv")
                    cache[x] = closes(b) if b else None
                if cache[x] is not None:
                    return cache[x]
        return None

    last = day_close(today)
    last = last if last is not None else pd.Series(dtype=float)
    chk = suspicious(t, last) & ~done
    days = sorted({d.date() for d in t.loc[chk, "day"]})
    with ThreadPoolExecutor(2) as ex:                       # fill the cache first
        list(ex.map(day_close, days))
    t = settle_values(t, chk, day_close)
    log(f"  promoter trades: {len(t):,} after repeats, {int(done.sum()):,} known, {int(chk.sum())} checked against {len(days)} days of closes: "
        + ", ".join(f"{v} {k}" for k, v in t.loc[chk, "basis"].value_counts().items()))
    tot = promoter_totals(t, mcap, last)
    newest = pd.to_datetime(ins["broadcast_ist"], errors="coerce").max()
    # every NSE stock gets the date, so "none filed" and "not known" stay different things
    al = pd.DataFrame({"symbol": sorted(listed | set(tot["symbol"]))}).merge(tot, on="symbol", how="left")
    return al.assign(prom_asof=str(newest.date())), t


def new_band_changes(web: Web, have: pd.DataFrame, today: date, days: int = 10) -> pd.DataFrame:
    out, failed = [], 0
    for i in range(-4, days):                               # the file for the next session is already out
        d = today - timedelta(days=i)
        if d.weekday() < 5 and failed < 2:                  # refused twice: leave NSE alone tonight
            try:
                b = web.get(NSE + f"equities/eq_band_changes_{d:%d%m%Y}.csv")
            except RuntimeError as e:
                failed += 1
                log(f"  circuit changes of {d} not read ({e}); the next run looks again")
                continue
            if b:
                out.append(parse_changes(b, str(d)))
    new = pd.concat(out, ignore_index=True) if out else have.iloc[:0]
    return pd.concat([have, new], ignore_index=True)


def market_caps(BG, drive) -> dict:
    """Same rule as the gallery: Screener summary, replaced by the daily share count x close."""
    num = lambda s: pd.to_numeric(s, errors="coerce")
    sm = BG._read_parquet(drive, BG._folder(drive, "fundamentals"), "summary.parquet")
    m = {str(s).upper(): float(v) for s, v in zip(sm["symbol"], num(sm["market_cap_cr"])) if v > 0} if len(sm) else {}
    u = BG._folder(drive, "universe")
    sc, mc = BG._read_csv(drive, u, "share_count.csv"), BG._read_csv(drive, u, "market_cap.csv")
    if len(sc) and len(mc):
        have = set(sc["symbol"].astype(str).str.upper())
        m.update({s: float(v) for s, v in zip(mc["symbol"].astype(str).str.upper(), num(mc["market_cap_cr"]))
                  if s in have and v > 0})
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description="circuit limit, MTF, promoter trades, size and watch lists per stock")
    ap.add_argument("--dry-run", action="store_true", help="read everything, write nothing to Drive")
    ap.add_argument("--out", default="", help="also write the tables here (allowed in a dry run)")
    ap.add_argument("--seed-changes", default="", help="parquet of past changes to start the log with")
    ap.add_argument("--seed-trades", default="", help="parquet of checked promoter trades to start with")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                   # noqa: BLE001
            pass
    import build_gallery as BG                              # Drive helpers
    from _extractor_base import upload_bytes, find_file
    from drive_io import drive_call
    today = datetime.now(IST).date()
    drive = BG._drive()
    idx = BG._folder(drive, "company_repo/_index")
    old, chg, known = (BG._read_parquet(drive, idx, n) for n in (TABLE, CHANGES, TRADES))
    # an unreadable file must not look like an empty one, or the saved history would be lost
    for nm, d in ((TABLE, old), (CHANGES, chg), (TRADES, known)):
        if d.empty and find_file(drive, idx, nm):
            log(f"{nm} exists on Drive but could not be read: stopping, nothing written")
            return 1
    if a.seed_changes and chg.empty:
        chg = pd.read_parquet(a.seed_changes)
        log(f"change log started with {len(chg):,} past changes")
    if a.seed_trades and known.empty:
        known = pd.read_parquet(a.seed_trades)
    if chg.empty:
        chg = pd.DataFrame(columns=["date", "symbol", "what", "old", "new"])

    web = Web()
    parts = by_symbol(fetch_parts(web, today))
    ins = BG._read_parquet(drive, BG._folder(drive, "data/flows"), "insider.parquet")
    trades = None
    if len(ins):
        listed = set(parts["band"]["symbol"]) if "band" in parts else set(old.get("symbol", []))
        try:
            parts["promoter"], trades = promoter_part(web, ins, market_caps(BG, drive), listed,
                                                       today, known)
        except Exception as e:                              # noqa: BLE001
            log(f"  promoter: FAILED, last good values stay: {type(e).__name__}: {str(e)[:120]}")
    if not parts:
        log("no source could be read: nothing written")
        return 1
    new = build(parts, old)
    try:
        chg = new_band_changes(web, chg, today)
    except Exception as e:                                  # noqa: BLE001
        log(f"  circuit changes: FAILED tonight, next run re-reads 10 days: {str(e)[:100]}")
    chg = pd.concat([chg, table_changes(old, new, str(today))], ignore_index=True)
    chg = chg.drop_duplicates(["date", "symbol", "what", "new"]).sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)
    log(f"table: {len(new):,} stocks; change log: {len(chg):,} rows, newest {chg['date'].max() if len(chg) else '-'}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        new.to_parquet(os.path.join(a.out, TABLE), index=False)
        chg.to_parquet(os.path.join(a.out, CHANGES), index=False)
        if trades is not None:
            trades.to_parquet(os.path.join(a.out, TRADES), index=False)
    if a.dry_run:
        log("DRY RUN: nothing written to Drive")
        return 0
    for nm, d in ((TABLE, new), (CHANGES, chg), (TRADES, trades)):
        if d is None:
            continue
        buf = io.BytesIO()
        d.to_parquet(buf, index=False)
        drive_call(lambda: upload_bytes(drive, idx, nm, buf.getvalue(), "application/octet-stream",
                                        find_file(drive, idx, nm)), label=nm)
        log(f"saved {nm}")
    return 0 if len(parts) == len(PARTS) else 2             # 2 = saved, but a source was missing


if __name__ == "__main__":
    sys.exit(main())
