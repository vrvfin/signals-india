r"""
price_targets.py — every broker price target in the daily research, as ONE table.

The research prompt already asks for "Target Price | Rating | Upside | Key Thesis" per
company; the answer sat inside summary_md and was never stored as data. This reads it
back out (NO Gemini calls), maps each target to its listed stock, and measures how the
price has done since. It also holds the maths and the callout HTML every chart page uses,
so all pages agree.

  research_index.summary_md -> company block -> "Target Price" row -> number(s)
    -> ISIN (ticker AND name agree / exact name / unique name start / alias file)
    -> one row per stock + broker + target (a repeat of the same target keeps the FIRST date)
    -> price on that date vs now, % achieved, hit date, status

Output  Drive company_repo/_index/price_targets.parquet
        local <intake>/_ledger/price_targets.parquet + .xlsx (for reading)

Rules (user-approved 2026-12-24, .claude/plans/price-targets.md): see evaluate().

Usage:
  python scripts/price_targets.py --dry-run [--report-dir DIR]   # no writes to Drive/ledger
  python scripts/price_targets.py                                # nightly
  python scripts/price_targets.py --all-prices                   # re-price old targets too
"""
from __future__ import annotations

import argparse
import html as _html
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

TABLE = "price_targets.parquet"
ALIAS_FILE = os.path.join(_HERE, "price_target_aliases.csv")
LEDGER_DIR = Path(os.getenv("RESEARCH_INTAKE_DIR", r"D:\EMA_Screener\research_intake")) / "_ledger"

WINDOW_DAYS = 90            # callouts show each broker's latest target from this window
AT_TARGET_PCT = 2.0         # target this close to the price when given: a % is meaningless
UPSIDE_GAP_PTS = 25.0       # stated upside vs our own price: further apart = "to check"
RATIO_LOW, RATIO_HIGH = 0.5, 2.2      # no upside stated: target/price outside this = "to check"
SPLIT_RATIOS = (1.5, 2, 2.5, 3, 4, 5, 6, 10, 20)
SPLIT_TOL = 0.04
MAX_BAR_GAP_DAYS = 10       # price "on the date" = last close at most this many days earlier
PAGE_STOCKS, NEW_DAYS = 200, 7        # Price targets page: charts shown, "new" section
KEEP_ROWS_PCT = 90          # refuse to save a table smaller than this % of the last one

BASE_COLS = ["isin", "symbol", "company_name", "name_raw", "match_key", "broker", "rating",
             "target", "target_high", "date_given", "date_is_approx", "last_repeated",
             "n_notes", "horizon", "upside_stated", "cmp_stated", "research_n", "file_name", "source"]
CALC_COLS = ["price_captured", "split_hint", "split_factor", "target_adj", "price_then", "price_now",
             "price_date", "achieved_pct", "togo_pct", "hit_date", "status", "check_reason"]


def log(m):
    print(datetime.now().strftime("%H:%M:%S"), m, flush=True)


# ───────────────────────────── reading the number ───────────────────────────
_FOREIGN = re.compile(r"\$|\b(?:USD|TWD|HKD|CNY|RMB|JPY|EUR|GBP|KRW|SGD|THB|IDR|MYR|PHP|AED|"
                      r"CAD|AUD|CHF|SEK|NTD?)\b|HK\$|NT\$|[¥€£₩]", re.I)
_NOT_PRICE = re.compile(r"\b(?:cr|crore|crores|lakh|lakhs|bn|billion|mn|million|trn|trillion)\b"
                        r"|m\.?\s?cap|market cap|nifty|sensex|index", re.I)
_BAND = re.compile(r"\bband\b|issue price|ipo price", re.I)
_TWO_PARTS = re.compile(r"\(CV\).*\(PV\)|\(PV\).*\(CV\)", re.I)      # one cell, two listed companies
_LONG = re.compile(r"\bFY\s?'?(\d{2,4})E?\b", re.I)
_N = r"(\d[\d,]*(?:\.\d+)?)"
_CUR = r"(?:₹|`|Rs\.?|INR|Re\.?)?\s*"


def _f(s):
    return float(s.replace(",", ""))


def parse_target(cell: str):
    """-> (low, high, "") or (None, None, why it is not a rupee target)."""
    s = re.sub(r"<br\s*/?>", " / ", str(cell or "")).replace("**", "").strip()
    if not re.search(r"\d", s):
        return None, None, "no number"
    if _BAND.search(s):
        return None, None, "ipo price band"
    if _FOREIGN.search(s):
        return None, None, "foreign currency"
    if _NOT_PRICE.search(s):
        return None, None, "not a share price"
    if _TWO_PARTS.search(s):
        return None, None, "two companies in one cell"
    m = (re.search(_N + r"\s*\(base(?:\s*case)?\)", s, re.I)
         or re.search(r"base(?:\s*case)?\s*[:\-]?\s*" + _CUR + _N, s, re.I))
    if m and not re.search(r"\d\s*[-–—]\s*[\d,]+\s*\(base", s, re.I):                                                   # bull/base/bear: the base case
        v = _f(m.group(1))
        return (v, v, "") if v > 0 else (None, None, "no number")
    m = re.search(r"\bfrom\s+" + _CUR + _N + r"\s+to\s+" + _CUR + _N, s, re.I)
    if m:                                                   # "raised from 900 to 1,000"
        v = _f(m.group(2))
        return v, v, ""
    s = re.sub(r"\([^)]*\)", " ", s) if re.search(r"\d", re.sub(r"\([^)]*\)", " ", s)) else s
    s = re.split(r"\b(?:from|earlier|previous(?:ly)?|vs\.?|old|prior|against)\b", s, flags=re.I)[0]
    s = re.sub(r"\bFY\s?'?\d{2,4}E?\b|\b\d+\s?-?\s?(?:months?|yrs?|years?|M|Y)\b"
               r"|\b(?:Mar|Jun|Sep|Dec)[a-z]*[’'\s-]*\d{2,4}E?\b|\d[\d.]*\s?[x×%]", " ", s, flags=re.I)
    m = re.search(_N + r"\s*(?:-|–|—|to|/)\s*" + _CUR + _N, s, re.I)
    if m:
        lo, hi = sorted((_f(m.group(1)), _f(m.group(2))))
        if lo > 0 and hi <= lo * 2:
            return lo, hi, ""
    m = re.search(_N, s)
    v = _f(m.group(1)) if m else 0
    return (v, v, "") if v > 0 else (None, None, "no number")


def horizon(cell: str, date: str) -> str:
    """'FY30' when the note says the target is for a year well beyond the usual 12 months."""
    m = _LONG.search(str(cell or ""))
    if not m:
        return ""
    fy = 2000 + int(m.group(1)[-2:])
    return f"FY{fy % 100:02d}" if fy > int(date[:4]) + 2 else ""


def parse_upside(cell: str):
    """-> (upside % or None, CMP or None) from '+31% vs CMP INR 170', '(64.2%)', '21% downside'."""
    s = str(cell or "")
    if _FOREIGN.search(s):
        return None, None
    c = re.search(r"(?:CMP|price)\s*(?:of|:|is)?\s*" + _CUR + _N, s, re.I)
    cmp_ = _f(c.group(1)) if c else None
    m = re.search(r"([(+\-−–])?\s*(\d+(?:\.\d+)?)\s*%", s)
    if not m or re.search(r"discount|premium|peers", s, re.I):
        return None, cmp_
    neg = (m.group(1) in ("-", "−", "–") or re.search(r"downside", s, re.I) is not None
           and not re.search(r"upside", s, re.I)
           or (m.group(1) == "(" and re.match(r"\s*\(\s*[\d.]+\s*%\s*\)\s*$", s) is not None))
    return (-1 if neg else 1) * float(m.group(2)), cmp_


# ───────────────────────────── reading the summaries ────────────────────────
_HEAD = re.compile(r"^[#*\s]*-{2,3}\s*\**\s*(.+?)\s*\**\s*-{2,3}[\s*]*$")
_HEAD2 = re.compile(r"^#{2,5}\s+(.+)$")
_SKIP_HEAD = re.compile(r"section|summary|analyst view|financials|positives|risks|themes|flags|"
                        r"key statements|guidance|header", re.I)


def _cells(line):
    return [c.strip(" *") for c in line.strip().strip("|").split("|")]


def _col(hdr, pat):
    return next((i for i, h in enumerate(hdr) if re.search(pat, h, re.I)), None)


def target_rows(md: str):
    """Yield {head, cell, rating, upside, broker, cmp} for every row of every Target Price table."""
    lines = str(md or "").split("\n")
    head = ""
    for i, ln in enumerate(lines):
        s = ln.strip()
        # a heading is short; the pattern crawls on the odd 20,000-character table line
        short = len(s) <= 200 and s[:1] in "#*-"
        m = _HEAD.match(s) if short else None
        if m:
            head = m.group(1).strip("* ")
            continue
        m = _HEAD2.match(s) if short else None
        if m and not _SKIP_HEAD.search(m.group(1)):
            head = m.group(1).strip("* ")
            continue
        if not (s.startswith("|") and re.search(r"target price|price target|\b(?:target|tp)\s*\(", s, re.I)):
            continue
        hdr = _cells(s)
        tc = _col(hdr, r"^(?:\w+\s)?(?:target price|price target)\b[^\d]{0,20}$")
        if tc is None:                                      # "| Brokerage | CMP | Target (₹) | …"
            tc = _col(hdr, r"^(?:target|tp)\s*\((?:₹|rs\.?|inr)\)$")
        if tc is None or len(hdr) < 2 or any(re.search(r"\d", h) for h in hdr):
            continue                                        # a data row that mentions a target
        rc = _col(hdr, r"rating")
        rc = _col(hdr, r"reco") if rc is None else rc
        uc, bc, pc = _col(hdr, r"upside"), _col(hdr, r"^broker"), _col(hdr, r"^cmp\b")
        cc = _col(hdr, r"^(?:company|stock|name|bank)\b")
        for q in lines[i + 1:]:
            if not q.strip().startswith("|"):
                break
            if re.fullmatch(r"[\s|:\-]+", q):
                continue
            c = _cells(q)
            if tc >= len(c):
                continue
            get = lambda k: c[k] if k is not None and k < len(c) else ""   # noqa: E731
            yield dict(head=get(cc) or head, cell=c[tc], rating=get(rc), upside=get(uc),
                       broker=get(bc), cmp=get(pc))


# ───────────────────────────── stock mapping ────────────────────────────────
_DROP = {"limited", "ltd", "private", "pvt", "the", "company", "co", "india"}


def name_key(name) -> str:
    s = re.sub(r"\([^)]*\)", " ", str(name).lower()).replace("&", " and ")
    s = re.sub(r"^\s*\d+[.)]\s*", "", s).replace("'", "").replace("’", "")
    s = re.sub(r"\b((?:[a-z]\.\s?){2,})", lambda m: re.sub(r"[.\s]", "", m.group(1)) + " ", s)
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]+", " ", s).split() if w not in _DROP)


_FOREIGN_TICKER = re.compile(r"(?:[\s.:](?:KS|KQ|T|DE|PA|L|LN|LSE|US|UN|UW|HK|TT|TW|JP|JT|GR|FP|SW|CH|SS|SZ|SP|AU|N|O|OQ|"
                             r"NYSE|NASDAQ)|\.S|^(?:NYSE|NASDAQ|LON|HKG|TYO)\s?:.*)$", re.I)


class Mapper:
    """Company as written in a note -> ISIN. A wrong stock is worse than a missing one, so
    a ticker counts only when the name agrees, and a partial name only when it is unique."""

    def __init__(self, universe: pd.DataFrame, aliases: pd.DataFrame | None = None):
        self.name, self.by_sym, self.by_name = {}, {}, defaultdict(set)
        self._memo = {}
        self.sym = {}
        for r in universe.fillna("").to_dict("records"):
            isin = str(r.get("isin", "")).strip().upper()
            if not isin.startswith("INE"):
                continue                 # funds, and part-paid lines that share the company's name
            self.name[isin] = str(r.get("name", "")).strip()
            self.sym[isin] = str(r.get("nse_symbol") or r.get("bse_symbol") or "").strip().upper()
            for c in ("nse_symbol", "bse_symbol"):
                if str(r.get(c, "")).strip():
                    self.by_sym[str(r[c]).strip().upper()] = isin
            k = name_key(r.get("name"))
            if k:
                self.by_name[k].add(isin)
        self.alias = {}
        if aliases is not None:
            for a, i in zip(aliases["alias"], aliases["isin"]):
                self.alias[name_key(a)] = str(i).strip().upper()

    @staticmethod
    def _agree(a: str, b: str) -> bool:
        """Every word of the written name fits the listed name ("acme solar" does not fit
        "acme resources"), or the written name is its initials / the words run together."""
        a, b = [w for w in a.split() if w != "and"], [w for w in b.split() if w != "and"]
        if not a or not b:
            return False
        fits = all(any(x[:4] == y[:4] or y[0] == x for y in b) for x in a)
        joined, listed = "".join(a), "".join(b)
        initials = len(a[0]) >= 3 and "".join(w[0] for w in b).startswith(a[0])
        return fits or initials or (min(len(joined), len(listed)) >= 5
                                    and (listed.startswith(joined) or joined.startswith(listed)))

    def resolve(self, raw: str):
        raw = str(raw or "").strip()
        if raw not in self._memo:
            self._memo[raw] = self._resolve(raw)
        return self._memo[raw]

    def _resolve(self, raw: str):
        ticks = [t.strip().upper() for t in re.findall(r"\(([^()]*)\)", raw)]
        if any(_FOREIGN_TICKER.search(t) for t in ticks):
            return "", "foreign listing"
        k = name_key(raw)
        shared = self.by_name.get(k, ()) if len(self.by_name.get(k, ())) > 1 else ()
        if k in self.alias and not shared:                  # "-" in the file = known, unlisted
            return (self.alias[k], "alias") if self.alias[k] != "-" else ("", "unlisted")
        if len(self.by_name.get(k, ())) == 1:
            return next(iter(self.by_name[k])), "name"
        for t in ticks:
            t = re.sub(r"^(?:NSE|BSE)\s*:\s*|\s*[.:\s](?:IN|IS|IB|NS|BO|BSE|NSE)(?:\s+EQUITY)?$", "", t).strip()
            if re.fullmatch(r"INE[A-Z0-9]{9}", t) and t in self.name:
                return t, "isin"
            if t in self.by_sym and self._agree(k, name_key(self.name[self.by_sym[t]])):
                return self.by_sym[t], "ticker+name"
        if shared:                  # "SKF India" and "SKF India (Industrial)": the extra word decides
            words = {i: set(re.findall(r"[a-z]{4,}", self.name[i].lower())) for i in shared}
            said = set(re.findall(r"[a-z]{4,}", raw.lower()))
            own = [i for i in shared if said & (words[i] - set().union(*(words[j] for j in shared if j != i)))]
            if len(own) == 1:
                return own[0], "name"
            if k in self.alias and self.alias[k] != "-":
                return self.alias[k], "alias"
        if len(k) >= 4:
            hits = set()
            for n, ids in self.by_name.items():
                # letters, not words: "torrent pharma" finds "torrent pharmaceuticals", and
                # "sun pharma" finds two companies and so is left to the alias file
                if n.startswith(k) or (len(n.split()) >= 2 and k.startswith(n + " ")):
                    hits |= ids
            if len(hits) == 1:
                return hits.pop(), "unique name start"
        s = re.sub(r"\([^)]*\)", "", raw).strip().upper()
        if s in self.by_sym:
            return self.by_sym[s], "symbol as name"
        return "", "not found"


BROKERS = [("360 one", "360 ONE"), ("iifl", "IIFL"), ("antique", "Antique"), ("nuvama", "Nuvama"),
           ("motilal", "Motilal Oswal"), ("mofsl", "Motilal Oswal"), ("jefferies", "Jefferies"),
           ("ventura", "Ventura"), ("prabhudas", "Prabhudas Lilladher"), ("plindia", "Prabhudas Lilladher"),
           ("pl capital", "Prabhudas Lilladher"), ("pl research", "Prabhudas Lilladher"),
           ("pl advisory", "Prabhudas Lilladher"), ("mncl", "Monarch"), ("kaviraj", "Kaviraj"),
           ("angel one", "Angel One"), ("aditya birla money", "Aditya Birla Money"), ("nomura", "Nomura"), ("centrum", "Centrum"),
           ("choice", "Choice"), ("systematix", "Systematix"), ("emkay", "Emkay"),
           ("jm financial", "JM Financial"), ("hsie", "HDFC Securities"), ("hdfc sec", "HDFC Securities"),
           ("icici sec", "ICICI Securities"), ("icici direct", "ICICI Direct"), ("icicidirect", "ICICI Direct"),
           ("dolat", "Dolat"), ("j.p. morgan", "J.P. Morgan"), ("jpmorgan", "J.P. Morgan"),
           ("jp morgan", "J.P. Morgan"), ("sharekhan", "Mirae Sharekhan"), ("morgan stanley", "Morgan Stanley"),
           ("goldman", "Goldman Sachs"), ("bofa", "BofA"), ("bank of america", "BofA"), ("citi", "Citi"),
           ("ubs", "UBS"), ("clsa", "CLSA"), ("macquarie", "Macquarie"), ("hsbc", "HSBC"),
           ("bernstein", "Bernstein"), ("kotak", "Kotak"), ("axis cap", "Axis Capital"),
           ("axis sec", "Axis Securities"), ("elara", "Elara"), ("ambit", "Ambit"), ("investec", "Investec"),
           ("equirus", "Equirus"), ("anand rathi", "Anand Rathi"), ("geojit", "Geojit"),
           ("sbi sec", "SBI Securities"), ("sbicap", "SBICAP"), ("yes sec", "YES Securities"),
           ("incred", "InCred"), ("dam capital", "DAM Capital"), ("philip", "PhillipCapital"),
           ("phillip", "PhillipCapital"), ("sunidhi", "Sunidhi"), ("ashika", "Ashika"),
           ("kantilal", "KC Securities"), ("religare", "Religare"), ("monarch", "Monarch"),
           ("keynote", "Keynote"), ("bob cap", "BOB Capital"), ("bobcaps", "BOB Capital"),
           ("nirmal bang", "Nirmal Bang"), ("arihant", "Arihant"), ("asit c", "Asit C Mehta"),
           ("lkp", "LKP"), ("way2wealth", "Way2Wealth"), ("deven choksey", "Deven Choksey"),
           ("idbi cap", "IDBI Capital"), ("b&k", "B&K Securities"), ("batlivala", "B&K Securities"),
           ("avendus", "Avendus Spark"), ("spark", "Avendus Spark"), ("barclays", "Barclays")]
_NO_BROKER = {"", "na", "n/a", "nan", "none", "unknown", "research intake", "raw", "other"}


def broker_name(source: str, file_name: str = "") -> str:
    """One name per broker; the notes spell Motilal Oswal alone in several ways."""
    s = str(source or "").replace("_", " ").strip()
    for blob in (s.lower(), re.sub(r"[_\-]+", " ", str(file_name or "").lower())):
        for key, name in BROKERS:
            if re.search(r"(?<![a-z])" + re.escape(key), blob):
                return name
    if s.lower() in _NO_BROKER:
        return "Broker not named"
    s = re.sub(r"\s*\(.*?\)", "", s)
    s = re.sub(r"(?i)[,.]?\s*\b(?:private|pvt|limited|ltd|llp|inc)\b\.?", "", s).strip(" ,.")
    return s[:40]


# ───────────────────────────── building the rows ────────────────────────────
_CASE = re.compile(r"\b(?:bull|bear)(?:ish)?(?:[\s-]case)?\b", re.I)


def extract(index: pd.DataFrame, mapper: Mapper):
    """-> (one raw row per target read, Counter of outcomes, unmapped names Counter)."""
    out, n, unmapped = [], Counter(), Counter()
    for r in index.itertuples():
        try:
            comps = json.loads(r.companies or "[]")
        except (TypeError, ValueError):
            comps = []
        proc = str(r.processed_at)[:10]
        d = pd.to_datetime(str(r.doc_date)[:10], errors="coerce", format="%Y-%m-%d")
        approx = bool(pd.isna(d) or d > pd.Timestamp(proc))
        date = proc if approx else d.date().isoformat()
        ipo = str(r.doc_type).lower() in ("ipo_note", "single_company_drhp")
        for t in target_rows(r.summary_md):
            lo, hi, why = parse_target(t["cell"])
            if why == "no number":
                continue                                    # "NA": the note gives no target
            if not why and _CASE.search(t["cell"]) and not re.search(r"\bbase\b", t["cell"], re.I):
                why = "bull or bear case"
            if not why and re.search(r"\d\s*(?:CE|PE)\b", t["rating"]):
                why = "option call"
            if not why and (re.search(r"subscribe|\bIPO\b", t["rating"], re.I)
                            or ipo and re.search(r"avoid", t["rating"], re.I)):
                why = "ipo price band"
            if why:
                n["left out: " + why] += 1
                continue
            isin, how = mapper.resolve(t["head"])
            if not isin and how == "not found" and len(comps) == 1:
                c = comps[0]
                isin, how2 = mapper.resolve(f"{c.get('name', '')} ({c.get('ticker_or_isin', '')})")
                how = f"document: {how2}" if isin else how
            if not isin:
                n["not mapped: " + how] += 1
                unmapped[(how, t["head"][:70])] += 1
                continue
            up, cmp_ = parse_upside(t["upside"])
            cmp_ = cmp_ or parse_target(t["cmp"])[0]
            n["mapped"] += 1
            out.append(dict(isin=isin, symbol=mapper.sym.get(isin, ""), company_name=mapper.name[isin],
                            name_raw=t["head"][:120], match_key=how,
                            broker=broker_name(t["broker"], "") if t["broker"] else broker_name(r.source, r.file_name),
                            rating=re.sub(r"\s+", " ", t["rating"]).strip()[:30].upper(),
                            target=lo, target_high=hi, date_given=date, date_is_approx=approx,
                            last_repeated="", n_notes=1, horizon=horizon(t["cell"], date), upside_stated=up, cmp_stated=cmp_,
                            research_n=int(r.research_n), file_name=str(r.file_name)[:200],
                            source=str(r.source)[:80]))
    return pd.DataFrame(out, columns=BASE_COLS), n, unmapped


def collapse(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per stock + broker + target. A repeat of the same target keeps the first
    date (that is when the call was made) and records when it was last repeated."""
    rows = []
    d = raw.sort_values(["isin", "broker", "date_given", "research_n"], kind="stable")
    for _, g in d.groupby(["isin", "broker"], sort=False):
        live = {}                                           # target -> its open row
        for r in g.to_dict("records"):
            key = (r["target"], r["target_high"])
            cur = live.get(key)
            if cur is None:
                # a different target on a later date closes the older ones
                live = {k: v for k, v in live.items() if v["date_given"] == r["date_given"]
                        or v["last_repeated"] == r["date_given"]}
                live[key] = r
                rows.append(r)
                continue
            cur["n_notes"] += 1
            if r["date_given"] > cur["date_given"]:
                cur["last_repeated"] = r["date_given"]
            for c in ("upside_stated", "cmp_stated"):
                if pd.isna(cur[c]) and r["date_given"] == cur["date_given"]:
                    cur[c] = r[c]
            if cur["rating"] in ("", "NA") and r["rating"] not in ("", "NA"):
                cur["rating"] = r["rating"]
    return pd.DataFrame(rows, columns=BASE_COLS)


# ───────────────────────────── how it is doing ──────────────────────────────
_POSITIVE = re.compile(r"\b(?:BUY|ADD|ACCUMULATE|OUTPERFORM|OVERWEIGHT|OW|LONG)\b")


def price_frame(odf) -> pd.DataFrame | None:
    """OHLC sorted by day, or None. Accepts the Drive OHLCV frames as they are."""
    if odf is None or len(odf) == 0 or "date" not in odf.columns:
        return None
    d = pd.DataFrame({"date": pd.to_datetime(odf["date"], errors="coerce")})
    for c in ("high", "low", "close"):
        d[c] = pd.to_numeric(odf[c], errors="coerce").values if c in odf.columns else float("nan")
    if getattr(d["date"].dt, "tz", None) is not None:
        d["date"] = d["date"].dt.tz_localize(None)
    d = d[(d["close"] > 0) & d["date"].notna()].sort_values("date")
    return d.reset_index(drop=True) if len(d) else None


def _split(f):
    return next((float(r) for r in SPLIT_RATIOS if abs(f / r - 1) <= SPLIT_TOL), None)


def evaluate(row: dict, px: pd.DataFrame | None) -> dict:
    """Where the price is on its way to the target.
      achieved % = (now - then) / (target - then); works for targets below the price too
      hit        = a later day's high (low, for a target below the price) touched it
      at target  = within AT_TARGET_PCT when given, or a positive rating already above it
      to check   = our price disagrees with the note; kept in the table, never on a chart"""
    res = dict.fromkeys(CALC_COLS)
    cap = row.get("price_captured")
    cap = float(cap) if cap is not None and pd.notna(cap) else None
    hint = row.get("split_hint")
    hint = float(hint) if hint is not None and pd.notna(hint) else None
    res.update(price_captured=cap, split_hint=hint, split_factor=1.0, target_adj=float(row["target"]),
               hit_date="", check_reason="", status="no price")
    if px is None:
        return res
    day = pd.Timestamp(row["date_given"])
    res["price_now"] = float(px["close"].iloc[-1])
    res["price_date"] = px["date"].iloc[-1].date().isoformat()
    k = int(px["date"].searchsorted(day, side="right"))     # bars up to and including the day
    if k == 0 or (day - px["date"].iloc[k - 1]).days > MAX_BAR_GAP_DAYS:
        res["check_reason"] = "no price on the target date"
        return res
    then = float(px["close"].iloc[k - 1])
    res["price_then"] = then
    if cap is None:
        res["price_captured"] = cap = then
    tgt = float(row["target"])
    up, cmp_ = row.get("upside_stated"), row.get("cmp_stated")
    up = float(up) if up is not None and pd.notna(up) else None
    implied = (float(cmp_) if cmp_ is not None and pd.notna(cmp_)
               else tgt / (1 + up / 100) if up is not None and up > -95 else None)
    if implied:
        gap = abs(tgt / then - tgt / implied) * 100
        if gap > UPSIDE_GAP_PTS:
            f = _split(implied / then)
            if f is None and hint and abs(tgt / hint / then - tgt / implied) * 100 <= UPSIDE_GAP_PTS:
                f = hint
            if f is None:
                res.update(status="to check", check_reason=f"the note's own price was about "
                           f"₹{implied:,.0f}, ours that day was ₹{then:,.0f}")
                return res
            res["split_factor"] = f
    else:
        f = _split(cap / then)                              # history restated since we read it
        if f is None and hint and tgt / then > RATIO_HIGH and RATIO_LOW <= tgt / hint / then <= RATIO_HIGH:
            f = hint
        if f:
            res["split_factor"] = f
        elif not RATIO_LOW <= tgt / then <= RATIO_HIGH:
            res.update(status="to check",
                       check_reason=f"target is {tgt / then:.2f}x our price that day, and the "
                                    f"note states no upside to confirm it")
            return res
    tgt = tgt / res["split_factor"]
    now = res["price_now"]
    res["target_adj"], res["togo_pct"] = tgt, (tgt / now - 1) * 100
    if (abs(tgt / then - 1) * 100 <= AT_TARGET_PCT
            or (tgt < then and _POSITIVE.search(str(row.get("rating") or "")))):
        res["status"] = "at target when given"
        return res
    res["achieved_pct"] = (now - then) / (tgt - then) * 100
    touched = (px["high"].values[k:] >= tgt) if tgt > then else (px["low"].values[k:] <= tgt)
    if touched.any():
        res.update(status="hit", hit_date=px["date"].iloc[k + int(touched.argmax())].date().isoformat())
    else:
        res["status"] = "moving towards" if res["achieved_pct"] > 0 else "moved away"
    return res


def split_hints(rows: list[dict]) -> dict:
    """{isin: (factor, latest date)} from targets whose own stated price proved the split, so
    that stock's other targets up to that date, with no stated price, can use it too."""
    out = {}
    for r in rows:
        if (r.get("split_factor") or 1) > 1 and (pd.notna(r["upside_stated"]) or pd.notna(r["cmp_stated"])):
            f, d = out.get(r["isin"], (r["split_factor"], ""))
            out[r["isin"]] = (f if f == r["split_factor"] else None, max(d, r["date_given"]))
    return {k: v for k, v in out.items() if v[0]}


def days_since(date, today=None) -> int:
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    return int((today.normalize() - pd.Timestamp(date)).days)


def latest_per_broker(rows: pd.DataFrame, days=WINDOW_DAYS, today=None) -> pd.DataFrame:
    """Each broker's newest target, newest first. Age counts from the date it was given."""
    if rows is None or rows.empty:
        return rows
    d = rows[rows["status"] != "to check"].sort_values(["date_given", "research_n"], ascending=False)
    d = d.drop_duplicates(["isin", "broker"])
    age = d["date_given"].map(lambda x: days_since(x, today))
    return d[age <= days]


# ───────────────────────────── callout HTML ─────────────────────────────────
_ST_COL = {"hit": "#1a7a3a", "moving towards": "#1565c0", "moved away": "#c0392b"}


def _rs(v):
    if v is None or pd.isna(v):
        return "—"
    return f"₹{v:,.0f}" if v >= 100 else f"₹{v:,.1f}"


def _day(s):
    return pd.Timestamp(s).strftime("%d %b")


def age_chip(date, today=None) -> str:
    n = days_since(date, today)
    bg = "#1a7a3a" if n <= 30 else "#b26a00" if n <= 60 else "#8a8f98"
    return (f'<span style="background:{bg};color:#fff;border-radius:6px;padding:0 6px;'
            f'font-size:10.5px;white-space:nowrap">{n}d old</span>')


def progress_bar(r) -> str:
    """Bar from the price on the target date (left) to the target (right)."""
    st, a = r["status"], r["achieved_pct"]
    if st == "at target when given":
        return '<span style="color:#666">at / above target when given</span>'
    if a is None or pd.isna(a):
        return '<span style="color:#999">no price</span>'
    col = _ST_COL.get(st, "#777")
    fill = 100 if st == "hit" else max(0.0, min(100.0, float(a)))
    bar = (f'<span style="display:inline-block;width:110px;height:9px;border-radius:5px;'
           f'background:#dfe3ea;vertical-align:middle;overflow:hidden"><span style="display:block;'
           f'height:9px;width:{fill:.0f}%;background:{col}"></span></span>')
    txt = (f"✅ hit {_day(r['hit_date'])}" if st == "hit"
           else f"{a:.0f}%" if st == "moving towards" else "▼ over -100%" if a < -100 else f"▼ {a:.0f}%")
    return f'{bar} <b style="color:{col};white-space:nowrap">{txt}</b>'


_TD = 'style="padding:2px 8px 2px 0;font-size:12px;white-space:nowrap;vertical-align:middle"'
_TH = ('style="padding:2px 8px 2px 0;font-size:10.5px;color:#666;font-weight:600;text-align:left;'
       'white-space:nowrap"')
HEADERS = ("Given", "Age", "Broker", "Rating", "Target", "Price then → now", "Achieved", "Still to go")


def _pct(v) -> str:
    return "0%" if abs(v) < 0.5 else f"{v:+.0f}%"


def target_cells(r, today=None) -> list[str]:
    hi = r.get("target_high")
    f = r.get("split_factor") or 1.0
    tgt = _rs(r["target_adj"])
    if hi is not None and pd.notna(hi) and hi > r["target"]:
        tgt += "–" + _rs(hi / f).lstrip("₹")
    chg = ""
    if pd.notna(r["price_then"]) and pd.notna(r["price_now"]):
        c = (r["price_now"] / r["price_then"] - 1) * 100
        chg = (f' <span style="color:{"#1a7a3a" if c >= 0 else "#c0392b"}">({_pct(c)})</span>')
    rep = (f' <span style="color:#777;font-size:10.5px">repeated {_day(r["last_repeated"])}</span>'
           if r.get("last_repeated") else "")
    if r.get("horizon"):
        tgt += f' <span style="color:#777;font-size:10.5px">by {r["horizon"]}</span>'
    split = ' <span style="color:#777;font-size:10.5px">split-adjusted</span>' if f != 1.0 else ""
    togo = r.get("togo_pct")
    return [("~" if r.get("date_is_approx") else "") + _day(r["date_given"]) + rep,
            age_chip(r["date_given"], today), f'<b>{_html.escape(str(r["broker"]))}</b>',
            _html.escape("" if str(r["rating"]) in ("NA", "nan", "None") else str(r["rating"]).replace("*", "").strip().title()[:24]),
            f"<b>{tgt}</b>{split}", f'{_rs(r["price_then"])} → {_rs(r["price_now"])}{chg}',
            progress_bar(r),
            "—" if togo is None or pd.isna(togo) or r["status"] == "hit" else _pct(togo)]


def table_html(rows, today=None) -> str:
    body = "".join("<tr>" + "".join(f"<td {_TD}>{c}</td>" for c in target_cells(r, today)) + "</tr>"
                   for r in rows)
    return (f'<table style="border-collapse:collapse;width:auto">'
            f'<tr>{"".join(f"<th {_TH}>{h}</th>" for h in HEADERS)}</tr>{body}</table>')


def callout(rows: pd.DataFrame, odf=None, days=WINDOW_DAYS, today=None) -> str:
    """The chart panel: every broker's latest target of the last `days`. "" when none.
    Measured afresh on the page's own prices when they are given."""
    if rows is None or rows.empty:
        return ""
    recs = rows.to_dict("records")
    px = price_frame(odf)
    if px is not None:
        recs = [{**r, **evaluate(r, px)} for r in recs]
    d = latest_per_broker(pd.DataFrame(recs), days, today)
    if d.empty:
        return ""
    n = len(d)
    return ('<div class="ptgt" style="background:#eef0fb;border-left:3px solid #283593;padding:6px 10px;'
            'font-size:12.5px;color:#222;margin:3px 0;line-height:1.5;overflow-x:auto">'
            f'🎯 <b style="font-size:13px;color:#283593">Price targets</b>'
            f'<span style="color:#666"> — {n} broker{"s" if n != 1 else ""} in {days} days</span>'
            + table_html(d.to_dict("records"), today) + "</div>")


class Targets:
    """The table, grouped by symbol, for the chart pages. A missing or unreadable table
    gives no callouts; it must never stop a page."""

    def __init__(self, table: pd.DataFrame | None):
        ok = table is not None and len(table) and {"symbol", "target", "status"} <= set(table.columns)
        self.by = ({k: g for k, g in table.groupby(table["symbol"].astype(str).str.upper()) if k}
                   if ok else {})

    @classmethod
    def from_drive(cls, reader):
        try:
            return cls(reader())
        except Exception as e:                              # noqa: BLE001
            log(f"  price targets unavailable, pages built without them: {type(e).__name__}: {str(e)[:80]}")
            return cls(None)

    def card(self, sym, odf=None) -> str:
        try:
            return callout(self.by.get(str(sym).upper()), odf)
        except Exception as e:                              # noqa: BLE001
            log(f"  price target callout skipped for {sym}: {type(e).__name__}: {str(e)[:80]}")
            return ""


# ───────────────────────────── the Price targets page ───────────────────────
def recent_stocks(table, days=WINDOW_DAYS, today=None) -> list[str]:
    """Symbols with a usable target in the window, newest target first."""
    d = latest_per_broker(table, days, today)
    return [s for s in d.drop_duplicates("symbol")["symbol"] if s]


def page(table, omap, n_stocks=PAGE_STOCKS, today=None):
    """-> (ranked stocks, {symbol: target line}, the 'new in 7 days' section, title note).
    Everything is measured on the page's own prices, not on last night's numbers."""
    age = table["date_given"].map(lambda x: days_since(x, today))
    pxs = {s: price_frame(f) for s, f in omap.items()}
    recs = [{**r, **evaluate(r, pxs.get(r["symbol"]))} for r in table[age <= WINDOW_DAYS].to_dict("records")
            if r["symbol"]]
    d = pd.DataFrame(recs, columns=BASE_COLS + CALC_COLS)
    d = d[d["price_now"].notna()]
    newest = latest_per_broker(d, today=today)
    top = newest.drop_duplicates("symbol").head(n_stocks).copy()
    top["togo_pct"] = pd.to_numeric(top["togo_pct"], errors="coerce")
    top = top.sort_values("togo_pct", ascending=False, kind="stable", na_position="last").reset_index(drop=True)
    ranked = pd.DataFrame({"symbol": top["symbol"], "_pfname": top["company_name"].map(_html.escape)})
    lines = {r["symbol"]: {"t": r["date_given"], "p": round(float(r["target_adj"]), 2),
                           "x": f'{r["broker"]} {_rs(r["target_adj"])}'} for r in top.to_dict("records")}
    pos = {s: i for i, s in enumerate(top["symbol"])}

    in_week = d["date_given"].map(lambda x: days_since(x, today)) <= NEW_DAYS
    new = d[in_week & (d["status"] != "to check")].sort_values(
        ["date_given", "togo_pct"], ascending=[False, False])
    n_check = int((in_week & (d["status"] == "to check")).sum())
    st = Counter(new["status"])
    chips = " ".join(
        f'<span style="background:{c};color:#fff;border-radius:6px;padding:2px 9px;font-weight:700">{st[k]} {t}</span>'
        for k, t, c in (("hit", "already hit", _ST_COL["hit"]),
                        ("moving towards", "moving towards", _ST_COL["moving towards"]),
                        ("moved away", "moved away", _ST_COL["moved away"]),
                        ("at target when given", "at target when given", "#777")) if st[k])
    rows = ""
    for r in new.to_dict("records"):
        nm = f'<b>{_html.escape(r["symbol"])}</b>'
        if r["symbol"] in pos:
            nm = f'<a href="#ch{pos[r["symbol"]]}" style="color:#1a3d6e;text-decoration:none">{nm}</a>'
        nm += f' <span style="color:#777;font-size:11px">{_html.escape(r["company_name"][:34])}</span>'
        rows += (f'<tr style="border-top:1px solid #eceff4"><td {_TD}>{nm}</td>'
                 + "".join(f"<td {_TD}>{c}</td>" for c in target_cells(r, today)) + "</tr>")
    head = "".join(f"<th {_TH}>{h}</th>" for h in ("Stock", *HEADERS))
    prelude = (
        '<div style="background:#fff;border:1px solid #e3e7ee;border-radius:8px;padding:10px 12px;'
        'max-width:1100px;margin:0 auto 14px;box-sizing:border-box;overflow-x:auto">'
        f'<div style="font-size:15px;font-weight:800;color:#283593">New targets in the last {NEW_DAYS} days</div>'
        f'<div style="font-size:12px;color:#444;margin:5px 0 8px">{len(new)} targets on '
        f'{new["symbol"].nunique()} stocks &nbsp; {chips}'
        + (f' &nbsp;<span style="color:#777">{n_check} more left out: our price disagrees with the note '
           f'(listed in the Excel sheet "to check")</span>' if n_check else "") + "</div>"
        + (f'<table style="border-collapse:collapse;width:100%">{"<tr>" + head + "</tr>"}{rows}</table>' if rows
           else '<div style="color:#777;font-size:12px">None.</div>')
        + '<div style="font-size:11px;color:#777;margin-top:8px">Achieved = how much of the way from the price on '
          'the target date to the target has been covered. Still to go = from today\'s price to the target. '
          'These are brokers\' opinions, collected from your research; they are not advice.</div></div>')
    n = len(ranked)
    since = _day(newest.drop_duplicates("symbol").head(n_stocks)["date_given"].min()) if n else ""
    note = f"the {n} stocks with the newest targets (since {since}), most still to go first"
    return ranked, lines, prelude, note


# ───────────────────────────── main ─────────────────────────────────────────
def save_xlsx(df: pd.DataFrame, path: Path):
    x = df.copy()
    x.insert(12, "days_since", [days_since(d) for d in x["date_given"]])
    for c in ("target_adj", "price_then", "price_now", "achieved_pct", "togo_pct", "price_captured"):
        x[c] = pd.to_numeric(x[c], errors="coerce").round(2)
    x = x.sort_values(["date_given", "company_name"], ascending=[False, True])
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        x[x["status"] != "to check"].to_excel(w, sheet_name="targets", index=False)
        x[x["status"] == "to check"].to_excel(w, sheet_name="to check", index=False)
        for ws in w.sheets.values():
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                ws.column_dimensions[cell.column_letter].width = 26 if cell.value in (
                    "company_name", "name_raw", "broker", "file_name", "check_reason") else 13


def main():
    ap = argparse.ArgumentParser(description="Broker price targets from the daily research")
    ap.add_argument("--dry-run", action="store_true", help="read only; writes nothing to Drive or the ledger")
    ap.add_argument("--report-dir", default="", help="also write table + unmapped list here (allowed in a dry run)")
    ap.add_argument("--all-prices", action="store_true",
                    help=f"measure every target, not only those of the last {WINDOW_DAYS} days")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:                                   # noqa: BLE001
            pass

    import build_gallery as BG                              # loads .env; Drive helpers + cache
    from _extractor_base import find_file, isin_symbol_map, upload_bytes
    drive = BG._drive()
    idx = BG._folder(drive, "company_repo/_index")
    local = LEDGER_DIR / "research_index.parquet"
    index = pd.read_parquet(local) if local.exists() else BG._read_parquet(drive, idx, local.name)
    uni = BG._read_csv(drive, idx, "company_universe.csv")
    if index.empty or uni.empty:
        sys.exit("research_index or company_universe is empty/unreadable: nothing written")
    mapper = Mapper(uni, pd.read_csv(ALIAS_FILE) if os.path.exists(ALIAS_FILE) else None)
    # the name of each price file = the symbol the chart pages use
    master = BG._read_csv(drive, BG._folder(drive, "universe"), "master_list.csv")
    mapper.sym.update({k: v for k, v in isin_symbol_map(master).items() if k in mapper.name and v})

    raw, counts, unmapped = extract(index, mapper)
    df = collapse(raw)
    log(f"documents read: {len(index):,}")
    for k, v in counts.most_common():
        log(f"  {k}: {v:,}")
    log(f"targets after merging repeats: {len(df):,} for {df['isin'].nunique():,} stocks")

    old = BG._read_parquet(drive, idx, TABLE)
    if old.empty and (LEDGER_DIR / TABLE).exists():         # unreadable tonight: the PC's copy
        log("Drive copy not readable: using the local copy of the last run")
        old = pd.read_parquet(LEDGER_DIR / TABLE)
    if len(old) and len(df) < len(old) * KEEP_ROWS_PCT / 100:
        sys.exit(f"refusing to save: {len(df):,} rows now vs {len(old):,} before")
    key = ["isin", "broker", "target", "date_given"]
    if len(old):
        prev = old.drop_duplicates(key)[key + CALC_COLS]
        df = df.merge(prev, on=key, how="left")
    else:
        for c in CALC_COLS:
            df[c] = None
    todo = df["price_now"].isna() | (df["date_given"].map(days_since) <= WINDOW_DAYS) | a.all_prices
    syms = sorted({s for s in df.loc[todo, "symbol"] if s})
    log(f"pricing {int(todo.sum()):,} targets on {len(syms):,} stocks…")
    omap = BG._bulk_parquet(drive, BG._folder(drive, "data/ohlcv"), syms,
                            cache=BG.ParquetCache(enabled=True), what="OHLCV", max_missing_pct=5)
    pxs = {s: price_frame(f) for s, f in omap.items()}
    recs = df.to_dict("records")
    for r, t in zip(recs, todo):
        if t:
            r.update(evaluate(r, pxs.get(r["symbol"])))
    hints = split_hints(recs)
    for r, t in zip(recs, todo):
        f, d = hints.get(r["isin"], (None, ""))
        if t and r["status"] == "to check" and f and r["date_given"] <= d:
            r["split_hint"] = f
            r.update(evaluate(r, pxs.get(r["symbol"])))
    df = pd.DataFrame(recs, columns=BASE_COLS + CALC_COLS)
    for c in ("target", "target_high", "upside_stated", "cmp_stated", "price_captured", "split_hint", "split_factor",
              "target_adj", "price_then", "price_now", "achieved_pct", "togo_pct"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("last_repeated", "price_date", "hit_date", "check_reason", "status"):
        df[c] = df[c].fillna("").astype(str)
    log("status: " + ", ".join(f"{k} {v:,}" for k, v in df["status"].value_counts().items()))
    log(f"split-adjusted: {int((df['split_factor'] > 1).sum())}")
    age = df["date_given"].map(days_since)
    for d in (7, 30, 90):
        log(f"  stocks with a target in {d} days: {df.loc[age <= d, 'isin'].nunique()}")

    if a.report_dir:
        out = Path(a.report_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / TABLE, index=False)
        save_xlsx(df, out / "price_targets.xlsx")
        pd.DataFrame([(h, n, c) for (h, n), c in unmapped.most_common()],
                     columns=["reason", "name", "targets"]).to_csv(out / "unmapped.csv", index=False,
                                                                    encoding="utf-8-sig")
        log(f"report written to {out}")
    if a.dry_run:
        log("DRY RUN: nothing written to Drive or the ledger")
        return
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    BG._dc(lambda: upload_bytes(BG._drive(), idx, TABLE, buf.getvalue(), "application/octet-stream",
                                existing_id=find_file(BG._drive(), idx, TABLE)), label=TABLE)
    if LEDGER_DIR.exists():
        df.to_parquet(LEDGER_DIR / TABLE, index=False)
        try:
            save_xlsx(df, LEDGER_DIR / "price_targets.xlsx")
        except PermissionError:
            log("price_targets.xlsx is open in Excel: not refreshed this time")
    log(f"saved {TABLE}: {len(df):,} rows")


if __name__ == "__main__":
    main()
