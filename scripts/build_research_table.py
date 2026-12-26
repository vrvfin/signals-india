r"""
build_research_table.py — one table of what every research document says about every company.

Built 2026-12-24 for the Research Desk (plan: .claude/plans/research-desk.md). The daily
research run stores targets, ratings, guidance and risks only as TEXT inside the summaries;
this turns them into columns you can filter, by rules (no AI call).

Reads  (local, written nightly by research_rag.py build):  _rag/chunks.parquet
       research_index.parquet (processed date), pdf_text_index.sqlite (PDF path by sha256)
       company_universe.csv from Drive (cached in _rag/desk_universe.csv, refreshed weekly)
Writes (local only):  _rag/research_table.parquet  +  _rag/research_table.xlsx

One row per document x company; a document that lists several brokers' calls on one company
gives one row per call; a document with no company section gives one row for the document.
It is a DERIVED view, rebuilt from scratch each time — not a document queue (CLAUDE.md rule 7).

target_status   ok        one readable target price
                range     low-high target (target_price = low, target_high = high)
                unclear   something is written but it is not one clean target: see target_raw
                none      the document gives no target
currency_note   'assumed INR' when the document printed a bare number for an Indian company

    python scripts/build_research_table.py --dry-run     # counts + samples, writes nothing
    python scripts/build_research_table.py [--no-drive]  # --no-drive: use the cached universe
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
ROOT = SCRIPTS.parent
RAG = Path(os.environ.get("RESEARCH_RAG_DIR", ROOT / "_rag"))
LEDGER = Path(os.getenv("RESEARCH_INTAKE_DIR", r"D:\EMA_Screener\research_intake")) / "_ledger"
CHUNKS = RAG / "chunks.parquet"
UNIVERSE = RAG / "desk_universe.csv"
OUT, OUT_XLSX = RAG / "research_table.parquet", RAG / "research_table.xlsx"
UNIVERSE_DAYS = 7

COLS = ["date", "date_basis", "broker", "broker_key", "doc_type", "company", "symbol", "isin", "matched", "rating",
        "stance", "call_type", "target_price", "target_high", "currency", "currency_note", "target_status",
        "target_raw", "upside", "thesis", "financials", "guidance", "positives", "risks", "doc_summary",
        "research_n", "file_name", "pdf_path", "doc_hash"]


# ============================================================================ targets
_CUR = [("INR", r"₹|\bINR|\bRs\.?|\bRE\b"), ("USD", r"US\$|\bUSD|(?<![A-Z])\$"), ("EUR", r"€|\bEUR"),
        ("GBP", r"£|\bGBP"), ("JPY", r"¥|\bJPY"), ("KRW", r"₩|\bKRW|^W(?=\d)"), ("TWD", r"NT\$|\bTWD"),
        ("CNY", r"\bCNY|\bRMB"), ("HKD", r"HK\$|\bHKD"), ("SGD", r"(?<!U)S\$|\bSGD"), ("AUD", r"A\$|\bAUD"),
        ("NOK", r"\bNOK"), ("MYR", r"\bMYR"), ("THB", r"\bTHB"), ("BRL", r"R\$|\bBRL"), ("CAD", r"C\$|\bCAD"),
        ("CHF", r"\bCHF"), ("IDR", r"\bIDR"), ("SEK", r"\bSEK"), ("DKK", r"\bDKK"), ("PHP", r"\bPHP")]
_NUM = r"\d[\d,]*(?:\.\d+)?"
_NOT_TARGET = re.compile(r"(?i)price band|ipo|issue price|m\.?\s?cap|market cap|\bcr\b|crore|\bbn\b|billion|\bmn\b|"
                         r"million|lakh|/\s?(?:t|kg|oz|bbl|mt|ton|tonne|unit)\b|%|\bx\b|support|resistance|stop")
_NA = re.compile(r"(?i)^\W*(?:n\s?/?\s?a|nil|none|not\s.*|nr|unrated|-|–|—)?\W*$|^\W*n/?a\b")


def currency_of(text: str) -> str:
    """The one currency named, '' if none, '?' if several."""
    t = text
    found = set()
    # specific dollar signs first, so "HK$" is not also read as "$"
    for code, rx in sorted(_CUR, key=lambda c: c[0] == "USD"):
        flags = 0 if code in ("KRW", "USD") else re.I
        if re.search(rx, t, flags):
            found.add(code)
            t = re.sub(rx, " ", t, flags=flags)
    return "" if not found else (found.pop() if len(found) == 1 else "?")


def parse_target(raw: str) -> dict:
    """'INR 1,460' -> 1460 INR ok. Never guesses: anything that is not one price (or one
    low-high range) keeps its text and is marked 'unclear'."""
    out = dict(target_price=None, target_high=None, currency="", target_status="none")
    s = re.sub(r"\s+", " ", re.sub(r"[*_`]|<br\s*/?>", " ", str(raw or ""))).strip()
    if _NA.match(s) or not re.search(r"\d", s):
        return out
    # what sits in brackets explains the number ("(revised from 14,800)"); if it says the number
    # itself is only today's price, there is no target
    notes = " ".join(re.findall(r"[(\[]([^)\]]*)[)\]]", s))
    core = re.sub(r"[(\[][^)\]]*[)\]]", " ", s)
    core = re.sub(r"(?i)/\s?-|/\s?(?:sh(?:are)?)\b|per share", " ", core)
    core = re.sub(r"\s+", " ", core).strip(" .;:")
    out["target_status"] = "unclear"
    if re.fullmatch(r"(?i)\s*(?:cmp|price in doc|current(?: market)? price|ltp|entry|price band|ipo[^)]*)\s*", notes) \
            or _NOT_TARGET.search(core):
        return out
    cur = currency_of(core)
    if cur == "?":
        return out
    bare = core
    for code, rx in _CUR:
        if code == cur:
            bare = re.sub(rx, " ", bare, flags=0 if code in ("KRW", "USD") else re.I)
    bare = re.sub(r"(?i)^\s*\.|\btp\b|\btarget(?: price)?\b|[~:]", " ", bare).strip(" .~+")
    out["currency"] = cur
    f = lambda x: float(x.replace(",", ""))
    if re.fullmatch(_NUM, bare):
        v = f(bare)
        if v > 0:
            out.update(target_price=v, target_status="ok")
        return out
    m = re.fullmatch(rf"({_NUM})\s*(?:-|–|—|/|to)\s*({_NUM})", bare)
    if m:
        a, b = sorted((f(m.group(1)), f(m.group(2))))
        if a > 0 and b <= 3 * a:                       # "1500-1750", not "135 / 27"
            out.update(target_price=a, target_high=b, target_status="range")
    return out


_STANCE = [("Negative", r"\bsell\b|reduce|underperform|underweight|\bavoid\b|bearish"),
           ("Neutral", r"\bhold\b|neutral|equal[- ]?weight|market ?perform|in[- ]?line|sector ?perform"),
           ("Positive", r"\bbuy\b|\badd\b|accumulate|outperform|overweight|bullish|subscribe|o-pf|conviction")]


def stance_of(rating: str) -> str:
    """Positive / Neutral / Negative from the rating itself; '(Downgrade from BUY)' is ignored."""
    t = re.sub(r"\([^)]*\)", " ", str(rating or "")).lower()
    for name, rx in _STANCE:
        if re.search(rx, t):
            return name
    return ""


def _cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [re.sub(r"\*\*|<br\s*/?>", " ", c).strip() for c in s.split("|")]


def _role(h: str) -> str:
    h = h.lower()
    if "target" in h or re.fullmatch(r"\W*tp\b.*", h):
        return "target"
    if re.search(r"upside|downside|potential", h):
        return "upside"
    if re.search(r"broker|firm|house|analyst", h):
        return "broker"
    if re.search(r"cmp|entry|current price|stop", h):
        return "other"
    if re.search(r"rating|reco|call|view", h):
        return "rating"
    if re.search(r"thesis|rationale|comment|reason", h):
        return "thesis"
    if re.search(r"company|stock|name|scrip", h):
        return "company"
    return "other"


def _same_company(a: str, b: str) -> bool:
    n = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"(?i)\b(ltd|limited|india|the|company)\b", "", s).lower())
    a, b = n(a), n(b)
    return bool(a and b) and (a[:5] == b[:5] or a in b or b in a)


def parse_calls(body: str, company: str = "") -> list[dict]:
    """Broker calls in a card, read by COLUMN HEADER: several documents print the current price or
    the broker's name in the first column, so position alone would pick the wrong number."""
    calls, roles = [], None
    for line in body.split("\n"):
        if not line.strip().startswith("|"):
            if line.strip():
                roles = None                              # text ends a table
            continue
        cells = _cells(line)
        if all(re.fullmatch(r"[\s:\-]*", c) for c in cells):
            continue
        rr = [_role(c) for c in cells]
        if "target" in rr and not any(re.search(r"\d", c) for c in cells) and len(cells) >= 2 \
                and max(len(c) for c in cells) <= 45:
            roles = rr
            continue
        if roles is None:
            continue
        got = {}
        for role, c in zip(roles, cells):
            got.setdefault(role, c)
        if got.get("company") and company and not _same_company(got["company"], company):
            continue
        p = parse_target(got.get("target", ""))
        rating = got.get("rating", "")
        rating = "" if _NA.match(rating) else rating
        if p["target_status"] == "none" and not rating:
            continue
        clean = lambda k: "" if _NA.match(got.get(k, "")) else got.get(k, "")
        blob = f"{rating} {got.get('thesis', '')} {got.get('target', '')}".lower()
        calls.append(dict(p, target_raw=got.get("target", "") if p["target_status"] != "none" else "",
                          rating=rating, stance=stance_of(rating), upside=clean("upside"), thesis=clean("thesis"),
                          call_broker=clean("broker"),
                          call_type="technical" if re.search(r"technical|stop[- ]?loss|\bsl\b|mnths|breakout", blob)
                          else "fundamental"))
    return calls


# ============================================================================ card sections
_SECTIONS = [("financials", r"financials|technical levels|operational"), ("guidance", r"key statements|guidance"),
             ("positives", r"positives"), ("risks", r"risks|red flags"), ("view", r"analyst view")]


def split_card(body: str) -> dict[str, str]:
    out, cur = collections.defaultdict(list), "other"
    for line in body.split("\n"):
        s = line.strip()
        if s.startswith("**") and len(s) < 110 and not s.startswith("|"):
            head = s.replace("*", "").lower()
            hit = next((k for k, rx in _SECTIONS if re.match(rx, head)), None)
            if hit:
                cur = hit
                continue
        out[cur].append(line)
    res = {}
    for k, v in out.items():
        t = "\n".join(v).strip()
        res[k] = "" if _NA.match(t.split("\n")[0]) and len(t) < 40 else t
    return res


# ============================================================================ inputs
def load_universe(use_drive: bool = True) -> pd.DataFrame:
    fresh = UNIVERSE.exists() and time.time() - UNIVERSE.stat().st_mtime < UNIVERSE_DAYS * 86400
    if not fresh and use_drive:
        try:
            import research_rag as rr
            svc, root = rr._drive()
            data = rr._dl(svc, root, f"{rr.DRIVE_INDEX}/company_universe.csv")
            if data and len(pd.read_csv(io.BytesIO(data))) > 4000:
                RAG.mkdir(exist_ok=True)
                UNIVERSE.write_bytes(data)
        except Exception as e:
            print(f"  universe not refreshed from Drive ({type(e).__name__}: {str(e)[:100]}) — using the local copy")
    p = UNIVERSE if UNIVERSE.exists() else RAG / "company_universe.csv"
    return pd.read_csv(p, keep_default_na=False, dtype=str)


# Names brokers still use after a rename, or a brand unlike the registered name -> NSE symbol
ALIASES = {"ltimindtree": "LTM", "macrotech developers": "LODHA", "lakshmi machine works": "LMW",
           "hind rectifiers": "HIRECT", "paytm": "PAYTM", "lic": "LICI", "lic of": "LICI", "lt": "LT",
           "national thermal power": "NTPC", "nippon life amc": "NAM-INDIA", "nippon asset management": "NAM-INDIA",
           "l and t": "LT", "sona comstar": "SONACOMS", "bharat earth movers": "BEML", "leela hotels": "THELEELA",
           "nalco": "NATIONALUM", "au sfb": "AUBANK", "birla opus": "GRASIM", "zomato": "ETERNAL", "nykaa": "NYKAA", "policybazaar": "POLICYBZR"}


def _full(name: str) -> str:
    """The whole name, only 'Limited' and punctuation dropped."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " and "))
    return " ".join(w for w in s.split() if w not in ("limited", "ltd", "the"))


def _name_agrees(a: str, b: str, cname) -> bool:
    """First word equal (or one name inside the other), or a is b's initials."""
    x, y = cname(a).split(), cname(b).split()
    if not x or not y:
        return False
    fx, fy = "".join(x), "".join(y)
    ini = "".join(w[0] for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in ("and", "of", "the", "limited", "ltd"))
    if len(x) > 1 and len(y) > 1 and x[0] == y[0]:
        return (x[1][:4] == y[1][:4] and len(x[1]) > 1) or len(x[0]) >= 7          # "PNC Infratech" is not "PNC Media"
    return x[0] == y[0] or (min(len(fx), len(fy)) >= 5 and (fy.startswith(fx) or fx.startswith(fy))) or fx in (ini, ini[:len(fx)]) and len(fx) >= 3


def broker_name(raw: str) -> str:
    """The intake folder's name stands in when the document names no publisher."""
    raw = str(raw or "").strip()
    return "Source not named" if not raw or raw.lower() in ("research_intake", "na", "n/a", "_recovered", "raw") else raw


def broker_key(raw: str, slug: str = "") -> str:
    """One key per broker: "ICICI Securities" = "ICICI Securities Limited"."""
    if slug and slug not in ("source_other", "other"):
        return slug
    s = re.sub(r"\([^)]*\)|[^a-z0-9 ]", " ", str(raw).lower())
    s = re.sub(r"\b(ltd|limited|pvt|private|india|the|research|institutional|equities|equity|securities|broking|llp|co)\b", " ", s)
    return "_".join(s.split()) or str(raw).lower()


class Matcher:
    """Fills companies the nightly build left unmatched: a bare symbol ("TCS"), a name followed by
    a Bloomberg code ("Emami (HMN IN Equity)"), and companies listed since its universe copy."""

    def __init__(self, uni: pd.DataFrame):
        import research_rag as rr
        tax = type("T", (), {"lookup": lambda *a, **k: "", "parent": {}})()
        self.cos = rr.Companies(uni, pd.DataFrame(columns=["isin"]), tax)
        self.cname = rr._cname
        self.symbol, self._cache, self.full = {}, {}, {}
        for r in uni.itertuples():
            self.symbol[r.isin] = (r.nse_symbol or r.bse_symbol or r.bse_code).upper()
            self.full.setdefault(_full(r.name), r.isin)

    def fill(self, name: str) -> str:
        name = str(name or "").strip()
        if not name or _NA.match(name) or len(name) > 90:
            return ""
        bare = re.sub(r"\([^)]*\)", " ", name).strip()
        if re.fullmatch(r"[A-Z][A-Z0-9&\-]{2,14}", bare) and bare in self.cos.sym:
            return self.cos.sym[bare]
        return self.by_name(bare)

    def by_name(self, bare: str) -> str:
        if _full(bare) in self.full:              # "PTC Industries" and "PTC India" both shorten to "ptc"
            return self.full[_full(bare)]
        k = self.cname(re.sub(r"(?i)\bfin\b", "finance", re.sub(r"\*", " ", bare)))
        return ALIASES.get(k, "") and self.cos.sym.get(ALIASES[k], "") \
            or (self.cos.name.get(k, "") if len(k) >= 3 else "") or (self.cos.prefix.get(k) or "")

    def best(self, name: str, stored: str) -> str:
        """The company's ISIN. The nightly store reads Bloomberg codes as NSE/BSE symbols (JSW Steel
        "JSTL" -> Jeevan Scientific, measured 2026-12-24), so a stored ISIN counts only when the
        printed NAME agrees with it; otherwise the name decides, or the row stays unmatched."""
        key = (name, stored)
        if key not in self._cache:
            self._cache[key] = self._best(str(name or ""), str(stored or ""))
        return self._cache[key]

    def _best(self, name: str, stored: str) -> str:
        if not stored:
            return self.fill(name)
        bare = re.sub(r"\([^)]*\)|\*", " ", name).strip()
        flat = re.sub(r"[^A-Z0-9&]", "", bare.upper())
        if _full(bare) in self.full:
            return self.full[_full(bare)]
        exact = self.cos.name.get(self.cname(bare), "") if len(self.cname(bare)) >= 3 else ""
        if exact:
            return exact
        if flat == self.symbol.get(stored) or _name_agrees(bare, self.cos.label.get(stored, ""), self.cname):
            return stored
        return self.fill(name)


# ============================================================================ build
def _body(t: str) -> str:
    return t.split("\n\n", 1)[-1].strip()


def build(ch: pd.DataFrame, uni: pd.DataFrame, processed: dict, paths: dict) -> pd.DataFrame:
    mt = Matcher(uni)
    today = time.strftime("%Y-%m-%d")
    summ = {}
    for r in ch[ch.chunk_type == "doc_summary"].itertuples():
        summ.setdefault(r.doc_hash, _body(r.page_content)[:1200])
    rows, carded = [], set()

    def base(r) -> dict:
        d, basis = r.doc_date, "document"
        got = str(processed.get(r.doc_hash, ""))[:10]
        if not d or d > max(today, got):                   # undated, or a misread future date
            d, basis = got, "date received"
        return dict(date=d, date_basis=basis, broker=broker_name(r.source_raw), broker_key=broker_key(r.source_raw, r.source),
                    doc_type=r.doc_type, research_n=int(r.research_n),
                    file_name=r.file_name, pdf_path=paths.get(r.doc_hash, ""), doc_hash=r.doc_hash,
                    doc_summary=summ.get(r.doc_hash, ""))

    cards = ch[ch.chunk_type == "company_card"].sort_values(["doc_hash", "seq"])
    cards = cards.assign(_k=[i or n.lower().strip() for i, n in zip(cards["isin"], cards["company"])])
    for (dh, _), g in cards.groupby(["doc_hash", "_k"], sort=False):
        r = g.iloc[0]
        body = "\n".join(_body(t) for t in g.page_content)
        isin = mt.best(r["company"], r["isin"])
        sec = split_card(body)
        carded.add(dh)
        name = mt.cos.label.get(isin, "") or r["company"]
        common = dict(base(r), company=name, isin=isin, symbol=mt.symbol.get(isin, ""), matched=bool(isin),
                      **{k: sec.get(k, "")[:3000] for k in ("financials", "guidance", "positives", "risks")})
        calls = parse_calls(body, r["company"]) or [dict(target_status="none", call_type="", rating="", stance="")]
        for c in calls:
            c = dict(c)
            b = c.pop("call_broker", "")
            row = dict(common, **c)
            if b:
                row.update(broker=b, broker_key=broker_key(b))
            if row["target_status"] in ("ok", "range") and not row.get("currency"):
                if str(isin).startswith("IN"):
                    row.update(currency="INR", currency_note="assumed INR")
                else:
                    row.update(target_status="unclear", target_price=None, target_high=None)
            rows.append(row)
    rest = ch[~ch.doc_hash.isin(carded)].sort_values(["doc_hash", "seq"])
    for dh, g in rest.groupby("doc_hash", sort=False):     # documents with no company section
        r = g.iloc[0]
        ids = [i for i in r.doc_isins.split("|") if i]
        isin = ids[0] if len(ids) == 1 else ""
        b = base(r)
        b["doc_summary"] = b["doc_summary"] or _body(r.page_content)[:1200]
        rows.append(dict(b, company=mt.cos.label.get(isin, ""), isin=isin, symbol=mt.symbol.get(isin, ""),
                         matched=bool(isin), target_status="none"))
    df = pd.DataFrame(rows).reindex(columns=COLS)
    for c in COLS:
        if c not in ("target_price", "target_high", "matched", "research_n"):
            df[c] = df[c].fillna("").astype(str)
    df["target_price"] = pd.to_numeric(df["target_price"])
    df["target_high"] = pd.to_numeric(df["target_high"])
    dup = ["doc_hash", "isin", "company", "broker", "rating", "target_raw", "call_type"]
    return df.drop_duplicates(dup).sort_values(["date", "research_n"], ascending=False).reset_index(drop=True)


def load_and_build(use_drive: bool = True) -> pd.DataFrame:
    ch = pd.read_parquet(CHUNKS)
    ri = pd.read_parquet(LEDGER / "research_index.parquet", columns=["doc_hash", "processed_at"])
    processed = dict(zip(ri.doc_hash.astype(str), ri.processed_at.astype(str)))
    paths = {}
    db = LEDGER / "pdf_text_index.sqlite"
    if db.exists():
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=30)
        paths = {s: p for s, p in con.execute("SELECT sha256, path FROM docs") if s}
        con.close()
    return build(ch, load_universe(use_drive), processed, paths)


def is_stale() -> bool:
    return CHUNKS.exists() and (not OUT.exists() or OUT.stat().st_mtime < CHUNKS.stat().st_mtime)


CHECKS = RAG / "research_checks.parquet"      # written by verify_research.py
CHECK_WORDS = {"confirmed": "checked", "likely": "checked", "corrected": "corrected", "added": "added from the PDF",
               "two values": "PDF prints two values", "unsure": "not proven", "doubtful": "not proven", "no text": "PDF has no text", "not a target": "saved number was the price, not a target"}


def check_key(r) -> str:
    """Identity of a table row in research_checks.parquet."""
    return "|".join([r.doc_hash, r.isin or str(r.company).lower(), r.broker_key, str(r.target_raw)])


def _call_type(quote: str) -> str:
    return "technical" if re.search(r"(?i)stop ?-?loss|\bSL\b|support|technical", str(quote)) else "fundamental"


def with_checks(df: pd.DataFrame, checks: pd.DataFrame | None = None) -> pd.DataFrame:
    """The table with verify_research.py's results laid over it, for reading only: the stored table never
    changes, the summary's own number stays in `target_saved`, and `check_note` says page and quote."""
    df = df.copy()
    df["target_saved"], df["check"], df["check_note"] = df.target_price, "not checked yet", ""
    if checks is None:
        checks = pd.read_parquet(CHECKS) if CHECKS.exists() else None
    if checks is None or checks.empty or df.empty:
        return df
    c = checks.drop_duplicates("key", keep="last").set_index("key")
    keys = pd.Series([check_key(r) for r in df.itertuples()], index=df.index)
    hit = keys.isin(c.index)
    df.loc[hit, "check"] = keys[hit].map(c.status).map(CHECK_WORDS).fillna("not proven")
    for i, k in keys[hit].items():
        x = c.loc[k]
        if x.status in ("corrected", "two values", "unsure", "doubtful", "not a target"):
            df.at[i, "check_note"] = f"{x.reason}" + (f" (page {int(x.page)}: \u201c{str(x.quote)[:160]}\u201d)" if x.quote and x.status in ("corrected", "two values") else "")
        if x.status == "not a target":
            df.at[i, "target_price"], df.at[i, "target_high"], df.at[i, "target_status"], df.at[i, "upside"] = float("nan"), float("nan"), "none", ""
        if x.status != "corrected":
            continue
        if pd.notna(x.new_target):
            df.at[i, "target_price"], df.at[i, "target_high"], df.at[i, "target_status"] = float(x.new_target), float("nan"), "ok"
            df.at[i, "upside"] = ""                            # it was worked out from the old number
            if x.currency:
                df.at[i, "currency"] = x.currency
            if not df.at[i, "call_type"]:
                df.at[i, "call_type"] = _call_type(x.quote)
            if pd.isna(df.at[i, "target_saved"]):
                df.at[i, "check"] = CHECK_WORDS["added"]
        if x.new_company:
            df.at[i, "company"], df.at[i, "isin"], df.at[i, "symbol"] = x.new_company, x.new_isin or "", ""
    add = checks[(checks.status == "added") & checks.doc_hash.isin(df.doc_hash)]
    if len(add):
        base = df.drop_duplicates("doc_hash").set_index("doc_hash", drop=False)
        rows = []
        for x in add.itertuples():
            r = base.loc[x.doc_hash].to_dict()
            for col in ("thesis", "financials", "guidance", "positives", "risks", "upside", "symbol", "stance", "target_raw"):
                if col in r:
                    r[col] = ""
            r.update(stance=stance_of(x.rating or ""), call_type=_call_type(x.quote), company=x.company, isin=x.isin or "", matched=bool(x.isin), rating=x.rating or "", target_price=float(x.new_target),
                     target_high=float("nan"), target_saved=float("nan"), target_status="ok", currency=x.currency or "INR", check=CHECK_WORDS["added"],
                     check_note=f"the summary missed it (page {int(x.page)}: \u201c{str(x.quote)[:160]}\u201d)")
            rows.append(r)
        df = pd.concat([df, pd.DataFrame(rows)[df.columns]], ignore_index=True)
    sym = df[df.symbol != ""].drop_duplicates("isin").set_index("isin").symbol
    blank = (df.symbol == "") & (df["isin"] != "")
    df.loc[blank, "symbol"] = df.loc[blank, "isin"].map(sym).fillna("")
    return df


def excel_bytes(df: pd.DataFrame) -> bytes:
    """The table as Excel: filters on, header frozen, long text shortened."""
    d = df.drop(columns=["doc_hash", "doc_summary", "broker_key"], errors="ignore").copy()
    for c in d.select_dtypes("object"):
        d[c] = d[c].astype(str).str.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", regex=True).str.slice(0, 700)
        # broker text starting with = + - @ must stay text, never become a formula
        d[c] = d[c].where(~d[c].str.match(r"[=+\-@]"), "'" + d[c])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        d.to_excel(w, index=False, sheet_name="research")
        ws = w.sheets["research"]
        ws.freeze_panes, ws.auto_filter.ref = "F2", ws.dimensions
        wide = {"company": 32, "broker": 26, "thesis": 60, "financials": 50, "guidance": 60, "positives": 60,
                "risks": 60, "file_name": 40, "pdf_path": 40}
        for i, c in enumerate(d.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = wide.get(c, 13)
    return buf.getvalue()


def save(df: pd.DataFrame, excel: bool = True) -> None:
    tmp = OUT.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, OUT)
    if excel:
        try:
            OUT_XLSX.write_bytes(excel_bytes(with_checks(df)))
        except PermissionError:
            print(f"  {OUT_XLSX.name} is open in Excel — the parquet was updated, the Excel copy was not")


def report(df: pd.DataFrame) -> None:
    print(f"rows {len(df):,} · documents {df.doc_hash.nunique():,} · matched companies "
          f"{df[df['isin'] != '']['isin'].nunique():,} · rows matched {df.matched.mean():.0%}")
    print(f"target_status {df.target_status.value_counts().to_dict()}")
    t = df[df.target_status.isin(["ok", "range"])]
    print(f"targets {len(t):,} on {t[t['isin'] != '']['isin'].nunique():,} matched companies · currency "
          f"{t.currency.value_counts().head(6).to_dict()} · assumed INR {(t.currency_note != '').sum()}")
    print(f"stance {df[df.stance != ''].stance.value_counts().to_dict()} · with PDF path {(df.pdf_path != '').mean():.0%}")


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Table of what every research document says, per company.")
    ap.add_argument("--dry-run", action="store_true", help="counts and samples; writes nothing")
    ap.add_argument("--no-drive", action="store_true", help="use the cached company list")
    a = ap.parse_args()
    if not CHUNKS.exists():
        print(f"{CHUNKS} not found — run: python scripts/research_rag.py build")
        return 1
    t0 = time.time()
    df = load_and_build(use_drive=not (a.no_drive or a.dry_run))
    report(df)
    if a.dry_run:
        show = ["date", "broker", "company", "rating", "target_price", "currency", "upside", "target_raw"]
        print(df[df.target_status == "ok"].sample(12, random_state=5)[show].to_string(max_colwidth=30))
        print("\nunclear examples:")
        print(df[df.target_status == "unclear"].target_raw.value_counts().head(15).to_string())
        print("dry run: nothing written")
    else:
        save(df)
        print(f"wrote {OUT} and {OUT_XLSX.name}")
    print(f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
