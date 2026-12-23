r"""
test_ipo_capture.py — offline checks for IPO labelling, new-listing dates and the IPO page.

Plain python, no pytest (repo convention). Synthetic data only: no Drive, no network.

  1. NSE public-issue list: Equity / EQ / BE / SME count, debt and trusts don't, an
     undated issue doesn't, an unknown type is reported
  2. an ipo label survives an empty NSE list; migration proof still beats it; a name
     that was never proven stays unclassified
  3. a security already in listing_dates keeps its row when the watch reports it; a new
     one is added; a recycled ticker (new ISIN) replaces the old company
  4. IPO page: a stock with no features row gets turnover and returns from its own
     prices, is kept when too new for any return, and ranks last; the floor still applies

Run:
    python scripts/tests/test_ipo_capture.py
Exit code = number of failures.
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("GDRIVE_FOLDER_ID", "ROOT")

import build_gallery as BG          # noqa: E402
import build_listing_dates as LD    # noqa: E402
import compute_features as CF       # noqa: E402

FAILS = []


def chk(label, got, want):
    ok = got == want
    print(f"  [{'ok' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILS.append(f"{label}: got {got!r}, want {want!r}")


# 1. NSE's list
def iss(sym, typ, listed="18-DEC-2026"):
    return {"symbol": sym, "securityType": typ, "listingDate": listed}


got, unknown = LD._parse_nse_issues([
    iss("main", "Equity"), iss("OLD", "EQ"), iss("OLDBE", "BE"), iss("SM", "SME"),
    iss("BOND", "DEBT"), iss("TRUST", "InvIT"), iss("RT", "REIT"),
    iss("OPEN", "Equity", "-"), iss("ODD", "Equity2")])
chk("equity types accepted, upper-cased", set(got), {"MAIN", "OLD", "OLDBE", "SM"})
chk("unknown type reported", unknown, {"Equity2": 1})
chk("a failed read parses to nothing", LD._parse_nse_issues({"error": 1}), ({}, {}))


# 2. labels
def row(sym, typ=None, ev=None):
    return {"symbol": sym, "isin": f"IN{sym}", "name": sym, "listing_date": "2026-12-01",
            "listing_type": typ, "type_evidence": ev}


rows = pd.DataFrame([row("WAS", "ipo", "NSE list"), row("MOVED", "ipo", "x"),
                     row("NEVER", "unclassified", "y"), row("BLANK"), row("NEW")])
bars = {"MOVED": date(2025, 1, 1), "WAS": date(2026, 12, 1)}
r0 = LD._classify_rows(rows, bars, set(), set(), {}, nse_ipo={}).set_index("symbol")
chk("empty list keeps a proven ipo", r0.loc["WAS", "listing_type"], "ipo")
chk("...and its evidence", r0.loc["WAS", "type_evidence"], "NSE list")
chk("migration proof beats an old ipo label", r0.loc["MOVED", "listing_type"], "migration")
chk("never proven stays unclassified", list(r0.loc[["NEVER", "BLANK", "NEW"], "listing_type"]),
    ["unclassified"] * 3)
r1 = LD._classify_rows(rows, bars, set(), set(), {}, nse_ipo={"NEW": "1-DEC-2026"})
chk("NSE list proves a new one", r1.set_index("symbol").loc["NEW", "listing_type"], "ipo")


# 3. the watch never re-dates a known security
def ent(isin, sym, d):
    return {**{c: None for c in LD.COLS}, "isin": isin, "symbol": sym, "listing_date": d}


t = pd.DataFrame([ent("INA", "AAA", date(2026, 9, 1)), ent("INOLD", "TICK", date(2001, 1, 1)),
                  ent("INU", "UND", None), ent(None, "NOISIN", date(2020, 1, 1))])
add = pd.DataFrame([ent("INA", "AAA", date(2026, 12, 23)), ent("INB", "BBB", date(2026, 12, 23)),
                    ent("INNEW", "TICK", date(2026, 12, 23)), ent("INU", "UND", date(2026, 12, 23))])
m, n = LD._merge_new_listings(t, add)
m = m.set_index("symbol")
chk("only the unknown ones added", n, 2)
chk("known date kept", m.loc["AAA", "listing_date"], date(2026, 9, 1))
chk("undated known row not given the detection day", m.loc["UND", "listing_date"], None)
chk("new one added", m.loc["BBB", "isin"], "INB")
chk("recycled ticker replaced", m.loc["TICK", "isin"], "INNEW")
chk("nothing to add = same table", LD._merge_new_listings(t, add[:1])[1], 0)

# 4. the page
chk("return look-backs = Phase 1's",
    BG._IPO_RET_BARS, {k: CF.RETURN_LOOKBACKS[k] for k in BG._RANK_RETURNS})


def px(n, price=100.0, vol=1_000_000, step=1.0):
    return pd.DataFrame({"date": pd.bdate_range("2026-09-01", periods=n),
                         "close": [price + step * i for i in range(n)], "volume": [vol] * n})


st = BG._own_price_stats(px(40).sample(frac=1, random_state=1))
chk("40 bars: 1m only", [k for k in st if k != "_turn"], ["return_1m_pct"])
chk("1m return", round(st["return_1m_pct"], 6), round((139 / 118 - 1) * 100, 6))
chk("turnover = 30-day average", round(st["_turn"], 6),
    round(sum(100 + i for i in range(10, 40)) / 30 * 1e6 / 1e7, 6))
chk("no prices = nothing", BG._own_price_stats(pd.DataFrame()), {})

TODAY = pd.Timestamp.today().normalize()
names = ["OLDIPO", "MID", "BABY", "THIN", "NOFILE"]
listing = pd.DataFrame({"symbol": names + ["BANK"], "listing_date": [TODAY] * 6,
                        "listing_type": ["ipo"] * 5 + ["unclassified"]})
features = pd.DataFrame({"symbol": ["OLDIPO"], "avg_turnover_30d_cr": [5.0],
                         "return_1m_pct": [4.0], "return_3m_pct": [9.0],
                         "return_6m_pct": [float("nan")], "return_12m_pct": [float("nan")]})
prices = {"MID": px(40), "BABY": px(3), "THIN": px(40, vol=10)}
asked = []
BG._folder = lambda d, p: p
BG._read_csv = lambda d, f, n: pd.DataFrame({"symbol": ["X"], "listing_date": [""]})
BG._read_parquet = lambda d, f, n: listing if n == "listing_dates.parquet" else features
BG._load_signals = lambda d: pd.DataFrame()


def bulk(d, f, syms, **k):
    asked.extend(syms)
    return {s: prices.get(s, pd.DataFrame()) for s in syms}


BG._bulk_parquet = bulk
page = BG._select_ipos(None, Namespace(ipo_days=548, turnover=1.0, no_cache=True), {})
chk("only names without a features row are read", sorted(asked),
    ["BABY", "MID", "NOFILE", "THIN"])
chk("new listings on the page, 3-day-old last; thin and price-less out",
    list(page["symbol"]), ["MID", "OLDIPO", "BABY"])
chk("features row untouched", float(page.set_index("symbol").loc["OLDIPO", "return_1m_pct"]), 4.0)

print(f"\n{len(FAILS)} failure(s)")
for f in FAILS:
    print("  " + f)
sys.exit(len(FAILS))
