"""python scripts/tests/test_stock_flags.py  (no network, no Drive)"""
import os, sys
from datetime import date
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stock_flags as F

n = bad = 0
def check(what, ok):
    global n, bad
    n += 1; bad += not ok
    print("ok  " if ok else "FAIL", what)

b = F.parse_bands(b'Symbol,Series,Security Name,Band,Remarks\nA,BE,A LTD,5,"-"\nA,EQ,A LTD,20,"-"\nB,EQ,"B, LTD",No Band,"-"\nG,GB,GOLD,20,-\nC,ST,C LTD,2,"GSM STAGE - II"\n').set_index("symbol")
check("ordinary series wins, bonds dropped", b.at["A", "band"] == "20" and "G" not in b.index)
check("no band kept as none, comma in a name is safe", b.at["B", "band"] == "none" and b.at["C", "band"] == "2")
c = F.parse_changes(b"Sr. No,Symbol,Series,Security Name,From,To\n1,A,EQ,A LTD,20,10\n2,Z,GB,Z,5,2\n", "2026-12-29")
check("circuit change read", c.values.tolist() == [["2026-12-29", "A", "band", "20", "10"]])
check("old header with a dot", len(F.parse_changes(b"Sr. No.,Symbol,Series,Security Name,From,To\n1,A,EQ,A,10,5\n", "x")) == 1)
g = F.parse_category(b"10,DEC,2026,3\n20,A,BE,IN1,3,\n20,A,EQ,IN1,1,0.01\n20,X,N1,IN9,1,\n")
p = F.by_symbol({"band": b.reset_index(), "mtf": g.assign(mtf_asof="2026-12-01")})
check("MTF uses the series traded today", p["mtf"].set_index("symbol")["mtf"].to_dict() == {"A": True})
p = F.by_symbol({"band": b.reset_index().replace({"EQ": "BE"}), "mtf": g.assign(mtf_asof="2026-12-01")})
check("same stock in trade-to-trade = no MTF", p["mtf"].set_index("symbol")["mtf"].to_dict() == {"A": False})
head = "ScripCode,Symbol,Series," + ",".join(F.REG_COLS)
w = F.parse_watch((head + "\n1,A,EQ,100,4,100,100,100\n2,B,EQ,0,100,1,2,0\n").encode()).set_index("symbol")
check("100 = not on the list, 0 = stage 0", pd.isna(w.at["A", "gsm"]) and w.at["A", "asm_lt"] == 4 and w.at["B", "gsm"] == 0)
try: F.parse_watch(b"ScripCode,Symbol,Series,GSM\n1,A,EQ,100\n"); check("changed columns stop the source", False)
except ValueError: check("changed columns stop the source", True)

def row(**k):
    r = dict(symbol="A", acqName="Mr. X", acqMode="Market Purchase", tdpTransactionType="Buy", personCategory="Promoters",
             secType="Equity", secAcq="1000", secVal="100000", acqfromDt="01-Dec-2026", acqtoDt="01-Dec-2026",
             befAcqSharesNo="0", afterAcqSharesNo="1000", broadcast_ist="2026-12-02 10:00"); r.update(k); return r
T = date(2026, 12, 28)
t = lambda *r: F.promoter_trades(pd.DataFrame([row(**x) for x in r]), T)
check("same trade filed three times counts once", len(t({}, {"broadcast_ist": "2026-12-02 11:00"}, {"acqName": "MR X", "broadcast_ist": "2026-12-03"})) == 1)
check("corrected date counts once", len(t({}, {"acqtoDt": "02-Dec-2026"})) == 1)
check("two real trades stay two", len(t({}, {"befAcqSharesNo": "1000", "afterAcqSharesNo": "2000", "acqfromDt": "03-Dec-2026", "acqtoDt": "03-Dec-2026"})) == 2)
check("same-day second lot with other quantity stays", len(t({}, {"secAcq": "500", "afterAcqSharesNo": "1500", "befAcqSharesNo": "1000"})) == 2)
check("gift, pledge, employee, bond and old rows left out", len(t({"acqMode": "Gift"}, {"acqMode": "Pledge Creation"}, {"personCategory": "Employee"},
      {"secType": "Debentures"}, {"broadcast_ist": "2025-12-01"})) == 0)
check("block deal follows its side", t({"acqMode": "Block Deal", "tdpTransactionType": "Sell"})["side"].tolist() == ["sell"])
x = t({}, {"secVal": "1", "secAcq": "2000", "acqName": "Y"}, {"secVal": "100000000", "acqName": "Z"}, {"symbol": "Q", "secVal": "0"})
chk = F.suspicious(x, pd.Series({"A": 100.0}))
s = F.settle_values(x, chk, lambda d: pd.Series({"A": 100.0}))
v = s.set_index(["symbol", "qty", "value"])["basis"].to_dict()
check("good value kept as filed", v.get(("A", 1000, 100000.0)) == "filed")
check("Rs 1 becomes quantity x close", v.get(("A", 2000, 200000.0)) == "quantity x close")
check("Rs 1 lakh a unit is not a share", "left out: not shares" in v.values())
check("no price anywhere = left out", v.get(("Q", 1000, 0.0)) == "left out: no usable value")
r2, dn = F.recall(x, s)
check("checked trades are remembered with their value", bool(dn.all()) and sorted(r2["value"]) == sorted(s["value"]))
r3, dn = F.recall(x, s.iloc[1:])
check("a new trade is still checked", int((~dn).sum()) == 1)
C100 = pd.Series({"A": 100.0, "Q": 100.0})
tot = F.promoter_totals(s, {"A": 10.0}, C100).set_index("symbol")
check("total and % of mcap", abs(tot.at["A", "prom_buy_cr"] - 0.03) < 1e-9 and abs(tot.at["A", "prom_net_pct"] - 0.3) < 1e-9 and "Q" not in tot.index)

fell = F.promoter_totals(s, {"A": 1.0}, pd.Series({"A": 10.0})).set_index("symbol")
check("a later price fall does not change the %", abs(fell.at["A", "prom_net_pct"] - 0.3) < 1e-9)
sp = t({"befAcqSharesNo": "9000", "afterAcqSharesNo": "10000", "befAcqSharesPer": "4.5", "afterAcqSharesPer": "5"}).assign(basis="filed")
check("1:5 split since the trade is allowed for", abs(F.pct_of_company(sp, {"A": 2.0}, pd.Series({"A": 20.0})).iloc[0] - 0.5) < 1e-9)
old = F.build({"band": b.reset_index().assign(band_asof="2026-12-24"), "mtf": pd.DataFrame({"symbol": ["A"], "mtf": [True], "mtf_asof": ["2026-11-01"]})}, pd.DataFrame())
new = F.build({"mtf": pd.DataFrame({"symbol": ["A"], "mtf": [False], "mtf_asof": ["2026-12-01"]})}, old)
check("failed source keeps old value and old date", new.set_index("symbol").at["A", "band"] == "20" and new.set_index("symbol").at["A", "band_asof"] == "2026-12-24")
z = F.table_changes(old, new, "2026-12-28")
check("MTF loss is logged once", z[["symbol", "what", "old", "new"]].values.tolist() == [["A", "mtf", "True", "False"]])
check("same list again logs nothing", len(F.table_changes(new, new, "x")) == 0)
fl = F.Flags(new, pd.DataFrame([["2026-12-29", "A", "band", "5", "20"]], columns=["date", "symbol", "what", "old", "new"]), T)
h = fl.card("a")
check("card shows circuit with the coming change", "Circuit 20% (was 5%, from 29 Dec)" in h and "MTF no" in h)
nan = float("nan")
q = F.line({"symbol": "R", "series": "EQ", "band": "none", "band_asof": "2026-12-28", "mtf": True, "mtf_asof": "2026-12-01", "prom_asof": "2026-12-25",
            "prom_buy_cr": nan, "prom_sell_cr": nan, "prom_buys": nan, "prom_sells": nan, "prom_net_pct": nan, "asm_lt": pd.NA, "gsm": pd.NA, "watch_asof": "2026-12-28"})
check("stock without promoter trades still gets its line", "No fixed circuit" in q and "MTF yes" in q and "no market trades filed" in q and "No watch list" in q)
check("missing data says not known, not no", "MTF: not known" in fl.card("B") and "Promoters 1y: not known" in fl.card("B"))
check("unknown stock and missing table give nothing", fl.card("NOPE") == "" and F.Flags().card("A") == "")
print(f"{n - bad}/{n} ok"); sys.exit(bool(bad))
