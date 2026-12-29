"""python scripts/tests/test_stock_details.py  (no network, no Drive)"""
import os, sys
from datetime import date
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stock_details as D

n = bad = 0
def check(what, ok):
    global n, bad
    n += 1; bad += not ok
    print("ok  " if ok else "FAIL", what)

T = date(2026, 12, 29)
check("quarters count up and years roll", D.qkey("Q1 FY27") - D.qkey("Q4 FY26") == 1 and D.qkey("Q2 FY2027") == D.qkey("Q2 FY27") and D.qkey("FY27") == D.qkey("Q4 FY27") and D.qkey("x") == 0)
check("December 2026 is Q3 FY27, March is Q4", D.qnow(T) == D.qkey("Q3 FY27") and D.qnow(date(2027, 3, 1)) == D.qkey("Q4 FY27"))
check("blank words are blank", all(D.txt(v) == "" for v in (None, "NA", "None", float("nan"), "DATA_MISSING", " ")))
check("long text is cut at a word", D.txt("one two three", 9) == "one two…")
check("bad numbers are blank", D.num("x") is None and D.num(float("nan")) is None and D.num("3") == 3)

base = {"company_classification": pd.DataFrame([dict(isin="I1", symbol="AAA", subsector="Pumps", industry="Machines", sector="Capital Goods", peers="BBB,CCC"),
                                                dict(isin="I2", symbol="BBB", subsector="", industry="", sector="", peers="")]),
        "company_facts": pd.DataFrame([dict(isin="I1", symbol="AAA", pe=20, pb=2), dict(isin="I2", symbol="BBB", pe=15.4, pb=None)]),
        "summary": pd.DataFrame([dict(symbol="AAA", pe=99, roce_pct=18, fetched_at="2026-11-18T01:00")])}
def html(sym="AAA", **t):
    d = D.build({**{k: pd.DataFrame() for k in D.SOURCES}, **base, **{k: pd.DataFrame(v) for k, v in t.items()}}, T).set_index("symbol")
    return d["html"].get(sym, "")
h = html()
check("peers with their P/E", "BBB (P/E 15), CCC" in h)
check("missing sections are named", "Not available: Yearly numbers, credit rating" in h)
check("ratio date shown", "Ratios read 18 Nov 2026" in h and "P/E <b>20.0</b>" in h)
h = html(valuation=[dict(isin="I1", symbol="AAA", pe_pctile_segment=14.0, pe_pctile_own3y=None, mcap_segment="Midcap")])
check("cheapness is turned into 'higher than'", "higher than 86% of midcap companies" in h)
fin = [dict(isin="I1", symbol="AAA", period_type="annual", line_item=k, period=p, value=v) for p, m in (("Mar 2025", 1), ("Mar 2026", 2)) for k, v in (("Sales", 100 * m), ("Net Profit", 10 * m), ("EPS", m), ("Borrowings", 5), ("Net Worth", 50))]
fin += [dict(isin="I1", symbol="AAA", period_type="annual", line_item=k, period="Sep 2026", value=v) for k, v in (("Borrowings", 30), ("Net Worth", 60))]
fin += [dict(isin="I1", symbol="AAA", period_type="quarterly", line_item="Sales", period="Mar 2026", value=7777)]
h = html(financials_3stmt=fin)
x = html(financials_3stmt=fin, valuation=[dict(isin="I1", symbol="AAA", pe_pctile_segment=14.0, pe_pctile_own3y=60, mcap_segment="Midcap")])
check("debt to equity and the P/E comparison show together", "Debt to equity" in x and "86% of midcap companies and higher than 40% of its own" in x)
check("years in order, quarters and half years kept out", h.index("Mar 2025") < h.index("Mar 2026") and "7,777" not in h and "<th>Sep 2026" not in h)
check("debt to equity uses the newest balance sheet", "Debt to equity (Sep 2026) <b>0.50</b>" in h)
R = dict(isin="I1", symbol="AAA", agency="ICRA", outlook="Stable", rating_action="", rated_amount_cr="1")
h = html(ratings=[{**R, "rating": "B", "rating_date": "2026-10-24", "processed_at": "2026-10-24T01:00"}, {**R, "rating": "A-", "rating_date": "2025-12-12", "processed_at": "2026-10-24T01:00"}])
check("a dated rating beats an undated one", "ICRA: <b>A-</b>, stable outlook (12 Dec 2025)" in h and "<b>B</b>" not in h)
h = html(ratings=[{**R, "rating": "B", "rating_date": "2026-10-24", "processed_at": "2026-10-24T01:00"}])
check("an undated rating says so", "no date given, read 24 Oct 2026" in h)
G = dict(isin="I1", symbol="AAA", metric="margin", guided_text="LVL: 15% (EBITDA margin)", guided_value=15, guided_unit="%", guid_quarter="Q1 FY27", actual_to_date=12, actual_source="financials_3stmt:OPM %", periods_elapsed=1, periods_total=4, status="BEHIND")
gx = lambda **k: html(guidance_progress=[{**G, **k}])
check("like for like guidance is shown", "guided 15% (EBITDA margin) (Q1 FY27); so far <b>12%</b> after 1 of 4 quarters, behind" in gx())
check("gross margin, old guidance, stand-in actuals and no data are left out", not any("so far <b>" in gx(**k) for k in (dict(guided_text="55% gross"), dict(guid_quarter="Q1 FY24"), dict(metric="capex"), dict(actual_source="x (PROXY)"), dict(status="NO_DATA"), dict(metric="order_book"), dict(metric="revenue", guided_unit="INR_cr", guided_text="USD 100 mn"))))
h = html(ar_red_flags=[dict(isin="I1", symbol="AAA", fy_year=f, severity=v, evidence=e) for f, v, e in (("FY26", "high", "new <b>one"), ("FY17", "high", "ancient"), ("FY26", "low", "small"))])
check("only recent, high red flags; text is made safe", "new &lt;b&gt;one" in h and "ancient" not in h and "small" not in h)
K = lambda e: html(gf4_quality_flags=[dict(isin="I1", symbol="AAA", quarter="Q2 FY27", flag_type="Promotional Commentary", evidence=e)])
check("a call flag whose note says none was seen is dropped", "promotional" in K("Big claims") and "promotional" not in K("None observed; careful") and "promotional" in K("No numbers given"))
h = html(announcement_ledger=[dict(isin="I1", symbol="AAA NAME", ann_date=d, summary=s, materiality=m, event_type=t, order_value_cr=250, order_currency="INR") for d, s, m, t in (("2026-12-01", "Wins an order", "med", "order_win"), ("2025-01-01", "Too old", "high", "mna"), ("2026-11-01", "Notice of a board meeting", "med", "results"))])
check("news: by ISIN, with order value, no old or meeting notices", "Rs 250 cr" in h and "Too old" not in h and "board meeting" not in h)
h = html(results_calendar=[dict(symbol="AAA", meeting_date=d) for d in ("2026-11-01", "2027-01-20", "2027-04-20")])
check("next results date only", "Next results: <b>20 Jan 2027</b>" in h and "Apr" not in h)
h = html(financials_3stmt=[dict(isin="I1", symbol="AAA", period_type="annual", line_item="Sales", period=None, value="x")])
check("odd rows never lose the company", "Pumps" in h)
t = D.build({**{k: pd.DataFrame() for k in D.SOURCES}, **base}, T)
c = D.Details(t).card("aaa")
check("card is folded and dated", c.startswith('<details class="ad"><summary>') and "put together 29 Dec 2026" in c)
def boom(_): raise OSError("x")
check("no table, unknown stock or failed read = nothing added", D.Details().card("AAA") == "" == D.Details(t).card("ZZZ") == D.Details.from_reader(boom).card("AAA"))
print(f"{n - bad}/{n} ok"); sys.exit(bool(bad))
