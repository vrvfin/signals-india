"""Offline tests for the checking agent: nothing is changed without proof about the right company."""
import json, sys, types
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import verify_research as V

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
V._GROUP = {"bharat", "tata", "hdfc", "bajaj"}
FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    FAILS += not ok
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))


pad = " filler words here" * 40
P = {1: "Valuation Company Rating CMP TP Bharat Electronics Buy 385 490 27 Bharat Heavy Electricals Hold 260 285 10" + pad,
     2: "KMB Buy 502 550 SRF Buy 2,775 3,330 rating and target price" + pad,
     3: "Voltas CMP Rs 1,310. We value Voltas with a target price of Rs 1,240." + pad}
F = lambda c, s, t, p=P: V.free_check(c, s, t, {k: V.nums(x) for k, x in p.items()}, False)
check("free check: target printed in a sentence", F("Voltas Limited", "VOLTAS", 1240)[0] == "confirmed", F("Voltas Limited", "VOLTAS", 1240))
check("free check: the current price is not a target", F("Voltas Limited", "VOLTAS", 1310)[0] != "confirmed", F("Voltas Limited", "VOLTAS", 1310))
check("free check: company not in the PDF", F("Infosys Limited", "INFY", 1500)[0] == "doubtful")
check("free check: a percentage is not a target", V._num_rx(27).search("up 27% today") is None)
rx = V._name_rx("Bharat Heavy Electricals Limited", "BHEL")
check("table row proves itself, right company only", V.table_target(rx, P) == (285.0, 1), V.table_target(rx, P))
S = V.same_company
for a, b, sym, want in [("Bharat Electronics", "Bharat Heavy Electricals Limited", "BHEL", False), ("KMB", "Kotak Mahindra Bank Limited", "KOTAKBANK", True),
                        ("Tata Power", "Tata Motors Limited", "TMPV", False), ("HDFCB", "HDFC Bank Limited", "HDFCBANK", True),
                        ("Bajaj Finance", "Bajaj Finserv Limited", "BAJAJFINSV", False), ("SBI", "SBI Cards and Payment Services Limited", "SBICARD", False)]:
    check(f"{a} is{'' if want else ' not'} {b}", S(a, b, "", sym) == want)

item = lambda c, sym, old: dict(key=c, doc_hash="x", file_name="f.pdf", company=c, isin="", broker="B", old_target=old, currency="INR",
                                rating="", reason="r", page=0, quote="", _symbol=sym, new_target=None, new_company="", new_isin="")
bhel, kmb, volt = item("Bharat Heavy Electricals Limited", "BHEL", None), item("Kotak Mahindra Bank Limited", "KOTAKBANK", 550.0), item("Voltas Limited", "VOLTAS", 1310.0)
A = lambda who, t, q, p: dict(printed_as=who, target=t, quote=q, page=p)
check("proof: another company's row is refused", "different company" in V.prove(A("Bharat Electronics", 490, "Bharat Electronics Buy 385 490", 1), P, bhel))
check("proof: a number from the next row is refused", V.prove(A("KMB", 3330, "KMB Buy 502 550 SRF Buy 2,775 3,330", 2), P, kmb) != "")
check("proof: right row accepted", V.prove(A("KMB", 550, "KMB Buy 502 550", 2), P, kmb) == "", V.prove(A("KMB", 550, "KMB Buy 502 550", 2), P, kmb))
check("proof: an invented quote is refused", "not on page" in V.prove(A("KMB", 600, "KMB Buy 502 600", 2), P, kmb))
check("proof: quote without the number is refused", V.prove(A("KMB", 700, "KMB Buy 502 550", 2), P, kmb) != "")


class Fake:
    """A model that gives the prepared replies in order."""
    def __init__(self, *r): self.r, self.n = list(r), 0
    def ask(self, prompt):
        self.n += 1
        return (self.r.pop(0) if self.r else "{}"), "fake"
    def embed(self, *a): raise RuntimeError("offline")


ans = lambda **k: json.dumps(dict(action="answer", items=[dict(dict(item=1, verdict="corrected"), **k)]))
P4 = dict(P); P4[4] = "Older table with target KMB Buy 503 486 (3)" + pad
r = V.run_agent([kmb], [], P4, Fake(ans(printed_as="KMB", target=486, quote="KMB Buy 503 486 (3)", page=4)))[0][0]
check("two printed targets: flagged, the saved one is kept", r["status"] == "two values", r)
r = V.run_agent([volt], [], P, Fake('{"action":"search","query":"target"}', ans(printed_as="Voltas", target=1240, quote="Voltas CMP Rs 1,310. We value Voltas with a target price of Rs 1,240", page=3)))[0][0]
check("the saved number was the current price: corrected", r["status"] == "corrected" and r["new_target"] == 1240, r)
PX = {**P, 1: P[1].replace("Hold 260 285 10", "is not rated")}      # no self-proving row for this company
f = Fake(*[ans(printed_as="Bharat Electronics", target=490, quote="Bharat Electronics Buy 385 490", page=1)] * 9)
r = V.run_agent([bhel], [], PX, f)[0][0]
check("unproven answers end as unsure, within the step limit", r["status"] == "unsure" and r["new_target"] is None and f.n == V.MAX_STEPS, (r, f.n))
r = V.run_agent([bhel], [], PX, Fake("not json", "still not"))[0][0]
check("nonsense from the model ends as unsure", r["status"] == "unsure")

# ---- found on real documents, 24 Dec 2026
P5 = {1: "Company Rating CMP TP Mcap Indian Oil HOLD 139 148 20,478 Oil and Natural Gas Corporation REDUCE 265 240 34,829" + pad,
      2: "Bharti Airtel results 14 May 2026 CMP: INR1,789 Buy Conference call" + pad,
      3: "Mahindra & Mahindra Financial Services 386 BUY 435 target price table" + pad,
      4: "Mazagaon Dock Shipyard CMP (Rs) 2,684 Mkt Cap (Rsbn) 1,083 Target Price (Rs) 2,770" + pad,
      5: "Mazagaon Dock: We initiate with NEUTRAL and TP of Rs 2,700 per share" + pad}
ongc = item("Oil & Natural Gas Corporation Limited", "ONGC", 240.0)
ROW = "Oil and Natural Gas Corporation REDUCE 265 240 34,829"
check("ONGC: the price beside the target cannot replace it", "current price" in V.prove(A("Oil and Natural Gas Corporation", 265, ROW, 1), P5, ongc), V.prove(A("Oil and Natural Gas Corporation", 265, ROW, 1), P5, ongc))
check("ONGC: the target itself is accepted", V.prove(A("Oil and Natural Gas Corporation", 240, ROW, 1), P5, ongc) == "", V.prove(A("Oil and Natural Gas Corporation", 240, ROW, 1), P5, ongc))
check("Airtel: a number labelled CMP is known to be the price", F("Bharti Airtel Limited", "BHARTIARTL", 1789, P5)[1] == V.IS_PRICE, F("Bharti Airtel Limited", "BHARTIARTL", 1789, P5))
air = dict(item("Bharti Airtel Limited", "BHARTIARTL", 1789.0), reason=V.IS_PRICE)
r = V.run_agent([air], [], P5, Fake('{"action":"answer","items":[{"item":1,"verdict":"unsure"}]}'))[0][0]
check("Airtel: saved price is marked not a target", r["status"] == "not a target" and r["new_target"] is None, r)
check("Mahindra & Mahindra Financial is found with its '&'", F("Mahindra & Mahindra Financial Services Limited", "M&MFIN", 435, P5)[0] in ("likely", "confirmed"), F("Mahindra & Mahindra Financial Services Limited", "M&MFIN", 435, P5))
maz = item("Mazagaon Dock Shipyard", "MAZDOCK", None)
r = V.run_agent([maz], [], P5, Fake(ans(printed_as="Mazagaon Dock", target=2700, quote="We initiate with NEUTRAL and TP of Rs 2,700 per share", page=5)))[0][0]
check("Mazagon: a PDF that contradicts itself fills nothing in silently", r["status"] == "two values" and "2770" in r["reason"], r)


P6 = {1: "Kaynes Technology India results " + pad * 3 + " CMP: INR4,178 Buy", 2: "Exide Industries cover" + pad,
      3: pad * 3 + "We maintain our Buy rating for EXID, with a target price of Rs 521 (26x)"}
check("Kaynes: price label far from the name on its page", F("Kaynes Technology India Limited", "KAYNES", 4178, P6)[1] == V.IS_PRICE, F("Kaynes Technology India Limited", "KAYNES", 4178, P6))
check("Exide: a short name counts as the company", F("Exide Industries Limited", "EXIDEIND", 521, P6)[0] == "likely", F("Exide Industries Limited", "EXIDEIND", 521, P6))


kec = dict(item("KEC International Limited", "KEC", None), isin="INE389H01022", reason="no target saved, but the PDF seems to print 581")
P7 = {1: "Valuation target KEC International Buy 515 581 13" + pad}
r = V.run_agent([kec], [], P7, Fake(ans(verdict="correct", printed_as="KEC International", target=None, quote="KEC International Buy 515", page=1),
                                   ans(printed_as="KEC International", target=581, quote="KEC International Buy 515 581 13", page=1)))[0][0]
check("KEC: 'no target' is not believed when the rules found one", r["status"] == "corrected" and r["new_target"] == 581, r)


r = V.run_agent([kec], [], P7, Fake(*['{"action":"answer","items":[{"item":1,"verdict":"unsure"}]}'] * 7))[0][0]
check("KEC: a row that proves itself is used when the agent is unsure", r["new_target"] == 581 and "581" in r["quote"], r)
P8 = {1: "Valuation target KEC International Limited 12 Finolex Buy 515 581 13" + pad}
r = V.run_agent([kec], [], P8, Fake(*['{"action":"answer","items":[{"item":1,"verdict":"unsure"}]}'] * 7))[0][0]
check("another company's self-proving row is not used", r["status"] == "unsure", r)


hd = pd.DataFrame([dict(company=n, isin=i, symbol="", broker_key="b", broker="B", target_raw="", target_status="none", target_price=float("nan"), rating="", currency="INR", doc_hash="h", file_name="f")
                   for n, i in (("Building Materials Coverage Companies", ""), ("Apollo Pipes Limited", "INE126J01016"))])
check("a sector heading is not checked as a company", [r["company"] for r in V.check_doc(hd, P)] == ["Apollo Pipes Limited"])


P9 = {1: "Our price target. Other Companies Mentioned in This Report Indian Hotels Co Ltd (IH IN: INR901.00, BUY) Leela" + pad,
      2: "Banking coverage - rating and target price Company Rating TP (Rs) ICICIBC BUY 1,800 SBIN BUY 1,200 KMB BUY 550" + pad,
      3: "Companies CMP TP Rating Bikaji Foods 493 565 BUY Dodla Dairy 961 1,175 BUY" + pad, 4: "Stovefraft - Maintain Accumulate; TP: Rs 914" + pad}
no = lambda c, y: item(c, y, None)
check("Indian Hotels: the price in 'other companies mentioned' is refused", "share price" in V.prove(A("Indian Hotels Co Ltd", 901, "Indian Hotels Co Ltd (IH IN: INR901.00, BUY)", 1), P9, no("The Indian Hotels Company Limited", "INDHOTEL")),
      V.prove(A("Indian Hotels Co Ltd", 901, "Indian Hotels Co Ltd (IH IN: INR901.00, BUY)", 1), P9, no("The Indian Hotels Company Limited", "INDHOTEL")))
check("rating + target row accepted from its headings", V.prove(A("KMB", 550, "KMB BUY 550", 2), P9, no("Kotak Mahindra Bank Limited", "KOTAKBANK")) == "", V.prove(A("KMB", 550, "KMB BUY 550", 2), P9, no("Kotak Mahindra Bank Limited", "KOTAKBANK")))
check("price + target + rating row accepted", V.prove(A("Dodla Dairy", 1175, "Dodla Dairy 961 1,175 BUY", 3), P9, no("Dodla Dairy Limited", "DODLA")) == "", V.prove(A("Dodla Dairy", 1175, "Dodla Dairy 961 1,175 BUY", 3), P9, no("Dodla Dairy Limited", "DODLA")))
check("its price is refused", V.prove(A("Dodla Dairy", 961, "Dodla Dairy 961 1,175 BUY", 3), P9, no("Dodla Dairy Limited", "DODLA")) != "")
r = V.run_agent([item("Stovekraft", "", 914.0)], [], P9, Fake(ans(printed_as="Stovefraft", target=914, quote="Stovefraft - Maintain Accumulate; TP: Rs 914", page=4, wrong_company=True)))[0][0]
check("a misprinted name never replaces the saved one", r["status"] == "confirmed" and r["new_company"] == "", r)


P10 = {1: "Valuation target Kotak Mahindra Bank Buy 422 453 7 IGL Hold 146 165 13" + pad}
check("Kotak Mahindra Life does not get the bank's target", V.own_row(dict(item("Kotak Mahindra Life", "", None)), P10) is None and
      V.own_row(dict(item("Kotak Mahindra Life Insurance Limited", "", None), isin="X"), P10) is None)
check("a heading that lists companies gets no target", V.own_row(item("City Gas Distribution (IGL, MGL, GUJGA)", "", None), P10) is None)
check("the bank itself does", V.own_row(dict(item("Kotak Mahindra Bank Limited", "KOTAKBANK", None), isin="X"), P10)[0] == 453)


P11 = {1: "Technical calls Reco CMP Target Support MARKSANS BUY 333 575 (314-299) TP CMP" + pad,
       2: "target price CMP TP Canara HSBC Life Insurance Buy 152 200 31 Star Health Buy 500 600 20" + pad,
       3: "Valuation Guide CMP TP EMS Avalon Technologies Hold 1,631 1,213 (26) Kaynes Buy 100 120 20" + pad,
       4: "Valuation: We value India CV business at 11x EV/EBITDA and Iveco at 4x EV-EBIT, implying SOTP-based TP of INR402." + pad}
li = lambda c, y, old=None: dict(item(c, y, old), isin="X")
pr = lambda who, t, q, pg, it: V.prove(A(who, t, q, pg), P11, it)
check("Marksans: the saved target is not swapped for the price", pr("MARKSANS", 333, "MARKSANS BUY 333 575", 1, li("Marksans Pharma Limited", "MARKSANS", 575.0)) != "")
check("LIC: a row cut in the middle of a name is refused", pr("Life Insurance", 200, "Life Insurance Buy 152 200 31", 2, li("Life Insurance Corporation Of India", "LICI")) != "")
check("EMS: a sector heading is not the company", pr("EMS", 1213, "EMS Avalon Technologies Hold 1,631 1,213 (26)", 3, li("EMS Limited", "EMSLIMITED")) != "")
check("Iveco: a part of the business does not get the parent's target", pr("Iveco", 402, "Iveco at 4x EV-EBIT, implying SOTP-based TP of INR402", 4, item("IVECO", "", None)) != "")
check("the right companies still get theirs", pr("Canara HSBC Life Insurance", 200, "Canara HSBC Life Insurance Buy 152 200 31", 2, li("Canara HSBC Life Insurance Company Limited", "CANHLIFE")) == ""
      and pr("Avalon Technologies", 1213, "Avalon Technologies Hold 1,631 1,213 (26)", 3, li("Avalon Technologies Limited", "AVALON")) == "")


uni = pd.DataFrame([dict(isin=i, name=n, nse_symbol=y, bse_symbol="", bse_code="") for i, n, y in (
    ("INE692A01016", "Union Bank of India", "UNIONBANK"), ("INE491A01021", "City Union Bank Limited", "CUB"), ("INE238A01034", "Axis Bank Limited", "AXISBANK"))])
MT = V.T.Matcher(uni)
P12 = {1: "Valuation Guide Reco CMP TP Return Private Banks Axis Bank Buy 1,285 1,535 19 City Union Bank Buy 249 305 23 Union Bank of India Buy 161 215 34" + pad,
       2: "Valuation Guide Reco CMP TP Return City Union Bank Buy 249 305 23" + pad}
ub, cub, ax = (dict(item(n, y, None), isin=i) for i, n, y in uni[["isin", "name", "nse_symbol"]].itertuples(index=False))
bank = lambda who, t, q, pg, it: V.prove(A(who, t, q, pg), P12, it, MT)
check("Union Bank: City Union Bank's row is refused", "City Union Bank" in bank("Union Bank", 305, "Union Bank Buy 249 305 23", 2, ub), bank("Union Bank", 305, "Union Bank Buy 249 305 23", 2, ub))
check("Union Bank: its own row further down is the one used", (V.own_row(ub, P12, MT) or [0])[0] == 215, V.own_row(ub, P12, MT))
check("Union Bank: no row of its own, no target", V.own_row(ub, {2: P12[2]}, MT) is None, V.own_row(ub, {2: P12[2]}, MT))
check("City Union Bank and Axis (under a heading) still get theirs", bank("City Union Bank", 305, "City Union Bank Buy 249 305 23", 2, cub) == "" and V.own_row(cub, P12, MT)[0] == 305
      and bank("Axis Bank", 1535, "Axis Bank Buy 1,285 1,535 19", 1, ax) == "" and V.own_row(ax, P12, MT)[0] == 1535)


class Slow(V.Gemini):
    def __init__(self): self._pause = 0.0
    def _embed(self, *a): V.time.sleep(5)


V.EMBED_S, t0, n = 0.1, V.time.monotonic(), 0
s = Slow()
for _ in range(4):
    try: s.embed(["x"], "q")
    except (TimeoutError, V.VectorsPaused): n += 1
check("a silent embedding service cannot freeze the run", n == 4 and s._pause > t0 + 60 and V.time.monotonic() - t0 < 2)

# ---- the overlay the desk reads
T = V.T
base = dict(date="2026-05-14", broker="B", broker_key="b", symbol="", matched=True, rating="Buy", stance="Positive", call_type="fundamental", target_high=float("nan"),
            currency="INR", target_status="ok", upside="10%", thesis="t", financials="", guidance="", positives="", risks="", doc_hash="h", file_name="f", isin="")
df = pd.DataFrame([dict(base, company="Airtel", target_price=1789.0, target_raw="1789"), dict(base, company="Kotak", target_price=550.0, target_raw="550"),
                   dict(base, company="Voltas", target_price=1310.0, target_raw="1310"), dict(base, company="New", target_price=5.0, target_raw="5")])
k = [T.check_key(r) for r in df.itertuples()]
ck = pd.DataFrame([dict(key=k[0], status="not a target"), dict(key=k[1], status="two values", new_target=486.0, quote="q", page=9), dict(key=k[2], status="corrected", new_target=1240.0, quote="q", page=3),
                   dict(key="z", status="added", new_target=77.0, company="Extra", quote="TP Rs 77", page=2, rating="Buy")]).assign(doc_hash="h").reindex(columns=V.COLS)
ck = ck.astype(object).where(ck.notna(), ""); ck["new_target"] = pd.to_numeric(ck.new_target, errors="coerce")
before = df.copy(deep=True)
w = T.with_checks(df, ck).set_index("company")
check("overlay: price removed, saved number kept beside it", pd.isna(w.target_price["Airtel"]) and w.target_saved["Airtel"] == 1789 and w.target_status["Airtel"] == "none")
check("overlay: two printed values keep the saved one", w.target_price["Kotak"] == 550 and "two values" in w.check["Kotak"])
check("overlay: correction shown, old upside dropped", w.target_price["Voltas"] == 1240 and w.target_saved["Voltas"] == 1310 and w.upside["Voltas"] == "")
check("overlay: missed target gets its own row", w.target_price["Extra"] == 77 and w.check["Extra"] == "added from the PDF" and w.thesis["Extra"] == "")
check("overlay: unchecked rows say so; the stored table is untouched", w.check["New"] == "not checked yet" and df.equals(before))
print(f"\n{FAILS} failure(s)")
sys.exit(FAILS)
