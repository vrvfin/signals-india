"""price_targets.py: reading, mapping and measuring broker targets. No Drive, no network.
Run: python scripts/tests/test_price_targets.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import price_targets as PT  # noqa: E402


class approx(float):
    def __eq__(self, o):
        return abs(float(self) - o) < 1e-6


def each(cases):
    """Run the test once per case."""
    def deco(fn):
        def run():
            for c in cases:
                try:
                    fn(*(c if isinstance(c, tuple) else (c,)))
                except AssertionError as e:
                    raise AssertionError(f"case {c!r}") from e
        run.__name__ = fn.__name__
        return run
    return deco

UNI = pd.DataFrame([
    ("INE094A01015", "Hindustan Petroleum Corporation Limited", "HINDPETRO", ""),
    ("INE0V6F01027", "Hyundai Motor India Limited", "HYUNDAI", ""),
    ("INE081A01020", "Tata Steel Limited", "TATASTEEL", ""),
    ("INE155A01022", "Tata Motors Limited", "TMPV", ""),
    ("INE089A01031", "Dr. Reddy's Laboratories Limited", "DRREDDY", ""),
    ("INE111A01011", "Acme Resources Limited", "ACME", ""),
    ("INE622W01025", "Acme Solar Holdings Limited", "ACMESOLAR", ""),
    ("INE467B01029", "Tata Consultancy Services Limited", "TCS", ""),
], columns=["isin", "name", "nse_symbol", "bse_symbol"])
MAP = PT.Mapper(UNI, pd.DataFrame({"alias": ["HPCL", "Jio Platforms"], "isin": ["INE094A01015", "-"]}))


@each([
    ("INR 1,185", 1185, 1185), ("₹1381.21", 1381.21, 1381.21), ("1407 INR", 1407, 1407),
    ("INR580", 580, 580), ("₹1,440-1,476", 1440, 1476), ("₹1,975 - ₹1,980", 1975, 1980),
    ("Rs 325 / 350", 325, 350), ("INR530 (down from INR615)", 530, 530),
    ("Rs417 from Rs480", 417, 417), ("Raised from Rs 900 to Rs 1,000", 1000, 1000),
    ("Rs 460 (FY30E)", 460, 460), ("Rs 9,395 (Mar'27 SOTP)", 9395, 9395),
    ("Base: Rs 584 <br> Bull: Rs 632", 584, 584), ("Bull: Rs 632 / Base: Rs 584", 584, 584),
    ("Rs 1,078 (12M)", 1078, 1078), ("`760", 760, 760),
])
def test_parse_target(cell, lo, hi):
    assert PT.parse_target(cell) == (lo, hi, "")


@each(["NA", "", "$67", "₩730,000", "TWD 720", "Over ₹29,250 crore market cap",
                                  "Implied M.Cap ₹7,085 cr", "29,000 (Nifty 50)", "Upgraded by 10%",
                                  "Rs 50 - 53 (Price Band)"])
def test_not_a_target(cell):
    assert PT.parse_target(cell)[0] is None


@each([
    ("+31%", 31, None), ("~28.6%", 28.6, None), ("(64.2%)", -64.2, None), ("−32%", -32, None),
    ("~21% downside", -21, None), ("+2.9% (vs CMP INR 170)", 2.9, 170), ("28% Upside", 28, None),
    (">50% discount to peers", None, None), ("NA", None, None)])
def test_parse_upside(cell, up, cmp_):
    assert PT.parse_upside(cell) == (up, cmp_)


@each([
    ("HPCL (HPCL IN)", "INE094A01015"), ("HYUNDAI MOTOR (005380 KS)", ""), ("ABB (ABBN.S)", ""),
    ("Hyundai Motor India (HYUNDAI IN)", "INE0V6F01027"), ("Tata Steel (TATA IN)", "INE081A01020"),
    ("DR. REDDY'S LABORATORIES LTD. (DRREDDY)", "INE089A01031"), ("Jio Platforms (JPL IN)", ""),
    ("Tata", ""), ("ACME Solar (ACME IN)", "INE622W01025"), ("Infosys (TCS)", ""), ("Tata Consultancy (TCS IN)", "INE467B01029"),
    ("1. Tata Motors Ltd", "INE155A01022")])
def test_mapping(raw, isin):
    assert MAP.resolve(raw)[0] == isin


def test_broker_names():
    assert {PT.broker_name(s) for s in ("Motilal Oswal", "Motilal Oswal Financial Services Ltd.",
                                        "MOFSL")} == {"Motilal Oswal"}
    assert PT.broker_name("NA", "Jefferies_TCS.pdf") == "Jefferies"
    assert PT.broker_name("NA", "x.pdf") == "Broker not named"


MD = """--- Tata Steel (TATA IN) ---
**Analyst View**
| Target Price | Rating | Upside/Downside | Key Thesis |
|---|---|---|---|
| INR 120 | BUY | +20% | x |

--- Some Unlisted Co (NA) ---
| Target Price | Rating | Upside/Downside | Key Thesis |
|---|---|---|---|
| INR 50 | BUY | NA | x |
--- Tata Motors ---
| Target Price | Rating | Upside/Downside | Key Thesis |
|---|---|---|---|
| NA | NA | NA | NA |
"""


def _index(n, date, md=MD, src="Jefferies"):
    return dict(research_n=n, doc_date=date, processed_at="2026-12-20T20:00", doc_type="x", source=src,
                file_name="a.pdf", companies="[]", summary_md=md)


def test_extract_collapse():
    idx = pd.DataFrame([_index(1, "2026-12-01"), _index(2, "2026-12-10"),
                        _index(3, "2026-12-12", MD.replace("INR 120", "INR 130")), _index(4, "NA")])
    raw, n, un = PT.extract(idx, MAP)
    assert n["mapped"] == 4 and sum(un.values()) == 4
    df = PT.collapse(raw)
    assert list(df["target"]) == [120, 130, 120]
    assert (df.iloc[0]["date_given"], df.iloc[0]["last_repeated"], df.iloc[0]["n_notes"]) == \
        ("2026-12-01", "2026-12-10", 2)
    assert df.iloc[2]["date_given"] == "2026-12-20" and df.iloc[2]["date_is_approx"]


def _px(closes, start="2026-12-01"):
    d = pd.date_range(start, periods=len(closes), freq="D")
    return PT.price_frame(pd.DataFrame({"date": d, "high": [c + 1 for c in closes],
                                        "low": [c - 1 for c in closes], "close": closes}))


def _row(**k):
    return {**dict(target=120.0, rating="BUY", date_given="2026-12-01", upside_stated=20.0, cmp_stated=None,
                   price_captured=None), **k}


def test_evaluate():
    r = PT.evaluate(_row(), _px([100, 105, 110]))
    assert r["status"] == "moving towards" and r["achieved_pct"] == approx(50)
    assert r["togo_pct"] == approx(100 * (120 / 110 - 1))
    assert PT.evaluate(_row(), _px([100, 95]))["achieved_pct"] == approx(-25)
    r = PT.evaluate(_row(), _px([100, 119, 110]))           # the high touched 120
    assert (r["status"], r["hit_date"]) == ("hit", "2026-12-02")
    assert PT.evaluate(_row(), _px([121]))["status"] != "hit"   # the day itself never counts


def test_sell_target():
    s = _row(target=80.0, rating="SELL", upside_stated=-20.0)
    assert PT.evaluate(s, _px([100, 90]))["achieved_pct"] == approx(50)
    assert PT.evaluate(s, _px([100, 81]))["status"] == "hit"
    assert PT.evaluate(s, _px([100, 110]))["status"] == "moved away"


def test_at_target():
    assert PT.evaluate(_row(target=101.0, upside_stated=1.0), _px([100, 90]))["status"] == "at target when given"
    assert PT.evaluate(_row(target=95.0, upside_stated=-5.0), _px([100, 90]))["status"] == "at target when given"


def test_split_and_check():
    r = PT.evaluate(_row(target=600.0), _px([100, 110]))    # note's price 500, ours 100: 1:5
    assert r["split_factor"] == 5 and r["target_adj"] == 120 and r["achieved_pct"] == approx(50)
    assert PT.evaluate(_row(target=840.0), _px([100, 110]))["status"] == "to check"     # 7x: no such split
    r = PT.evaluate(_row(target=600.0, upside_stated=None), _px([100, 110]))
    assert r["status"] == "to check"
    # no upside stated, but the price first read for that day was 500: history was restated
    r = PT.evaluate(_row(target=600.0, upside_stated=None, price_captured=500.0), _px([100, 110]))
    assert r["split_factor"] == 5 and r["price_captured"] == 500


def test_broker_table():
    md = ("--- Axis Bank Ltd. (NA) ---\n| Brokerage | CMP / Reco (₹) | Target (₹) | Potential Upside | Rating / Call Type |\n"
          "|---|---|---|---|---|\n| Nirmal Bang | 1,214.0 | 1,547.0 | 27.0% | Fundamental Diwali Pick |\n")
    r = list(PT.target_rows(md))
    assert len(r) == 1 and r[0]["cell"] == "1,547.0" and r[0]["broker"] == "Nirmal Bang"
    assert r[0]["cmp"] == "1,214.0" and r[0]["rating"].startswith("Fundamental")


def test_scenario_rows():
    md = ("--- Azad Engineering (AZAD IN) ---\n| Target Price | Rating | Upside/Downside | Key Thesis |\n|---|---|---|---|\n"
          "| **INR3,600** (Base) | BUY | +33% | x |\n| INR4,360 (Bull) | NA | +62% | x |\n| INR1,790 (Bear) | NA | -34% | x |\n")
    ix = pd.DataFrame([dict(summary_md=md, companies="[]", processed_at="2026-12-23", doc_date="2026-12-22", doc_type="x",
                            source="MOFSL", file_name="a.pdf", research_n=1)])
    uni = pd.DataFrame([dict(isin="INE02IJ01035", name="Azad Engineering Limited", nse_symbol="AZAD", bse_symbol="AZAD")])
    raw, n, _ = PT.extract(ix, PT.Mapper(uni))
    assert list(raw.target) == [3600.0] and n["left out: bull or bear case"] == 2


def test_shared_name():
    uni = pd.DataFrame([dict(isin="INE640A01023", name="SKF India Limited", nse_symbol="SKFINDIA", bse_symbol="SKFINDIA"),
                        dict(isin="INE2J8701016", name="SKF India (Industrial) Limited", nse_symbol="SKFINDUS", bse_symbol="")])
    m = PT.Mapper(uni, pd.DataFrame([dict(alias="SKF India", isin="INE640A01023", company="")]))
    for raw, want in [("SKF India (Industrial) (SKFINDUS IN)", "INE2J8701016"), ("SKF India (SKF IN)", "INE640A01023"),
                      ("SKF India (Industrial) (NA)", "INE2J8701016"), ("SKF India Ltd (SKFINDIA)", "INE640A01023")]:
        assert m.resolve(raw)[0] == want, raw


def test_split_hint():
    rows = [{**_row(target=600.0), "isin": "I", "split_factor": 5.0},
            {**_row(target=600.0, upside_stated=None), "isin": "I", "split_factor": 1.0}]
    assert PT.split_hints(rows) == {"I": (5.0, "2026-12-01")}
    r = PT.evaluate({**rows[1], "split_hint": 5.0}, _px([100, 110]))
    assert r["split_factor"] == 5 and r["status"] == "moving towards"


def test_no_price():
    assert PT.evaluate(_row(), None)["status"] == "no price"
    assert PT.evaluate(_row(date_given="2026-10-01"), _px([100]))["status"] == "no price"


def test_callout():
    base = dict.fromkeys(PT.BASE_COLS + PT.CALC_COLS)
    rows = pd.DataFrame([{**base, **_row(date_given=d), "isin": "I", "symbol": "ABC", "broker": b,
                          "target_high": 120.0, "research_n": i, "status": "", "last_repeated": ""}
                         for i, (b, d) in enumerate([("A", "2026-12-01"), ("A", "2026-12-02"),
                                                     ("B<", "2026-12-01"), ("Old", "2026-08-01")])])
    px = pd.DataFrame({"date": pd.date_range("2026-07-25", "2026-12-04"), "close": 100.0,
                       "high": 101.0, "low": 99.0})
    h = PT.callout(rows, px, today="2026-12-10")
    assert "2 brokers in 90 days" in h and "B&lt;" in h and "Old" not in h
    assert PT.callout(rows.iloc[:0]) == ""
    assert PT.Targets(rows).card("NONE") == "" and PT.Targets(None).card("ABC") == ""
    assert PT.Targets.from_drive(lambda: 1 / 0).card("ABC") == ""


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if bad else 0)
