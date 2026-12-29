"""A newly listed company has quarters but no full year of accounts. The story's valuation
section took the last full year without checking there was one, so the whole report crashed
with "list index out of range" (13 Nov 2026). Offline: no Drive, no network.

Run:  python scripts/tests/test_story_newly_listed.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import narrative_dynamics as ND  # noqa: E402


class FakePack:
    symbol, isin, name = "NEWCO", "INE000000000", "Newco Ltd"

    def __init__(self):
        self.gaps, self.facts, self.tables = [], [], []

    def gap(self, section, why):
        self.gaps.append((section, why))

    def add(self, fid, *a, **k):
        self.facts.append(fid)

    def table(self, tid, *a, **k):
        self.tables.append({"id": tid})


class FakeStore:
    def parquet(self, *a):
        return pd.DataFrame()


def _statements(rows):
    return pd.DataFrame([{"symbol": "NEWCO", "statement": s, "line_item": li, "period": p,
                          "value": v, "fetched_at": "2026-11-10"} for s, li, p, v in rows])


ONE_QUARTER = [("quarterly_pl", "Sales", "Sep 2026", 230.45),
               ("quarterly_pl", "Operating Profit", "Sep 2026", 72.32),
               ("quarterly_pl", "Net Profit", "Sep 2026", 53.07),
               ("quarterly_pl", "EPS in Rs", "Sep 2026", 66.34)]


def test_quarter_only_company_gets_a_gap_not_a_crash():
    pack = FakePack()
    assert ND.sec34_valuation_lenses(pack, FakeStore(), _statements(ONE_QUARTER), 900.0) == {}
    assert pack.gaps == [(ND.SEC_LENS,
                          "valuation lenses need at least one full year of accounts")]
    assert not pack.facts and not pack.tables


def test_company_with_a_full_year_still_gets_todays_multiple():
    rows = ONE_QUARTER + [("annual_pl", "Sales", "Mar 2026", 600.0),
                          ("annual_pl", "Operating Profit", "Mar 2026", 150.0),
                          ("annual_pl", "Net Profit", "Mar 2026", 90.0),
                          ("annual_pl", "EPS in Rs", "Mar 2026", 9.0)]
    pack = FakePack()
    out = ND.sec34_valuation_lenses(pack, FakeStore(), _statements(rows), 900.0)
    assert round(out["pe"]["now"], 2) == 10.0
    assert "val.pe_today" in pack.facts and not pack.gaps


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
