r"""
test_ingest_part_day.py — offline checks for part-day price bars (no Drive, no network).

ingest_ohlcv.py stored whatever Yahoo served for today and never looked at a stored date
again. On 21 May and 3 Sep 2026 (runs before the close) and 21 Sep (Yahoo late at 16:00)
that left 5,471 bars with part of the day's volume and often the wrong close.

  1. last_finished_day: which session a run may store
  2. finished_versions: which stored bars are replaced, and on which price scale
  3. merge_and_upload: what reaches Drive, and what a dry run writes (nothing)
  4. main(): a run at 12:36 IST stores nothing of today, a run at 16:01 does
  5. the three real days, from the stored rows and NSE's official file

Run:
    python scripts/tests/test_ingest_part_day.py
Exit code = number of failures.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import pandas as pd                               # noqa: E402

import ingest_ohlcv as ing                        # noqa: E402
import pipeline_skip_check as skip                # noqa: E402

_FAILS: list[str] = []
OHLCV = ["open", "high", "low", "close", "volume"]


def check(label, ok, extra=""):
    ok = bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  — {extra}" if extra and not ok else ""))
    if not ok:
        _FAILS.append(label)


def bars(rows: dict) -> pd.DataFrame:
    """{'2026-09-03': (open, high, low, close, volume)} -> a price frame"""
    df = pd.DataFrame([[pd.Timestamp(d), *map(float, v)] for d, v in rows.items()],
                      columns=["date"] + OHLCV)
    return df.sort_values("date").reset_index(drop=True)


def row(df, d) -> list:
    r = df[df["date"] == pd.Timestamp(d)]
    return [round(float(r[c].iloc[0]), 4) for c in OHLCV] if len(r) else []


def days(n, start="2026-08-03", close=100.0, vol=1000.0) -> dict:
    """n quiet sessions, one price, one volume"""
    return {str(d.date()): (close, close + 1, close - 1, close, vol)
            for d in pd.bdate_range(start, periods=n)}


@contextlib.contextmanager
def patched(mod, **names):
    old = {n: getattr(mod, n) for n in names}
    for n, v in names.items():
        setattr(mod, n, v)
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(mod, n, v)


def merge(stored, fresh, dry_run=False):
    """merge_and_upload with Drive faked -> (result, the uploaded frame or None)"""
    saved = []
    with patched(ing, download_parquet=lambda drive, fid: stored.copy(),
                 upload_parquet=lambda drive, fol, name, df, eid=None: saved.append(df.copy())):
        res = ing.merge_and_upload(None, "folder", "X", fresh,
                                   {"X.parquet": "id"} if stored is not None else {}, dry_run=dry_run)
    return res, (saved[0] if saved else None)


print("1. the newest session a run may store")
utc = lambda *a: datetime(*a, tzinfo=timezone.utc)      # noqa: E731
for now, want, what in [
        (utc(2026, 5, 21, 7, 23), "2026-05-20", "21 May 12:53 IST, market open -> 20 May"),
        (utc(2026, 9, 3, 7, 7), "2026-09-02", "3 Sep 12:37 IST, market open -> 2 Sep"),
        (utc(2026, 9, 3, 10, 29), "2026-09-02", "15:59 IST -> still yesterday"),
        (utc(2026, 9, 3, 10, 30), "2026-09-03", "16:00 IST -> today"),
        (utc(2026, 9, 21, 10, 31), "2026-09-21", "21 Sep 16:01 IST -> today"),
        (utc(2026, 9, 3, 18, 20), "2026-09-03", "23:50 IST -> today"),
        (utc(2026, 9, 3, 18, 45), "2026-09-03", "00:15 IST next day -> the day that just ended")]:
    got = str(ing.last_finished_day(now).date())
    check(what, got == want, got)
check("the cutoff is the skip check's own", ing.PHASE1_SESSION_CUTOFF_IST_HOUR
      is skip.PHASE1_SESSION_CUTOFF_IST_HOUR == 16)

print("2. which stored bars are replaced")
base = days(10)
d = list(base)                                    # d[-1] newest stored, d[-6] sixth newest


def recheck(changes_fresh: dict, changes_stored: dict | None = None, scale=1.0):
    st = bars({**base, **(changes_stored or {})})
    fr = bars({**{k: (*(x * scale for x in v[:4]), v[4]) for k, v in base.items()}, **changes_fresh})
    return ing.finished_versions(st, fr)


full = (100.0, 106.0, 98.0, 105.0)
r, n = recheck({d[-1]: (*full, 1020.0)})
check("2% more volume: replaced", len(r) == 1 and row(r, d[-1]) == [*full, 1020.0], str(n))
check("1.9% more volume: kept", len(recheck({d[-1]: (*full, 1019.0)})[0]) == 0)
check("the same volume: kept", len(recheck({d[-1]: (*full, 1000.0)})[0]) == 0)
check("less volume: never replaced", len(recheck({d[-1]: (*full, 400.0)})[0]) == 0)
check("the fifth newest session: replaced", len(recheck({d[-5]: (*full, 2000.0)})[0]) == 1)
check("the sixth newest: never touched", len(recheck({d[-6]: (*full, 2000.0)})[0]) == 0)
check("a stored bar without volume: replaced once Yahoo has some",
      len(recheck({d[-1]: (*full, 50.0)}, {d[-1]: (100, 100, 100, 100, 0)})[0]) == 1)
check("no volume on either side: kept",
      len(recheck({d[-1]: (*full, 0.0)}, {d[-1]: (100, 100, 100, 100, 0)})[0]) == 0)
check("an incomplete Yahoo bar is not used",
      len(recheck({d[-1]: (float("nan"), 106.0, 98.0, 105.0, 2000.0)})[0]) == 0)
r, n = recheck({}, scale=0.99)
check("a dividend alone replaces nothing", len(r) == 0 and n == [], str(n))
r, n = recheck({d[-1]: (99.0, 104.94, 97.02, 103.95, 2000.0)}, scale=0.99)
check("after a 1% dividend the bar comes back on the stored scale, volume as it is",
      row(r, d[-1]) == [100.0, 106.0, 98.0, 105.0, 2000.0], str(row(r, d[-1])))
r, n = recheck({d[-1]: (*full, 2000.0)}, scale=0.997)
check("a gap under 0.5% counts as the same scale", row(r, d[-1])[:4] == list(full), str(row(r, d[-1])))
r, n = recheck({d[-1]: (50.0, 53.0, 49.0, 52.5, 4000.0)}, scale=0.5)
check("an unsettled 1:1 split: left, and said so", len(r) == 0 and "scales differ" in n[0], str(n))
st1, fr1 = bars({d[-1]: base[d[-1]]}), bars({d[-1]: (*full, 2000.0)})
r, n = ing.finished_versions(st1, fr1)
check("no other session to compare with: left, and said so", len(r) == 0 and "no clean" in n[0], str(n))
r, n = recheck({d[-7]: (90.0, 95.0, 89.0, 98.5, 5000.0), **{d[-k]: (*full, 2000.0) for k in range(1, 6)}},
               {d[-6]: (0.0, 0.0, 0.0, 0.0, 1000.0)})
check("an older cut-short bar is not the price reference",
      len(r) == 5 and all(row(r, d[-k])[:4] == list(full) for k in range(1, 6)), str(n))

print("3. what reaches Drive")
new = str((pd.Timestamp(d[-1]) + pd.offsets.BDay(1)).date())
stored = bars({**base, d[-1]: (100.0, 101.0, 99.5, 100.5, 600.0)})
fresh = bars({**base, d[-1]: (*full, 1500.0), new: (105.0, 107.0, 104.0, 106.0, 900.0)})
res, up = merge(stored, fresh)
check("the next run heals yesterday and adds today, in one upload",
      up is not None and row(up, d[-1]) == [*full, 1500.0] and row(up, new)[3] == 106.0
      and res["rows_added"] == 1 and res["bars_replaced"] == 1 and res["status"] == "ok", str(res))
check("every other stored bar is unchanged",
      up[up["date"] < pd.Timestamp(d[-1])].equals(stored[stored["date"] < pd.Timestamp(d[-1])]))
check("dates stay unique and in order", up["date"].is_monotonic_increasing and up["date"].is_unique)
check("columns and types stay the same", list(up.columns) == list(stored.columns)
      and list(up.dtypes) == list(stored.dtypes), str(list(up.dtypes)))
res, up = merge(stored, fresh[fresh["date"] <= pd.Timestamp(d[-1])])
check("a second run on the same day is enough (3 Sep needed one)",
      up is not None and res["rows_added"] == 0 and res["bars_replaced"] == 1 and len(up) == len(stored), str(res))
res, up = merge(stored, fresh, dry_run=True)
check("a dry run reports the same and uploads nothing",
      up is None and res["rows_added"] == 1 and res["bars_replaced"] == 1, str(res))
res, up = merge(bars(base), bars(base))
check("nothing new: no upload", up is None and res["status"] == "up_to_date", str(res))
res, up = merge(bars(base), bars({**base, new: (100.0, 101.0, 99.0, 100.0, 1100.0)}))
check("a normal day is the old result: stored bars + today",
      up.equals(pd.concat([bars(base), bars({new: (100.0, 101.0, 99.0, 100.0, 1100.0)})], ignore_index=True))
      and res["bars_replaced"] == 0 and res["recheck"] == "", str(res))
res, up = merge(None, bars(base))
check("a new stock is stored whole", up is not None and len(up) == len(base) and res["status"] == "ok", str(res))
# bonus 1:1: Yahoo halves every earlier price and doubles the volume
half = {k: (*(x / 2 for x in v[:4]), v[4] * 2) for k, v in base.items()}
ex_ok, ex_new = (50.0, 50.5, 49.5, 50.0, 2000.0), (50.0, 53.0, 49.0, 52.5, 2100.0)
res, up = merge(bars({**base, d[-2]: ex_ok, d[-1]: (50.0, 50.5, 49.5, 50.0, 700.0)}),
                bars({**half, d[-2]: ex_ok, d[-1]: ex_new, new: (52.5, 53.0, 52.0, 52.6, 1900.0)}))
check("after a split: history rescaled once, and the cut-short bar healed on the new scale",
      res["status"] == "ok_rescaled" and row(up, d[0]) == [50.0, 50.5, 49.5, 50.0, 2000.0]
      and row(up, d[-1]) == list(ex_new) and res["bars_replaced"] == 1, str(res))
# the split day itself was cut short: the split guard needs one clean bar first
later = str((pd.Timestamp(new) + pd.offsets.BDay(1)).date())
fresh = {**half, d[-1]: ex_new, new: (52.5, 53.0, 52.0, 52.6, 1900.0)}
res1, up1 = merge(bars({**base, d[-1]: (50.0, 50.5, 49.5, 50.0, 700.0)}), bars(fresh))
check("split day cut short, first run after it: left alone, today added",
      res1["bars_replaced"] == 0 and row(up1, d[-1])[4] == 700.0 and row(up1, new)[3] == 52.6, str(res1))
res2, up2 = merge(up1, bars({**fresh, later: (52.6, 54.0, 52.0, 53.0, 1800.0)}))
check("second run: history on the new scale and the split day complete",
      res2["status"] == "ok_rescaled" and row(up2, d[0]) == [50.0, 50.5, 49.5, 50.0, 2000.0]
      and row(up2, d[-1]) == list(ex_new) and row(up2, new)[3] == 52.6, str(res2) + str(row(up2, d[-1])))

print("4. a whole run")


class Clock(datetime):
    fixed = None

    @classmethod
    def now(cls, tz=None):
        return cls.fixed if tz else cls.fixed.replace(tzinfo=None)


def run(now_utc, stored: dict, yahoo: dict, *argv):
    """main() with Drive and Yahoo faked -> (uploads {symbol: frame}, the drive mock, printed text)"""
    uploads, drive, out = {}, MagicMock(), io.StringIO()
    Clock.fixed = now_utc
    master = pd.DataFrame({"symbol": sorted(yahoo), "exchange": "NSE"})
    with patched(ing, datetime=Clock, get_drive_service=lambda: drive, _thread_drive=lambda: drive,
                 get_or_create_subfolder=lambda dr, parent, name: name,
                 list_files_in_folder=lambda dr, fol: ({"master_list.csv": "m"} if fol == "universe"
                                                       else {f"{s}.parquet": s for s in stored}),
                 download_csv=lambda dr, fid: master,
                 fetch_ohlcv_batch=lambda syms, period: {s: yahoo[s].copy() for s in syms},
                 download_parquet=lambda dr, fid: stored[fid].copy(),
                 upload_parquet=lambda dr, fol, name, df, eid=None: uploads.__setitem__(name[:-8], df.copy())), \
            patched(sys, argv=["ingest_ohlcv.py", *argv]), patched(os, environ={"GDRIVE_FOLDER_ID": "root"}), \
            contextlib.redirect_stdout(out):
        ing.main()
    return uploads, drive, out.getvalue()


y = "2026-09-02"
t = "2026-09-03"
hist = days(12, start="2026-08-18")
assert list(hist)[-1] == y
part, final = (100.0, 102.0, 99.0, 101.0, 600.0), (100.0, 106.0, 99.0, 105.0, 1000.0)
yahoo_open = {"OLD": bars({**hist, t: part}), "NEWCO": bars({t: part})}
up, drive, text = run(utc(2026, 9, 3, 7, 7), {"OLD": bars(hist)}, yahoo_open)
check("12:37 IST: nothing dated today is stored, not even for a stock without a file", up == {}, str(up))
check("and the log says how many were left out", "unfinished bar was left out: 2" in text, text[-600:])
up, drive, text = run(utc(2026, 9, 3, 10, 31), {"OLD": bars(hist)}, {"OLD": bars({**hist, t: final}),
                                                                   "NEWCO": bars({t: final})})
check("16:01 IST: today is stored for both", row(up["OLD"], t) == list(final) and row(up["NEWCO"], t) == list(final))
check("and the run log goes to Drive", drive.files().create.called and "left out: 0" in text, text[-600:])
up, drive, text = run(utc(2026, 9, 3, 10, 46), {"OLD": bars({**hist, t: part})}, {"OLD": bars({**hist, t: final})})
check("16:16 IST rerun after an early run: today's bar is replaced", row(up["OLD"], t) == list(final), text[-600:])
check("and named in the log", "Part-day bars replaced: 1" in text and "OLD" in text, text[-600:])
up, drive, text = run(utc(2026, 9, 3, 10, 46), {"OLD": bars({**hist, t: part})}, {"OLD": bars({**hist, t: final})},
                      "--dry-run")
check("--dry-run: same report, no upload, no run log", up == {} and not drive.files().create.called
      and "Part-day bars replaced: 1" in text and "nothing was written" in text, text[-600:])

print("5. the three real days (stored rows of the Drive copy of 3 Nov 2026; official = NSE's file)")
REAL = {
    # stock, day: (stored day before, stored part-day bar, official bar, official next day)
    ("CENTENKA", "2026-05-21"): ({"2026-05-20": (446.2, 454.0, 436.8, 450.1, 37749)},
                                 (451.6, 468.0, 450.15, 457.2, 22282), (451.6, 540.1, 450.15, 539.65, 989143),
                                 {"2026-05-22": (565.0, 577.6, 515.0, 521.8, 842269)}),
    ("TATASTEEL", "2026-09-03"): ({"2026-09-02": (182.5, 184.06, 181.44, 183.85, 19494064)},
                                  (184.11, 187.65, 182.2, 182.27, 13457339), (184.11, 187.65, 182.0, 184.2, 21964971),
                                  {"2026-09-04": (184.2, 189.9, 182.84, 188.79, 36500951)}),
    ("KRBL", "2026-09-21"): ({"2026-09-18": (393.45, 398.0, 390.3, 392.45, 358521)},
                             (392.45, 397.25, 386.15, 392.5, 234583), (392.45, 397.25, 386.15, 393.15, 258237),
                             {"2026-09-22": (391.0, 394.95, 386.55, 389.9, 247235)}),
}
for (sym, day), (before, bad, good, after) in REAL.items():
    res, up = merge(bars({**before, day: bad}), bars({**before, day: good, **after}))
    check(f"{sym} {day}: the next run stores NSE's numbers", row(up, day) == [round(float(x), 4) for x in good]
          and res["bars_replaced"] == 1, str(res))

print()
print(f"{'ALL PASS' if not _FAILS else 'FAILURES: ' + str(len(_FAILS))}")
for f in _FAILS:
    print(f"  FAIL  {f}")
sys.exit(len(_FAILS))
