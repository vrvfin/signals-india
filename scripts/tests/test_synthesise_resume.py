"""Offline tests: the daily company-notes loop survives failures and continues where it stopped."""
import datetime as dt, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import synthesise_company_docs as S
from gemini_pool import AllBucketsExhausted

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    FAILS += not ok
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))


tmp = Path(tempfile.mkdtemp())
S.STATE_PATH = tmp / "state.json"
D = lambda d, h=20: dt.datetime(2026, 12, d, h)
S.STATE_PATH.write_text(json.dumps({"covered_until": D(21).isoformat()}))
docs = {"A": D(22, 9), "B": D(22, 10), "C": D(22, 11), "E": D(22, 12)}
since_fn = lambda t: sorted(i for i, at in docs.items() if at > t)
calls = []


def synth(bad=None, quota=None):
    def f(isin, since):
        calls.append((isin, since))
        if isin == quota:
            raise AllBucketsExhausted("none")
        if isin == bad:
            raise RuntimeError("Drive 403")
        p = tmp / f"{isin}.md"
        p.write_text("x")
        return p
    return f


made, left = S.run_all_new(since_fn, synth(bad="B", quota="E"), now=D(22))
check("one failed company does not stop the others", [c[0] for c in calls] == ["A", "B", "C", "E"], calls)
check("no quota: stops cleanly and counts what is left", len(made) == 2 and left == 2, (made, left))
check("covered_until does not move while work is left", S.load_state()["covered_until"] == D(21).isoformat())
calls.clear(); docs["A"] = D(23, 9)                         # A gets a newer document
made, left = S.run_all_new(since_fn, synth(), now=D(23))
check("next run does only the rest, plus a company with a newer document", [c[0] for c in calls] == ["A", "B", "E"], calls)
check("the finished company reads only its newer documents", dict(calls)["A"] == D(22) and dict(calls)["B"] == D(21), calls)
check("all done: the window moves on and progress is cleared",
      left == 0 and S.load_state()["covered_until"] == D(23).isoformat() and "done" not in S.load_state())
before = S.STATE_PATH.read_text(); calls.clear(); docs["A"] = D(24, 9)
S.run_all_new(since_fn, synth(), now=D(24), dry_run=True)
check("a dry run changes nothing", not calls and S.STATE_PATH.read_text() == before)
S.STATE_PATH.write_text("{broken")
check("a damaged state file is survived", S.run_all_new(since_fn, synth(), now=D(24))[1] == 0)


class Busy(Exception):
    class resp: status = 403


S.RATE_WAIT_S = 0; n = [0]


def flaky():
    n[0] += 1
    if n[0] < 3:
        raise Busy("Quota exceeded for quota metric 'Total Query Cost' and limit 'Units per minute per user'")
    return "ok"


check("Drive's per-minute limit is waited out", S._drive_retry(flaky) == "ok" and n[0] == 3)
n[0] = 0


def denied():
    n[0] += 1
    raise Busy("insufficient permissions")


try:
    S._drive_retry(denied); ok = False
except Busy:
    ok = n[0] == 1
check("a real 'no permission' 403 is not retried", ok, n)
print(f"\n{FAILS} failure(s)")
sys.exit(FAILS)
