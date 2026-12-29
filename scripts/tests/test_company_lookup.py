"""Company lookup of the deep dive (also used by the document fetch and the app's queue
button). 29 Dec 2026: "VANS" is a BSE symbol, the lookup never read BSE symbols, and it built
Evans Electric because "Evans" contains "vans". Offline: no Drive, no network, no Gemini.

Run:  python scripts/tests/test_company_lookup.py
"""
import sys
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backfill_company_docs as B  # noqa: E402
import company_deep_report as C  # noqa: E402

UNI = pd.DataFrame([
    ("INE06TD01010", "Evans Electric Ltd", None, 542668.0, "EVANS"),
    ("INE2SO401011", "Vans Electroengineerings Ltd", None, 544971.0, "VANS"),
    ("INE467B01029", "Tata Consultancy Services Limited", "TCS", 532540.0, "TCS"),
    ("INE155A01022", "Tata Motors Limited", "TATAMOTORS", 500570.0, "TATAMOTORS"),
    ("INE083A01026", "Morepen Laboratories Limited", "MOREPENLAB", 500288.0, "MOREPENLAB"),
    ("INE0DXR01010", "Focus Business Solution Ltd", None, 543312.0, "FOCUS"),
    ("INE593W01028", "Focus Lighting and Fixtures Limited", "FOCUS", None, None),
], columns=["isin", "name", "nse_symbol", "bse_code", "bse_symbol"])


def isin(t, uni=UNI, **k):
    return C.resolve_isin(t, uni, **k)[0]


def stops(t):
    try:
        C.resolve_isin(t, UNI)
    except C.AmbiguousCompany as e:
        return str(e)
    raise AssertionError(f"'{t}' was accepted")


def test_bse_symbol_finds_the_right_company():
    assert isin("VANS") == isin("vans") == "INE2SO401011"
    assert isin("EVANS") == "INE06TD01010"


def test_exact_ids_and_names_still_work():
    for t in ("INE467B01029", "TCS", "532540", "Tata Consultancy Services Limited",
              "tata consultancy services", "Tata Consultancy Services Ltd"):
        assert isin(t) == "INE467B01029", t


def test_nse_symbol_wins_over_another_companys_bse_symbol():
    assert isin("FOCUS") == "INE593W01028"


def test_part_of_a_name_only_when_one_company_fits():
    assert isin("morepen") == "INE083A01026"
    msg = stops("Tata")
    assert "INE467B01029" in msg and "INE155A01022" in msg


def test_middle_of_a_word_is_never_accepted():
    assert "Evans Electric" in stops("ans elec")
    assert "Morepen" in stops("orepen")


def test_unknown_still_returns_the_token():
    assert C.resolve_isin("ZZZZ", UNI) == ("ZZZZ", "ZZZZ", "ZZZZ", None)


def test_list_without_bse_symbols_still_works():      # the app reads the NSE-only list
    u = UNI.drop(columns=["bse_symbol", "bse_code"]).rename(columns={"nse_symbol": "symbol"})
    assert isin("TCS", u) == "INE467B01029"


def test_a_person_is_asked():
    with mock.patch("builtins.input", return_value="2"), mock.patch("builtins.print"):
        assert isin("Tata", interactive=True) == "INE155A01022"


def test_queue_drain_treats_it_as_unresolved():
    assert issubclass(C.AmbiguousCompany, C.UnresolvedToken)


def test_document_fetch_stops_instead_of_fetching_another_company():
    with mock.patch.object(C, "drive_service"), mock.patch.object(C, "_read_csv", return_value=UNI), \
         mock.patch.dict("os.environ", {"GDRIVE_FOLDER_ID": "x"}):
        try:
            B.resolve_company("Tata", "", "", None, None)
        except SystemExit as e:
            assert "Could not resolve" in str(e)
        else:
            raise AssertionError("went on")


def _main(names):
    built = []

    def one(*a, **k):
        C.resolve_isin(a[7], UNI)
        built.append(a[7])
        return {"isin": "x"}
    with mock.patch.object(sys, "argv", ["x", "--names", names]), \
         mock.patch.object(C, "process_one", one), mock.patch.object(C, "drive_service"), \
         mock.patch.object(C, "_load_universe", return_value=UNI), \
         mock.patch.object(C, "_read_parquet", return_value=pd.DataFrame()), \
         mock.patch.object(C, "update_index"), mock.patch.object(C, "_record_usage"), \
         mock.patch.object(C, "load_keys_multi", return_value=["fake-key"]), \
         mock.patch.object(C, "BucketPool"), \
         mock.patch.dict("os.environ", {"GDRIVE_FOLDER_ID": "x"}):
        try:
            C.main()
            return built, 0
        except SystemExit as e:
            return built, e.code


def test_run_is_red_only_when_no_company_was_identified():
    assert _main("Tata") == ([], 1)
    assert _main("TCS,Tata") == (["TCS"], 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
