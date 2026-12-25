r"""
test_research_desk.py — offline checks for build_research_table.py and research_desk.py

Plain python, no pytest (repo convention). Made-up data in a temp folder: no Drive, no AI.

Run:
    python scripts/tests/test_research_desk.py
Exit code = number of failures.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="desk_"))
os.environ["RESEARCH_RAG_DIR"] = str(TMP)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pandas as pd  # noqa: E402
import build_research_table as T  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")          # the rupee sign on a plain Windows console
FAILS = 0


def check(name: str, ok: bool, detail="") -> None:
    global FAILS
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    FAILS += 0 if ok else 1


# ---------------------------------------------------------------- targets
for raw, price, cur, status in [
        ("Rs 6,427", 6427, "INR", "ok"), ("INR 1,460", 1460, "INR", "ok"), ("34667 INR", 34667, "INR", "ok"),
        ("EUR 59.00", 59, "EUR", "ok"), ("135", 135, "", "ok"), ("NA", None, "", "none"), ("", None, "", "none"),
        ("Not stated", None, "", "none"), ("₹1,078", 1078, "INR", "ok"), ("Rs. 1,075", 1075, "INR", "ok"),
        ("Rs.5,063", 5063, "INR", "ok"), ("INR 188/sh", 188, "INR", "ok"), ("46.0 HKD", 46, "HKD", "ok"),
        ("US$445.00", 445, "USD", "ok"), ("HK$12.5", 12.5, "HKD", "ok"),
        ("INR 19,000 (revised from INR 14,800)", 19000, "INR", "ok"), ("INR 235 (No Change)", 235, "INR", "ok"),
        ("1500-1750", 1500, "", "range"), ("Rs. 1470 / 1540", 1470, "INR", "range"),
        ("INR 11,071 (CMP)", None, "", "unclear"), ("RS5,218.6 (Price in Doc)", None, "", "unclear"),
        ("Rs 50 - 53 (Price Band)", None, "", "unclear"), ("Implied M.Cap ₹89,374 cr", None, "", "unclear"),
        ("Base: Rs 584 <br> Bull: Rs 632", None, "INR", "unclear"), ("2027E: $15,500/t", None, "", "unclear"),
        ("COMEX: $4000 / MCX: ₹138000", None, "", "unclear"), ("Fell from ₹2,327 to ₹2,209", None, "INR", "unclear")]:
    p = T.parse_target(raw)
    check(f"target {raw!r}", (p["target_price"], p["target_status"]) == (price, status)
          and (status == "unclear" or p["currency"] == cur), p)

check("range keeps the high", T.parse_target("₹525-530")["target_high"] == 530)
check("downgrade note ignored", T.stance_of("NEUTRAL (Downgrade from BUY)") == "Neutral")
check("one key per broker", T.broker_key("ICICI Securities", "source_other") == T.broker_key("ICICI Securities Limited"),
      T.broker_key("ICICI Securities Limited"))
check("different brokers stay apart", len({T.broker_key(x) for x in ("HDFC Securities", "ICICI Securities", "Axis Securities", "SBICAP Securities", "Nirmal Bang")}) == 5)
check("intake folder is not a broker", T.broker_name("research_intake") == "Source not named")
check("sell is negative", T.stance_of("SELL") == "Negative")

STD = "**Analyst View**\n| Target Price | Rating | Upside/Downside | Key Thesis |\n|---|---|---|---|\n"
c = T.parse_calls(STD + "| INR 700 | BUY | +24% | Core turning |", "X Ltd")
check("standard table", len(c) == 1 and c[0]["target_price"] == 700 and c[0]["thesis"] == "Core turning", c)
BRK = ("| Brokerage | CMP / Reco (₹) | Target (₹) | Potential Upside | Rating / Call Type |\n|---|---|---|---|---|\n"
       "| ICICI Direct | 1,850.0 | 2,210.0 | 19.0% | Buy |\n| IDBI Capital | 1,352.0 | 1,620.0 | 19.0% | Buy |")
c = T.parse_calls(BRK, "X Ltd")
check("broker table reads the target column, not the price",
      [(x["call_broker"], x["target_price"]) for x in c] == [("ICICI Direct", 2210.0), ("IDBI Capital", 1620.0)], c)
CMPT = ("| Company | CMP (Rs) | Rating | Target Price (Rs) |\n|---|---|---|---|\n"
        "| CIE Automotive | 452 | BUY | 552 |\n| Sundram Fasteners | 831 | BUY | 968 |")
c = T.parse_calls(CMPT, "Sundram Fasteners Ltd")
check("company table takes only its own row", [x["target_price"] for x in c] == [968.0], c)
check("a table without a target column gives no target",
      T.parse_calls("| Metric | Period | Value |\n|---|---|---|\n| Revenue | FY26 | 900 |", "X") == [])
check("no target and no rating gives no call", T.parse_calls(STD + "| NA | NA | NA | NA |", "X") == [])
check("stop-loss call is technical", T.parse_calls(STD + "| 100 | Buy | NA | Stop loss 90 |", "X")[0]["call_type"] == "technical")

# ---------------------------------------------------------------- build
UNI = pd.DataFrame([("INE467B01029", "Tata Consultancy Services Limited", "TCS", "532540", "TCS"),
                    ("INE0DYJ01015", "Syrma SGS Technology Limited", "SYRMA", "543573", "SYRMA"),
                    ("INE00AAA0001", "Kaynes Technology India Limited", "KAYNES", "543664", "KAYNES"),
                    ("INE00BBB0002", "Dixon Technologies (India) Limited", "DIXON", "540699", "DIXON"),
                    ("INE00CCC0003", "Quiet Company Limited", "QUIET", "500001", "QUIET")],
                   columns=["isin", "name", "nse_symbol", "bse_code", "bse_symbol"])


def chunk(n, kind, company="", isin="", body="", seq=1, date="2026-12-01", doc_isins="", dtype="single_company_note"):
    return dict(research_n=n, doc_hash=f"h{n}", source="brk", source_raw=f"Broker {n}", doc_type=dtype, doc_date=date,
                doc_ts=int(date.replace("-", "") or 0) if date else 0, file_name=f"f{n}.pdf", daily_md_ref="",
                doc_isins=doc_isins, chunk_id=f"r{n}_{kind}_{seq}_{company}", chunk_type=kind, seq=seq, company=company,
                ticker="", isin=isin, page_content=f"[research_{n:04d}]\nCompany: {company}\n\n{body}",
                sector_group="", sector="", industry="", tag_sectors="", tag_themes="", tag_macro="", tag_policies="",
                text_sha=f"s{n}{kind}{seq}{company}")


SY, KA, DX = "INE0DYJ01015", "INE00AAA0001", "INE00BBB0002"
U2 = pd.concat([UNI, pd.DataFrame([("INE1", "JSW Steel Limited", "JSWSTEEL", "", ""), ("INE2", "Jeevan Scientific Technology Ltd", "", "5", "JSTL"),
                                   ("INE3", "PTC Industries Limited", "PTCIL", "", ""), ("INE4", "PTC India Limited", "PTC", "", ""),
                                   ("INE5", "One 97 Communications Limited", "PAYTM", "", ""), ("INE6", "String Metaverse Ltd", "", "6", "META")],
                                  columns=UNI.columns)], ignore_index=True)
M = T.Matcher(U2)
for nm, stored, want in [("JSW Steel", "INE2", "INE1"), ("PTC Industries", "INE3", "INE3"), ("PTC India", "INE3", "INE4"),
                         ("Paytm", "INE5", "INE5"), ("Meta Platforms, Inc.", "INE6", ""), ("TCS", "INE467B01029", "INE467B01029")]:
    check(f"name beats a broker code: {nm}", M.best(nm, stored) == want, M.best(nm, stored))

CH = pd.DataFrame([
    chunk(1, "doc_summary", body="Syrma note", doc_isins=SY),
    chunk(1, "company_card", "Syrma SGS", SY, "**Positives**\n* Orders\n**Risks / Red Flags**\n* Memory prices\n" + STD
          + "| 1,601 | BUY | NA | Platform |", 2, doc_isins=SY),
    chunk(2, "company_card", "TCS", "", STD + "| INR 4,000 | Sell | NA | Weak |", date="2026-11-01"),
    chunk(3, "company_card", "OpenAI", "", STD + "| 900 | Buy | NA | x |", date=""),
    chunk(4, "text", body="Macro note", dtype="macro_report"),
    *[chunk(n, "text", body="It was a quiet quarter", dtype="macro_report") for n in (7, 8, 9)],
    chunk(5, "company_card", "Syrma SGS", SY, "**Positives**\n* A", 1, doc_isins=f"{SY}|{KA}|{DX}"),
    chunk(5, "company_card", "Kaynes", KA, "**Positives**\n* B", 2, doc_isins=f"{SY}|{KA}|{DX}"),
    chunk(6, "company_card", "Syrma SGS", SY, "**Positives**\n* A", 1, date="2026-10-01", doc_isins=f"{SY}|{KA}"),
    chunk(6, "company_card", "Kaynes", KA, STD + "| INR 5,000 | Hold | NA | y |", 2, date="2026-10-01", doc_isins=f"{SY}|{KA}"),
])
df = T.build(CH, UNI, {"h3": "2026-12-05T10:00:00"}, {"h1": r"D:\x\f1.pdf"})
row = lambda n: df[df.research_n == n].iloc[0]
check("bare symbol is matched", row(2)["isin"] == "INE467B01029" and row(2)["symbol"] == "TCS", row(2).to_dict())
check("bare number for an Indian company is INR, and says so",
      row(1).currency == "INR" and row(1).currency_note == "assumed INR" and row(1).target_price == 1601)
check("bare number for an unmatched company is not trusted", row(3).target_status == "unclear" and not row(3)["isin"])
check("undated document uses the date received", row(3).date == "2026-12-05" and row(3).date_basis == "date received")
check("a document with no company section still has a row", len(df[df.research_n == 4]) == 1)
check("risks and positives land in their columns", "Memory" in row(1).risks and "Orders" in row(1).positives)
check("PDF path is carried", row(1).pdf_path.endswith("f1.pdf"))
check("Excel export keeps formula-like text as text",
      len(T.excel_bytes(df.assign(thesis="=1+1"))) > 1000)

# ---------------------------------------------------------------- the desk
try:
    import research_desk as D
except ImportError:
    D = None
    print("SKIP research_desk.py not built yet")
if D:
    CL = pd.DataFrame([(SY, "SYRMA", "Syrma", "EMS Providers", "", "Electronics"), (KA, "KAYNES", "Kaynes", "EMS Providers", "", "Electronics"),
                       (DX, "DIXON", "Dixon", "Consumer EMS", "KAYNES", "Electronics"),
                       ("INE467B01029", "TCS", "TCS", "IT", "", "Software")],
                      columns=["isin", "symbol", "name", "peer_group", "peers", "industry"])
    desk = D.Desk(table=df, chunks=CH, classification=CL, universe=UNI)
    comp = desk.competitors(SY)
    got = {c["isin"]: c for c in comp}
    check("competitors: same group and shared documents are merged with reasons",
          KA in got and "group" in got[KA]["why"] and "document" in got[KA]["why"], comp)
    check("competitors: the company itself is never listed", SY not in got)
    check("competitors: unrelated company is not listed", "INE467B01029" not in got, comp)
    desk.set_peer(SY, KA, "remove"); desk.set_peer(SY, "INE467B01029", "add")
    desk2 = D.Desk(table=df, chunks=CH, classification=CL, universe=UNI)      # a restart
    ids = [c["isin"] for c in desk2.competitors(SY)]
    check("competitors: your edits survive a restart", KA not in ids and ids[0] == "INE467B01029", ids)
    desk2.set_peer(SY, KA, "clear")
    check("competitors: an edit can be undone", KA in [c["isin"] for c in desk2.competitors(SY)])
    check("a company with no research gives empty tables, not an error",
          desk.targets("INE00CCC0003").empty and desk.on_file("INE00CCC0003")["documents"] == 0)
    check("company named in a question is found", desk.companies_in("what is the target for Syrma SGS?") == [SY],
          desk.companies_in("what is the target for Syrma SGS?"))
    check("two companies in a question", set(desk.companies_in("compare SYRMA and Kaynes Technology")) == {SY, KA})
    check("ordinary words are not companies", desk.companies_in("what is the quiet outlook on margins?") == [],
          desk.companies_in("what is the quiet outlook on margins?"))
    check("short lower-case symbol is found", desk.companies_in("target for tcs") == ["INE467B01029"], desk.companies_in("target for tcs"))
    import datetime as _dt
    ago = lambda n: (_dt.date.today() - _dt.timedelta(days=n)).isoformat()
    check("only views over six months old are called old", D.old_note(ago(150)) == "" and "6 months" in D.old_note(ago(200)))
    import time as _t

    class P:                                                  # a stand-in for a Gemini pool
        def __init__(self, wait, text="", fail=False): self.a, self.n = (wait, text, fail), 0
        def call_text(self, prompt, max_output_tokens=0):
            self.n += 1; _t.sleep(self.a[0])
            if self.a[2]: raise RuntimeError("503")
            return self.a[1], "m"
    slow, quick = P(1.5, "slow"), P(0.1, "quick")
    desk._pool = [slow, quick]
    check("a slow model is overtaken by the next", desk._call("x", patience=0.3)[0] == "quick")
    one, two = P(0.1, "one"), P(0.1, "two")
    desk._pool = [one, two]
    check("a normal question costs one call", desk._call("x", patience=0.5)[0] == "one" and two.n == 0)
    desk._pool = [P(0.0, fail=True), P(0.1, "saved")]
    check("a failing model is replaced at once", desk._call("x", patience=5)[0] == "saved")
    desk._pool = [P(0.0, fail=True)]
    r = desk.ask("Syrma margins", say=lambda m: None)
    check("no model: sources are still shown", r["sources"] and "not available" in r["answer"] and "503" in r["error"], r["answer"])
    S1 = [dict(label="A · 01 Dec 2026", text="Revenue Rs 1,234 cr, margin 9.4%")]
    check("a number missing from its source is reported", D.unsupported_numbers("Revenue 1,234 cr, margin 9.9% [1]", S1) == ["9.9"],
          D.unsupported_numbers("Revenue 1,234 cr, margin 9.9% [1]", S1))
    r = desk.ask("what about QUIET guidance", dry_run=True)
    check("asking about a company with nothing on file says so", "Nothing is captured" in r["answer"], r["answer"])
    r = desk.ask("and its competitors?", history=[dict(q="Syrma?", answer="x", isins=[SY])], dry_run=True)
    check("a follow-up keeps the company", r["isins"] == [SY] and KA in r["peers"] + [KA], r["isins"])
    md = desk.summary(SY, dry_run=True)["md"]
    check("summary has every section without the model", all(f"## {n}." in md for n in range(1, 9)) and "₹1,601" in md)
    good, bad = D.check_citations("Up 5% [1]. Risk [2][9].", 3)
    check("citation to a source that does not exist is caught", good == {1, 2} and bad == {9}, (good, bad))

# --- a company page also holds whole research documents about other companies
fill = " words" * 60
page = ("# Company Page\n"
        "\n## Q1 FY26 Concall — Transcript\nold call" + fill + "\n## Q2 FY27 Concall — Transcript\nnew call" + fill +
        "\n### research_0007 · 2026-12-01 · X · daily_market_update\n--- Anant Raj ---\nTarget 999" + fill +
        "\n## Section 1) Executive Summaries\nstill the research document" + fill +
        "\n## FY20 Annual Report — Annual Report 2026\nannual" + fill)
own = D.own_documents(page)
check("company page: other companies' research is left out", "Anant Raj" not in own and "still the research" not in own, own[:80])
check("company page: own filings kept, newest first", 0 <= own.find("new call") < own.find("old call") < own.find("annual"))
check("annual report year comes from its title", D._doc_age("Annual Report", "## FY20 Annual Report — Annual Report 2026") == (2026, 0))
check("empty company page", D.own_documents("") == "")

print(f"\n{FAILS} failure(s)")
sys.exit(FAILS)
