"""
draft_stance.py
Drafts the SARB_STANCES entry for a new MPC statement, for YOU to check.
One Mistral call (about half a cent), six times a year.

HOW TO USE (after each MPC, e.g. 28 January 2027)
  1. Open the MPC statement on resbank.co.za, select all the text, copy it.
  2. Paste it into a plain text file in this folder, e.g. mpc_2027-01-28.txt
  3. Run (one command):
       python3 draft_stance.py mpc_2027-01-28.txt 2027-01-28
  4. Read the draft it prints (also saved in stance_drafts/2027-01-28.txt).
     Check EVERY number against the statement, and add what economists
     expected before the decision (the AI can't know that from the statement).
  5. Paste the checked entry at the end of SARB_STANCES in score_articles.py,
     and add a row to ../data/sarb_decisions.csv.

Why a human check: this text is sent with every article scored until the
next MPC, so one wrong number would bend about 2 months of scores.
"""
import os
import sys

import ai_client

TEMPLATE = """You summarise a South African Reserve Bank (SARB) Monetary Policy
Committee statement for an analyst. Use ONLY facts stated in the text. If a
fact is not in the text, write "not stated". Do not add opinions.

Reply in exactly this format, plain text, at most 200 words:

SARB MPC statement, <day month year>:
- Decision: <HIKE/CUT/HOLD> <by how much> to <repo rate>% (prime <x>%). Vote <split, and what the minority wanted>.
- Inflation: latest CPI <x>% (<month>); core <x>%. Forecasts: <year> <x>%, <year> <x>%, <year> <x>%.
- Inflation expectations: <what the statement says>.
- Growth: forecasts <year> <x>%, <year> <x>%.
- Risks to inflation: <upside / balanced / downside> because <main reasons, one line>.
- QPM rate path: <what it implies, and how SARB describes it>.
- Tone and guidance: <one or two short quotes or phrases about future policy>.
- Global and rand: <one line: oil, Fed, rand assumptions if stated>.
- Next decision: <date if stated>.
"""


def main():
    if len(sys.argv) < 3:
        print("Use: python3 draft_stance.py <statement.txt> <YYYY-MM-DD>")
        return
    text_file = sys.argv[1]
    day = sys.argv[2]
    if not os.path.exists(text_file):
        print("Can't find", text_file)
        return

    with open(text_file, "r", encoding="utf-8") as f:
        statement = f.read()
    words = len(statement.split())
    print("Statement has %d words. Asking Mistral for a draft (one call)..." % words)
    if words > 6000:
        print("That's long: paste only the statement itself, not the whole web page.")
        return

    draft = ai_client.ask_gemma(TEMPLATE, statement).strip()

    os.makedirs("stance_drafts", exist_ok=True)
    out_file = os.path.join("stance_drafts", day + ".txt")
    entry = '    ["' + day + '", """' + draft + '"""],\n'
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(entry)

    print("")
    print("=" * 70)
    print(entry)
    print("=" * 70)
    print("Saved in", out_file)
    print("")
    print("Before pasting it into SARB_STANCES in score_articles.py:")
    print("  1. Check every number against the statement.")
    print("  2. Add a line on what was expected, e.g. '- A hold was expected (x of y economists).'")
    print("  3. Keep it under ~200 words: it is sent with every article.")


main()
