"""
ZAR news index - Phase 2: AI scoring for the SARB Hawkishness Index
===================================================================
A copy of the SGD scoring script (scoring/score_articles.py) with:
  - the SARB codebook (repo rate, 3% target, vote splits, fuel prices,
    "a weaker rand is hawkish")
  - SARB_STANCES: one entry per MPC statement (add one after every MPC)
  - the article's SOURCE is sent with the headline, so items from SARB's own
    feed ("SARB (official)") count as SARB's own words
The AI service is chosen in ai_client.py (Mistral Medium, as for SGD).

  python3 score_articles.py test              (your 80 hand labels)
  python3 score_articles.py test holdout      (your 30 hold-out labels)
  python3 score_articles.py pool              (every unscored article, newest first)
  python3 score_articles.py pool 2026-11-16   (only from that date on)
  python3 score_articles.py rescore channel "SARB signals"
  python3 score_articles.py rescore ids 31,48

Before running: mistral_api_key.txt (see mistral_ai.py) in this folder, or the
MISTRAL_API_KEY environment variable. relevance_filter.pkl is optional: with
no filter every article goes to the AI (fine for the first weeks).

Codebook version: ZAR v1 (25 Nov 2026).
"""

import csv
from datetime import datetime, timedelta
import json
import os
import sys
import time
from email.utils import parsedate_to_datetime

import pickle

from openpyxl import load_workbook

import ai_client
from ai_client import ask_gemma, DailyLimitReached


# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------

# Which model's score files to use. Set by PROVIDER in ai_client.py:
#   mistral -> ai_scores_..._mistral-large.csv   google -> ai_scores_..._gemma4_31b-cloud.csv
MODEL = ai_client.SCORES_NAME

FILTER_FILE = "relevance_filter.pkl"   # made by train_filter.py

# Thinking models reason step by step before answering. That can improve
# answers but is much slower on an 8 GB Mac. Start with False.
THINK = False

LABEL_FILE = "hand_labels.xlsx"
HOLDOUT_FILE = "hand_labels_holdout.xlsx"
POOL_FILE = "news_pool.csv"

CHANNELS = ["Imported inflation", "Domestic inflation", "SARB signals",
            "Growth and output gap", "Fiscal and politics",
            "Global rates and USD", "None"]
DIRECTIONS = ["hawkish", "dovish", "neutral"]

OUTPUT_COLUMNS = ["id", "headline", "channel", "relevance", "impact",
                  "surprise", "importance", "sarb_direction", "sarb_source",
                  "summary", "seconds", "error"]


# ----------------------------------------------------------------------
# THE CODEBOOK (the AI's instructions - same rules you labelled with)
# ----------------------------------------------------------------------

CODEBOOK = """You are an analyst scoring South African news articles for a SARB
Hawkishness Index.

THE QUESTION: Does this article push the South African Reserve Bank (SARB)
towards raising the repo rate (hawkish) or cutting it (dovish) at its next
Monetary Policy Committee (MPC) meeting?

HOW SARB WORKS:
- SARB sets the repo rate (interest-rate inflation targeting). The rand
  floats freely; SARB does not target it.
- The inflation target is 3%, with a tolerance band of plus or minus 1 point
  (adopted in 2025; the old target was 3-6%). Judge inflation news against
  3%, not against the old band: 4.5% is well above target.
- SARB is forward-looking: the inflation OUTLOOK and inflation EXPECTATIONS
  matter most, growth (the output gap) second.
- Hawkish = closer to a hike (or fewer/later cuts). Dovish = closer to a cut.
- The MPC has 7 members and publishes its vote split. The Quarterly
  Projection Model (QPM) gives a model rate path, used as a "broad guide".

CHANNELS (pick the main one):
- Imported inflation: oil, the monthly fuel price adjustment, food and grain
  prices, drought (El Nino), and the rand's own moves (pass-through)
- Domestic inflation: CPI and core CPI data, wages and wage deals,
  administered prices (Eskom/NERSA electricity tariffs, municipal rates,
  water), inflation expectations surveys (BER, SARB survey)
- SARB signals: MPC decisions, statements and vote splits, speeches by the
  Governor and Deputy Governors, the Monetary Policy Review, Quarterly
  Bulletin, economists' previews and polls about the MPC
- Growth and output gap: GDP, mining and manufacturing output, retail sales,
  unemployment, electricity supply (Eskom), logistics (Transnet), PMIs
- Fiscal and politics: Budget and MTBPS, debt, credit ratings, the GNU
  coalition, elections, AGOA and US trade relations, SOE bailouts
- Global rates and USD: Fed, US data, US yields, the dollar, emerging-market
  risk appetite
- None: not relevant to SARB's decision

SCORES (whole numbers 0-3 only):
Relevance: 0 = no link to SARB's inflation or growth outlook;
  1 = indirect (one company, minor sector, market wrap, party politics);
  2 = clear link (fuel price change, oil move, GDP, wage settlement);
  3 = directly about SARB policy or South African CPI/core CPI ONLY.
Impact: 0 = would not change SARB's view; 1 = small effect on the outlook;
  2 = shifts the inflation or growth outlook a bit;
  3 = could change SARB's decision (big CPI surprise, MPC decision).
Surprise: 0 = already known or expected; 1 = slightly unexpected;
  2 = clear beat or miss vs forecasts; 3 = narrative-changing shock.
Direction: hawkish, dovish or neutral.

RULES:
1. Every story reaches SARB through PRICES, INFLATION EXPECTATIONS or GROWTH.
   Rising prices, rising expectations or stronger growth = hawkish. Falling
   prices or expectations, or weaker growth = dovish.
2. Score each article on its own, as if it were the only article you read.
   Judge surprise against what markets expected before the news.
3. If impact is 0, direction must be neutral.
4. If channel is None, relevance must be 0 (and vice versa).
5. Daily market wraps (JSE, rand, gold moves) usually get impact 0-1. If a
   market wrap reports real news, score that news, but cap relevance at 1
   unless the news is directly about SARB.
6. A WEAKER RAND IS HAWKISH (it raises import and fuel prices); a stronger
   rand is dovish. Score sustained or large rand moves under Imported
   inflation. A small daily move is relevance 1, impact 0-1.
7. Fuel price announcements (the monthly adjustment, announced near month
   end for the first Wednesday of the next month, and the Central Energy
   Fund's mid-month estimates) get relevance 2: fuel moves headline CPI
   directly. A petrol price increase is hawkish; a cut is dovish. Fuel levy
   relief is dovish for CPI.
8. Single-company news scores 0 unless the company is big enough to move the
   economy (Eskom, Transnet, Sasol fuel supply). South Africa's GDP is about
   R7.5-8 trillion and about 17 million people are employed: convert any
   numbers to a share of these.
9. Administrative SARB news (appointments, banking supervision, Prudential
   Authority notices, insurance, cash management, banknotes) scores 0. Only
   monetary policy or outlook news earns relevance 3.
10. Party politics, coalition squabbles and municipal deals count only through
    the outlook (fiscal risk, the rand, investment): relevance at most 1,
    unless they clearly move the budget, credit rating or the rand.
11. US inflation data and Fed decisions go under Global rates and USD. A more
    hawkish Fed is mildly hawkish for SARB (a narrower rate gap weakens the
    rand). Major US prints get relevance 2; market wraps follow rule 5.
12. Oil price stories go under Imported inflation. Threats, warnings and vows
    of disruption get impact 1. Actual supply losses get impact 2 or more.
13. Articles reporting an MPC decision: the direction is the decision versus
    what economists expected beforehand. A hold when a hike was expected is
    dovish; a hike when a hold was expected is hawkish. Surprise is 3 if most
    economists expected a different decision. If the decision matched
    expectations, use the VOTE SPLIT and the tone versus the previous
    statement: a hold with several members voting to hike is hawkish; a hold
    with members voting to cut is dovish; a unanimous expected decision with
    an unchanged tone is neutral. Later commentary about the decision is
    scored on its own content, not this rule.
14. Opinion pieces, essays, sponsored content, personal-finance advice
    ("how the rate decision affects your bond repayment") and long features
    with no new data score None 0/0/0. Foreign company deals and IPOs also
    score None 0/0/0.
15. Property prices and rents get relevance at most 1. Do not let property
    news outweigh actual inflation data.
16. Inflation already published (e.g. a story the week after CPI repeating
    the number) gets surprise 0.

EXAMPLES:
- "SARB holds repo rate at 7.25%, three of seven members vote for a hike"
  (19 of 20 economists expected a hold)
  -> SARB signals, 3/2/1, hawkish (expected hold, but the 4-3 split leans to hikes)
- "SARB unexpectedly keeps rates unchanged; most analysts had expected a hike"
  -> SARB signals, 3/3/3, dovish
- "Petrol price to drop by R1.20 a litre next week"
  -> Imported inflation, 2/2/1, dovish
- "Rand slides to weakest level this year as gold falls and dollar firms"
  -> Imported inflation, 2/1/1, hawkish
- "CPI rises to 5.2%, above the 5.1% consensus"
  -> Domestic inflation, 3/2/1, hawkish
- "ANC and EFF agree coalition to run a metro"
  -> Fiscal and politics, 1/0/0, neutral
- "Five ways to save as interest rates stay high"
  -> None, 0/0/0, neutral

SARB SOURCE (only when the channel is SARB signals): say who is speaking.
- "SARB itself": an MPC decision or statement, the vote split, comments by
  the Governor, a Deputy Governor or an MPC member, a SARB publication
  (Monetary Policy Review, Quarterly Bulletin, speeches). Any article whose
  source is "SARB (official)" is SARB itself.
- "others": other people's views about SARB (economists, analysts, banks,
  FRA and market pricing, previews and polls).
If the article reports an MPC decision or statement, it is "SARB itself",
even when economists' reactions are also quoted.
For every other channel, use "n/a". This does not change any score.

Reply with ONLY a JSON object, no other text:
{"channel": "...", "relevance": 0, "impact": 0, "surprise": 0,
 "sarb_direction": "...", "sarb_source": "...",
 "summary": "one sentence on why this matters (or not) for SARB"}
"""


# ----------------------------------------------------------------------
# SARB STANCE - update after each MPC (Jan, Mar, May, Jul, Sep, Nov)
# ----------------------------------------------------------------------
# Each entry is [date of the MPC statement (YYYY-MM-DD), summary].
# Every article is scored using the latest summary published ON OR BEFORE
# the article's date, so the AI never "knows the future" (no look-ahead).
# To add a new one: copy an entry, change the date and the text.
# Sources: SARB MPC statements (resbank.co.za), SAnews, BusinessTech, EWN.
# TODO for the backtest: add the statements from 2021 to Sep 2025.

SARB_STANCES = [
    ["2025-11-20", """SARB MPC statement, 20 November 2025:
- Decision: CUT by 25bp to 6.75% (prime 10.25%). Unanimous.
- First meeting under the new 3% inflation target (band plus or minus 1).
- CPI 3.6% in October 2025. Forecasts: 3.5% for 2026, 3.6% for 2027.
- QPM: gradual further cuts. Next decision: 29 January 2026."""],
    ["2026-01-29", """SARB MPC statement, 29 January 2026:
- Decision: HOLD at 6.75%. Vote 4-2: two members wanted a 25bp CUT.
- A hold was in line with expectations.
- CPI 3.6% in December 2025; the 2025 average of 3.2% was close to target.
  The rand was strong and gold above $5,000/oz.
- QPM: gradual rate cuts; policy "moderately restrictive", neutral in 2027.
- Next decision: 26 March 2026."""],
    ["2026-03-26", """SARB MPC statement, 26 March 2026:
- Decision: HOLD at 6.75%. Unanimous. Expected.
- The US-Iran war (from late February) pushed oil sharply higher; the rand
  weakened in March and bond yields jumped. SARB stopped its cutting cycle.
- Upside risks to inflation from oil; scenarios point to higher rates.
- Next decision: 28 May 2026."""],
    ["2026-05-28", """SARB MPC statement, 28 May 2026:
- Decision: HIKE by 25bp to 7.00%. Vote 4-2 (two wanted a hold). Widely
  expected. First hike since 2023.
- CPI jumped to 4.0% in April from 3.1% in March on a record fuel jump.
- Forecasts raised: CPI 4.4% for 2026 (from 3.7%), 3.7% for 2027.
- All three risk scenarios pointed to more tightening.
- Next decision: 23 July 2026."""],
    ["2026-07-23", """SARB MPC statement, 23 July 2026:
- Decision: HOLD at 7.00%. Vote 4-2 (two wanted a 25bp hike).
- The hold SURPRISED most analysts, who expected a hike. The rand weakened.
- SARB judged policy restrictive enough; flagged downside risks to growth.
  QPM: rates broadly stable through year-end, then easing as inflation falls.
- Next decision: 23 September 2026."""],
    ["2026-09-23", """SARB MPC statement, 23 September 2026:
- Decision: HIKE by 25bp to 7.25% (prime 10.75%). Unanimous. Expected.
- Fuel-driven inflation from the US-Iran war; CPI 4.4% in August.
- Monthly CPI peak projected at 5.7% in November 2026; CPI back to 3.1% by
  2027Q4 and about 3% in 2028-29. 2026 growth forecast 1.2%.
- Next decision: 19 November 2026."""],
    ["2026-11-19", """SARB MPC statement, 19 November 2026:
- Decision: HOLD at 7.25%. Vote 4-3: THREE members wanted a 25bp HIKE.
  A hold was expected (19 of 20 economists in a Bloomberg poll), but the
  split shows the committee leaning towards more hikes. The Governor: "the
  direction of travel is very clear ... the only disagreement amongst us is
  the pace".
- CPI 5.2% in October (highest since May 2024); fuel inflation about 40%,
  transport over a third of inflation. Headline above 5% expected into early
  2027, then falling as the base effect from pre-war fuel prices drops out.
  Core inflation trending up: the MPC wants to see it reverse. Food and goods
  inflation expected to rise; El Nino and Western Cape water restrictions.
- Risks to inflation assessed as on the UPSIDE. Scenarios: oil peaking at
  $130 (CPI above 5% in 2027, about two more hikes); fiscal/higher global
  yields/weaker rand (at least two hikes).
- Growth just over 1%, rising to about 2%; Q2 2026 contracted.
- QPM shows lower rates in 2027 as inflation returns to 3% ("broad guide").
- "Will not hesitate to raise rates if needed."
- Global: Fed hiked in September 2026 to 3.75-4.00% and markets expect more;
  the Bank of England has hiked; a stronger dollar.
- Next decision: 28 January 2027. Then 18 Mar, 27 May, 22 Jul, 29 Sep,
  25 Nov 2027."""],
]


# ----------------------------------------------------------------------
# ROLLING "STATE OF PLAY" - facts known on the article's date
# ----------------------------------------------------------------------
# Built ONLY from your own data files (never from AI text), and only from
# rows dated ON OR BEFORE the article's date, so there is no look-ahead:
#   ../data/cpi.csv             you add a row once a month (CPI + consensus)
#   ../data/market_pricing.csv  you add a row weekly (FRA pricing of SARB)
#   ../data/markets.csv         USD/ZAR from Yahoo (fetch_data.py)
# About 60-80 words per article, so it adds little cost.
# Switch off with: python3 score_articles.py test holdout nocontext

USE_ROLLING_CONTEXT = True
DATA_FOLDER = os.path.join("..", "data")
_context_files = {}


def read_data_file(name):
    """Read ../data/<name> once (as a list of dictionaries). [] if missing."""
    if name in _context_files:
        return _context_files[name]
    rows = []
    path = os.path.join(DATA_FOLDER, name)
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    _context_files[name] = rows
    return rows


def latest_row_on_or_before(rows, date_column, day):
    """The last row whose date is on or before 'day' (rows sorted by date)."""
    chosen = None
    for row in rows:
        if row.get(date_column, "") != "" and row[date_column] <= day:
            chosen = row
    return chosen


def rolling_context(day):
    """A few short lines of facts known on 'day' (YYYY-MM-DD)."""
    if not USE_ROLLING_CONTEXT or day == "":
        return ""
    lines = []

    cpi = latest_row_on_or_before(read_data_file("cpi.csv"), "release_date", day)
    if cpi is not None:
        text = "- Latest CPI (" + cpi["month"] + ", released " + cpi["release_date"] + "): "
        text = text + cpi["headline"] + "% y/y"
        if cpi.get("core", "") != "":
            text = text + ", core " + cpi["core"] + "%"
        if cpi.get("consensus", "") != "":
            text = text + " (consensus was " + cpi["consensus"] + "%)"
        lines.append(text + ". Target 3% (band 2-4%).")
        if cpi.get("next_release_date", "") != "" and cpi["next_release_date"] >= day:
            text = "- Next CPI release: " + cpi["next_release_date"]
            if cpi.get("next_consensus", "") != "":
                text = text + ", consensus " + cpi["next_consensus"] + "%"
            lines.append(text + ".")

    pricing = latest_row_on_or_before(read_data_file("market_pricing.csv"), "date", day)
    # skip old pricing once its meeting has passed (it would mislead)
    if pricing is not None and pricing.get("next_meeting", "") >= day:
        text = "- Market pricing (" + pricing["date"] + "): " + pricing["bp_next_meeting"]
        text = text + "bp of hikes for the MPC on " + pricing["next_meeting"]
        if pricing.get("bp_12m", "") != "":
            text = text + ", " + pricing["bp_12m"] + "bp over 12 months"
        lines.append(text + ".")

    markets = read_data_file("markets.csv")
    now = latest_row_on_or_before(markets, "date", day)
    month_ago_day = (datetime.strptime(day, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    before = latest_row_on_or_before(markets, "date", month_ago_day)
    if now is not None and before is not None and now.get("USD/ZAR", "") != "" and before.get("USD/ZAR", "") != "":
        level_now = float(now["USD/ZAR"])
        level_before = float(before["USD/ZAR"])
        change = (level_now / level_before - 1) * 100
        word = "weaker" if change > 0 else "stronger"
        lines.append("- USD/ZAR %.2f, rand %.1f%% %s over the past month." % (level_now, abs(change), word))

    if len(lines) == 0:
        return ""
    return "\n".join(lines)


def article_date(published):
    """Turn an RSS date like 'Thu, 15 Oct 2026 15:12:25 +0000' into 'YYYY-MM-DD'."""
    try:
        return parsedate_to_datetime(str(published)).strftime("%Y-%m-%d")
    except Exception:
        return ""


def stance_for(date_text):
    """Latest SARB stance published on or before the article's date."""
    if date_text == "":
        # Unknown date: use the most recent stance
        return SARB_STANCES[-1][1]
    chosen = ""
    for entry in SARB_STANCES:
        if entry[0] <= date_text:
            chosen = entry[1]
    return chosen


# ----------------------------------------------------------------------
# TALKING TO THE AI (through ai_client.py: Mistral or Google)
# ----------------------------------------------------------------------

def ask_ai(headline, summary, stance, source="", day=""):
    """Send one article to the AI. Returns a dictionary of scores.
    The source is included so SARB's own publications are recognised;
    'day' (YYYY-MM-DD) picks the rolling state of play for that date."""
    article = "Headline: " + headline + "\nSummary: " + summary
    if source != "":
        article = "Source: " + source + "\n" + article

    instructions = CODEBOOK
    if stance != "":
        instructions = (CODEBOOK + "\nCURRENT SARB STANCE (judge the article's "
                        "direction and surprise relative to this):\n" + stance)
    facts = rolling_context(day)
    if facts != "":
        instructions = (instructions + "\n\nSTATE OF PLAY ON " + day + " (facts known that "
                        "day; use them to judge surprise):\n" + facts)
    instructions = instructions + "\n\nReply with ONLY the JSON object, nothing else."

    text = ask_gemma(instructions, article)
    return extract_json(text)


def extract_json(text):
    """
    Pull the JSON object out of the model's reply.
    Handles replies wrapped in ```json ... ``` or with extra words around them.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        snippet = text.strip().replace("\n", " ")[:120]
        if snippet == "":
            snippet = "(empty reply)"
        raise Exception("no JSON found. Model replied: " + snippet)
    return json.loads(text[start:end + 1])


def clean_scores(raw):
    """
    Check the AI's answer is valid. Returns (scores, problem).
    Scores are kept exactly as the AI gave them; we only check the format.
    """
    scores = {}

    channel = str(raw.get("channel", "")).strip()
    if channel not in CHANNELS:
        return None, "unknown channel: " + channel
    scores["channel"] = channel

    for name in ["relevance", "impact", "surprise"]:
        try:
            value = int(raw.get(name))
        except Exception:
            return None, "bad " + name + ": " + str(raw.get(name))
        if value < 0 or value > 3:
            return None, name + " out of range: " + str(value)
        scores[name] = value

    direction = str(raw.get("sarb_direction", "")).strip().lower()
    if direction not in DIRECTIONS:
        return None, "unknown direction: " + direction
    scores["sarb_direction"] = direction

    # Who is speaking, for SARB signals articles only
    source_text = str(raw.get("sarb_source", "")).strip().lower()
    source = "n/a"
    if channel == "SARB signals":
        source = "unknown"
        if "itself" in source_text or source_text == "sarb":
            source = "SARB itself"
        if "other" in source_text:
            source = "others"
    scores["sarb_source"] = source

    scores["summary"] = str(raw.get("summary", "")).strip()
    scores["importance"] = scores["relevance"] * (scores["impact"] + scores["surprise"])
    return scores, ""


def score_one(headline, summary, stance, source="", day=""):
    """Score one article, retrying once if the answer is invalid."""
    start = time.time()
    problem = ""
    for attempt in range(2):
        try:
            raw = ask_ai(headline, summary, stance, source, day)
            scores, problem = clean_scores(raw)
            if scores is not None:
                # tag scores from the smaller fallback model, to redo with 31B later
                if ai_client.backend.last_model_used != ai_client.backend.MODEL:
                    scores["summary"] = "[26B] " + scores["summary"]
                scores["seconds"] = round(time.time() - start, 1)
                scores["error"] = ""
                return scores
        except DailyLimitReached:
            raise
        except Exception as error:
            problem = str(error)

    # Both attempts failed: return an empty row with the error noted
    empty = {"channel": "", "relevance": "", "impact": "", "surprise": "",
             "importance": "", "sarb_direction": "", "sarb_source": "", "summary": "",
             "seconds": round(time.time() - start, 1), "error": problem}
    return empty


# ----------------------------------------------------------------------
# SAVING (one row at a time, so you can stop and restart)
# ----------------------------------------------------------------------

def output_name(kind):
    safe_model = MODEL.replace(":", "_").replace("/", "_")
    return "ai_scores_" + kind + "_" + safe_model + ".csv"


def already_scored(filename):
    """List of ids already in the output file."""
    done = []
    if not os.path.exists(filename):
        return done
    with open(filename, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["error"] == "":
                done.append(str(row["id"]))
    return done


def read_rows(filename):
    rows = []
    with open(filename, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def write_rows(filename, rows):
    with open(filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            clean = {}
            for column in OUTPUT_COLUMNS:
                clean[column] = row.get(column, "")
            writer.writerow(clean)


def update_columns(filename):
    """Older score files have no sarb_source column: add it (empty) once."""
    if not os.path.exists(filename):
        return
    with open(filename, "r", encoding="utf-8", newline="") as f:
        header = f.readline()
    if "sarb_source" not in header:
        write_rows(filename, read_rows(filename))
        print("(added the sarb_source column to " + filename + ")")


def append_row(filename, row):
    new_file = not os.path.exists(filename)
    with open(filename, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def load_filter():
    """The Python relevance filter from train_filter.py, or None if missing."""
    if not os.path.exists(FILTER_FILE):
        print("No " + FILTER_FILE + " yet: every article goes to Gemma.")
        print("(Run python3 train_filter.py once to save most of the daily allowance.)")
        return None
    with open(FILTER_FILE, "rb") as f:
        return pickle.load(f)


def filter_says_skip(the_filter, headline, summary):
    """Returns (skip, chance). Skip only if the chance of relevance is low
    AND the article mentions none of the must-send words."""
    for word in the_filter["must_send"]:
        if word in headline or word in summary:
            return False, 1.0
    text = (headline + ". " + summary).lower()
    X = the_filter["vectorizer"].transform([text])
    chance = the_filter["model"].predict_proba(X)[0][1]
    return chance < the_filter["threshold"], chance


def skipped_scores(chance):
    return {"channel": "None", "relevance": 0, "impact": 0, "surprise": 0,
            "importance": 0, "sarb_direction": "neutral", "sarb_source": "n/a",
            "summary": "Skipped by the Python filter (chance of relevance %.0f%%)" % (chance * 100),
            "seconds": 0, "error": ""}


def score_list(articles, filename, use_filter=False):
    """Score a list of articles (each a dict with id, headline, summary).
    use_filter=True: articles the Python filter rates unlikely to matter
    are saved with zero scores, without asking Gemma."""
    update_columns(filename)
    done = already_scored(filename)
    todo = []
    for article in articles:
        if str(article["id"]) not in done:
            todo.append(article)

    the_filter = None
    if use_filter:
        the_filter = load_filter()

    print("Model: " + ai_client.backend.MODEL + " (" + ai_client.PROVIDER + ")")
    print(str(len(articles)) + " articles, " + str(len(done))
          + " already scored, " + str(len(todo)) + " to go")
    print("")

    count = 0
    asked = 0
    skipped = 0
    for article in todo:
        count = count + 1
        row = {"id": article["id"], "headline": article["headline"]}

        skip = False
        if the_filter is not None:
            skip, chance = filter_says_skip(the_filter, article["headline"], article["summary"])
        if skip:
            scores = skipped_scores(chance)
            skipped = skipped + 1
            for key in scores:
                row[key] = scores[key]
            append_row(filename, row)
            print(str(count) + "/" + str(len(todo)) + "  skipped (%.0f%%)  " % (chance * 100)
                  + article["headline"][:60])
            continue

        day = article_date(article.get("published", ""))
        stance = stance_for(day)
        try:
            scores = score_one(article["headline"], article["summary"], stance,
                               article.get("source", ""), day)
        except DailyLimitReached:
            print("")
            print("STOPPED: the AI service says the limit is used up (Mistral credits?).")
            print("Everything so far is saved. Run the same command tomorrow to carry on.")
            print("Sent to the AI: " + str(asked) + ", skipped by the filter: " + str(skipped))
            return
        asked = asked + 1

        for key in scores:
            row[key] = scores[key]
        append_row(filename, row)

        if scores["error"] == "":
            print(str(count) + "/" + str(len(todo)) + "  "
                  + scores["channel"] + " " + str(scores["relevance"]) + "/"
                  + str(scores["impact"]) + "/" + str(scores["surprise"]) + " "
                  + scores["sarb_direction"] + "  (" + str(scores["seconds"]) + "s)  "
                  + article["headline"][:60])
        else:
            print(str(count) + "/" + str(len(todo)) + "  ERROR: "
                  + scores["error"][:100])

    print("")
    print("Sent to the AI: " + str(asked) + ", skipped by the filter: " + str(skipped))
    print("Saved to " + filename)


# ----------------------------------------------------------------------
# MODE 1: TEST ON YOUR HAND LABELS
# ----------------------------------------------------------------------

def load_hand_labels(filename):
    """Read the Labels sheet into a list of dictionaries (skips unfinished rows)."""
    sheet = load_workbook(filename)["Labels"]
    labels = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        if row[7] is None or row[8] is None or row[9] is None or row[11] is None:
            continue
        labels.append({
            "id": str(row[0]),
            "headline": str(row[3] or ""),
            "summary": str(row[4] or ""),
            "source": str(row[2] or ""),
            "published": str(row[1] or ""),
            "channel": row[6],
            "relevance": row[7],
            "impact": row[8],
            "surprise": row[9],
            "sarb_direction": row[11],
        })
    return labels


def direction_number(direction):
    if direction == "hawkish":
        return 1
    if direction == "dovish":
        return -1
    return 0


def compare(labels, filename):
    """Print how closely the AI matches your hand labels."""
    ai = {}
    with open(filename, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["error"] == "":
                ai[str(row["id"])] = row

    pairs = []
    for label in labels:
        if label["id"] in ai:
            pairs.append([label, ai[label["id"]]])

    n = len(pairs)
    if n == 0:
        print("No scored articles to compare yet.")
        return

    print("")
    print("=" * 60)
    print("AI vs YOUR LABELS  (" + str(n) + " articles, model " + MODEL + ")")
    print("=" * 60)

    # Scores: exact match, within one point, average gap (you minus AI)
    for name in ["relevance", "impact", "surprise"]:
        exact = 0
        within_one = 0
        total_gap = 0
        for pair in pairs:
            human = int(pair[0][name])
            machine = int(pair[1][name])
            if human == machine:
                exact = exact + 1
            if abs(human - machine) <= 1:
                within_one = within_one + 1
            total_gap = total_gap + (human - machine)
        print(name.ljust(10) + "  exact " + str(round(100 * exact / n)) + "%"
              + "   within 1: " + str(round(100 * within_one / n)) + "%"
              + "   avg gap (you - AI): " + str(round(total_gap / n, 2)))

    # Channel and direction agreement
    same_channel = 0
    same_direction = 0
    for pair in pairs:
        if pair[0]["channel"] == pair[1]["channel"]:
            same_channel = same_channel + 1
        if pair[0]["sarb_direction"] == pair[1]["sarb_direction"]:
            same_direction = same_direction + 1
    print("channel     same " + str(round(100 * same_channel / n)) + "%")
    print("direction   same " + str(round(100 * same_direction / n)) + "%")

    # Direction table: rows = you, columns = AI
    print("")
    print("Direction table (rows = you, columns = AI):")
    print("".ljust(10) + "hawkish".rjust(9) + "dovish".rjust(9) + "neutral".rjust(9))
    for human_dir in DIRECTIONS:
        line = human_dir.ljust(10)
        for ai_dir in DIRECTIONS:
            count = 0
            for pair in pairs:
                if pair[0]["sarb_direction"] == human_dir and pair[1]["sarb_direction"] == ai_dir:
                    count = count + 1
            line = line + str(count).rjust(9)
        print(line)

    # PPI preview: the signed score that feeds the index
    # signed = direction (+1/-1/0) x importance
    human_total = 0
    ai_total = 0
    for pair in pairs:
        human_imp = int(pair[0]["relevance"]) * (int(pair[0]["impact"]) + int(pair[0]["surprise"]))
        ai_imp = int(pair[1]["importance"])
        human_total = human_total + direction_number(pair[0]["sarb_direction"]) * human_imp
        ai_total = ai_total + direction_number(pair[1]["sarb_direction"]) * ai_imp
    print("")
    print("Average signed score (direction x importance):")
    print("  you: " + str(round(human_total / n, 3))
          + "   AI: " + str(round(ai_total / n, 3))
          + "   gap (you - AI): " + str(round((human_total - ai_total) / n, 3)))
    print("  This gap is the PPI correction the index will apply.")

    # The biggest disagreements, to learn from
    print("")
    print("Biggest disagreements (by importance gap):")
    gaps = []
    for pair in pairs:
        human_imp = int(pair[0]["relevance"]) * (int(pair[0]["impact"]) + int(pair[0]["surprise"]))
        ai_imp = int(pair[1]["importance"])
        gaps.append([abs(human_imp - ai_imp), pair, human_imp, ai_imp])
    # simple sort by the first item, biggest first
    gaps.sort(key=lambda item: item[0], reverse=True)
    shown = 0
    for item in gaps:
        if shown == 8 or item[0] == 0:
            break
        pair = item[1]
        print("- " + pair[0]["headline"][:70])
        print("    you: " + str(pair[0]["channel"]) + " "
              + str(pair[0]["relevance"]) + "/" + str(pair[0]["impact"]) + "/"
              + str(pair[0]["surprise"]) + " " + str(pair[0]["sarb_direction"]))
        print("    AI:  " + pair[1]["channel"] + " "
              + pair[1]["relevance"] + "/" + pair[1]["impact"] + "/"
              + pair[1]["surprise"] + " " + pair[1]["sarb_direction"]
              + "  -- " + pair[1]["summary"][:90])
        shown = shown + 1


def test(kind, context=True):
    """Score the hand labels and compare. context=False switches off the
    rolling state of play and saves to a separate '..._nocontext' file,
    so you can compare the two cheaply (30 hold-out articles ≈ 3 cents)."""
    global USE_ROLLING_CONTEXT
    USE_ROLLING_CONTEXT = context
    if kind == "holdout":
        labels = load_hand_labels(HOLDOUT_FILE)
        filename = output_name("holdout")
    else:
        labels = load_hand_labels(LABEL_FILE)
        filename = output_name("test")
    if not context:
        filename = filename.replace(".csv", "_nocontext.csv")
    score_list(labels, filename)
    compare(labels, filename)


# ----------------------------------------------------------------------
# MODE 2: SCORE THE WHOLE POOL
# ----------------------------------------------------------------------

def pool(since=""):
    """Scores the pool NEWEST FIRST, so the latest week is ready soonest.
    since="2026-11-16": only articles published on or after that date."""
    articles = []
    with open(POOL_FILE, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            day = article_date(row["published"])
            if since != "" and day < since:
                continue
            articles.append({"id": row["id"], "headline": row["headline"],
                             "summary": row["summary"], "source": row["source"],
                             "published": row["published"], "day": day})

    # newest first: sort by date, then reverse
    def by_day(article):
        return article["day"]
    articles.sort(key=by_day)
    articles.reverse()

    if since != "":
        print("Only articles from " + since + " onwards")
    score_list(articles, output_name("pool"), use_filter=True)


# ----------------------------------------------------------------------
# MODE 2b: SCORE THE HISTORICAL (BACKFILLED) ARTICLES, ONE YEAR AT A TIME
# ----------------------------------------------------------------------
#   python3 score_articles.py history 2022
# Reads historical_pool.csv (made by backfill_news.py), scores only articles
# published in that year, saves to ai_scores_history_<model>.csv. Resumable.

HISTORY_FILE = "historical_pool.csv"


def history(year):
    # Safety check: every SARB statement of that year must be in SARB_STANCES,
    # or articles would be judged against an out-of-date stance
    has_year = False
    for entry in SARB_STANCES:
        if entry[0][:4] == year:
            has_year = True
    if not has_year:
        print("No SARB_STANCES entries for " + year + " yet. Add that year's SARB")
        print("statements first, then run this again.")
        return
    first_stance = SARB_STANCES[0][0]
    articles = []
    skipped = 0
    with open(HISTORY_FILE, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            day = article_date(row["published"])
            if day[:4] != year:
                continue
            if day < first_stance:
                skipped = skipped + 1
                continue
            articles.append({"id": row["id"], "headline": row["headline"],
                             "summary": row["summary"], "published": row["published"]})
    if skipped > 0:
        print("Skipped " + str(skipped) + " articles dated before the first SARB stance ("
              + first_stance + ")")
    score_list(articles, output_name("history"))


# ----------------------------------------------------------------------
# MODE 3: RE-SCORE ONLY SOME ARTICLES (cheap, after a small codebook change)
# ----------------------------------------------------------------------
#   python3 score_articles.py rescore channel "SARB signals"
#   python3 score_articles.py rescore ids 31,48,376
# Only the chosen articles are sent to the AI again; every other row in the
# pool scores file stays exactly as it is.

def rescore(how, value):
    filename = output_name("pool")
    update_columns(filename)
    rows = read_rows(filename)

    chosen = []
    if how == "channel":
        for row in rows:
            if row["channel"] == value:
                chosen.append(row["id"])
    elif how == "fallback":
        # articles scored by the smaller 26B model: redo them with 31B only
        ai_client.backend.FALLBACK_MODEL = ""
        for row in rows:
            if row["summary"].startswith("[26B]"):
                chosen.append(row["id"])
    elif how == "ids":
        for part in value.split(","):
            part = part.strip()
            if part != "":
                chosen.append(part)
    else:
        print("Use: rescore channel <channel name>   or   rescore ids <id,id,...>   or   rescore fallback")
        return

    pool_by_id = {}
    with open(POOL_FILE, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pool_by_id[row["id"]] = row

    print("Re-scoring " + str(len(chosen)) + " articles (the other "
          + str(len(rows) - len(chosen)) + " stay as they are)")
    print("")
    count = 0
    for row in rows:
        if row["id"] not in chosen or row["id"] not in pool_by_id:
            continue
        count = count + 1
        article = pool_by_id[row["id"]]
        day = article_date(article["published"])
        stance = stance_for(day)
        try:
            scores = score_one(article["headline"], article["summary"], stance,
                               article.get("source", ""), day)
        except DailyLimitReached:
            print("STOPPED: the AI service says the limit is used up (Mistral credits?). Saving what is done so far.")
            break
        if scores["error"] != "":
            print(str(count) + ". ERROR, kept the old scores: " + scores["error"][:80])
            continue
        before = (row["channel"] + " " + str(row["relevance"]) + "/" + str(row["impact"])
                  + "/" + str(row["surprise"]) + " " + row["sarb_direction"])
        for key in scores:
            row[key] = scores[key]
        after = (scores["channel"] + " " + str(scores["relevance"]) + "/"
                 + str(scores["impact"]) + "/" + str(scores["surprise"]) + " "
                 + scores["sarb_direction"])
        source = ""
        if scores["sarb_source"] != "n/a":
            source = "  [" + scores["sarb_source"] + "]"
        print(str(count) + ". id " + row["id"] + ": " + before + "  ->  " + after + source
              + "   " + article["headline"][:55])

    write_rows(filename, rows)
    print("")
    print("Saved " + filename)


# ----------------------------------------------------------------------
# MODE 4: CHECK GOOGLE'S GEMMA AGREES WITH THE OLLAMA GEMMA
# ----------------------------------------------------------------------
#   python3 score_articles.py consistency
# Re-scores 20 of your hand-labelled articles through Google and compares
# with the scores Ollama's Gemma gave them before. Saves nothing.

def consistency(how_many):
    old_rows = read_rows(output_name("test"))
    labels = load_hand_labels(LABEL_FILE)
    by_id = {}
    for label in labels:
        by_id[str(label["id"])] = label

    same_channel = 0
    same_direction = 0
    importance_gap = 0
    count = 0
    print("Re-scoring " + str(how_many) + " articles through Google...")
    print("")
    for old in old_rows:
        if count >= how_many:
            break
        if old["error"] != "" or old["id"] not in by_id:
            continue
        label = by_id[old["id"]]
        stance = stance_for(article_date(str(label.get("published", ""))))
        try:
            new = score_one(label["headline"], label["summary"], stance)
        except DailyLimitReached:
            print("Google's daily limit is used up. Try again tomorrow.")
            return
        if new["error"] != "":
            print("ERROR: " + new["error"][:80])
            continue
        count = count + 1
        if new["channel"] == old["channel"]:
            same_channel = same_channel + 1
        if new["sarb_direction"] == old["sarb_direction"]:
            same_direction = same_direction + 1
        importance_gap = importance_gap + abs(int(new["importance"]) - int(old["importance"]))
        print("%2d. before: %-22s %-8s %2s   now: %-22s %-8s %2s   %s" % (
            count, old["channel"], old["sarb_direction"], old["importance"],
            new["channel"], new["sarb_direction"], new["importance"], label["headline"][:40]))

    if count == 0:
        return
    print("")
    print("Same channel:   %d of %d" % (same_channel, count))
    print("Same direction: %d of %d" % (same_direction, count))
    print("Average importance gap: %.1f (on a 0-18 scale)" % (importance_gap * 1.0 / count))
    print("Expect most to match. A few small differences are normal.")


# ----------------------------------------------------------------------
# MODE: ESTIMATE THE COST BEFORE SCORING (no AI calls, free)
# ----------------------------------------------------------------------

COST_PER_ARTICLE = 0.001     # dollars, Mistral Medium, measured on the SGD project


def estimate():
    """How many pool articles are still unscored, and roughly what scoring
    them would cost. Makes no AI calls."""
    filename = output_name("pool")
    done = already_scored(filename)
    waiting = 0
    for row in read_rows(POOL_FILE):
        if str(row["id"]) not in done:
            waiting = waiting + 1
    print("Unscored articles in the pool: %d" % waiting)
    if os.path.exists(FILTER_FILE):
        print("With the relevance filter (~40%% sent to the AI): about $%.2f"
              % (waiting * 0.4 * COST_PER_ARTICLE))
    else:
        print("No relevance filter yet, so every article goes to the AI: about $%.2f"
              % (waiting * COST_PER_ARTICLE))
    print("Rough guide only: check the Usage page in the Mistral console.")


# ----------------------------------------------------------------------
# RUN
# ----------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "pool":
        pool(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "pool":
        pool()
    elif len(sys.argv) > 2 and sys.argv[1] == "history":
        history(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "rescore" and sys.argv[2] == "fallback":
        rescore("fallback", "")
    elif len(sys.argv) > 3 and sys.argv[1] == "rescore":
        rescore(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "estimate":
        estimate()
    elif len(sys.argv) > 1 and sys.argv[1] == "context":
        # print the state of play for a date, free: python3 score_articles.py context 2026-11-24
        day = sys.argv[2] if len(sys.argv) > 2 else datetime.now().strftime("%Y-%m-%d")
        print(stance_for(day))
        print("")
        print(rolling_context(day) or "(no state of play: data files missing)")
    elif len(sys.argv) > 2 and sys.argv[1] == "test" and sys.argv[2] == "holdout":
        test("holdout", "nocontext" not in sys.argv)
    elif len(sys.argv) > 1 and sys.argv[1] == "test":
        test("test", "nocontext" not in sys.argv)
    elif len(sys.argv) > 1 and sys.argv[1] == "consistency":
        consistency(20)
    else:
        print("Use:  python3 score_articles.py estimate   (free: unscored count and rough cost)")
        print("  or: python3 score_articles.py context 2026-11-24   (free: what the AI is told that day)")
        print("  or: python3 score_articles.py test holdout nocontext   (hold-out without the state of play)")
        print("  or: python3 score_articles.py test   (score your 80 labels)")
        print("  or: python3 score_articles.py test holdout   (score your holdout labels)")
        print("  or: python3 score_articles.py pool   (score the whole pool, newest first)")
        print("  or: python3 score_articles.py pool 2026-11-16   (only from that date on)")
        print("  or: python3 score_articles.py rescore fallback   (redo [26B] articles with 31B)")
        print("  or: python3 score_articles.py history 2022   (backfilled articles of one year)")
        print('  or: python3 score_articles.py rescore channel "SARB signals"   (only those)')
        print("  or: python3 score_articles.py rescore ids 31,48   (only those ids)")
        print("  or: python3 score_articles.py consistency   (Google vs old Ollama scores)")
