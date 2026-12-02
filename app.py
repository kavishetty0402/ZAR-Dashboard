"""
app.py - ZAR Weekly (South African rand dashboard)
Run on your Mac:  streamlit run app.py
Three tabs:

  Markets                   the rand vs majors and EM peers, USD/ZAR,
                            commodities (gold, PGMs, oil), equities, US yields
  SARB Hawkishness Index    the news index (data/weekly_index.csv), SARB's
                            own voice (MPC votes) and what markets price
  Fair value                medium-term BEER on the trade-weighted rand (REER),
                            short-term model, and the rand in risk-off weeks
                            (fair_value.py)
  Trading desk              carry, carry-to-vol, forwards and breakevens,
                            a forecast cone, the EM carry basket and a
                            signal checklist for trade ideas

Data (all in data/):
  markets.csv          Yahoo closes (fetch_data.py, daily on GitHub)
  weekly_index.csv     SARB index (scoring/zar/, daily on GitHub)
  weekly_articles.csv  the scored articles behind the index
  sarb_decisions.csv   every MPC decision and vote split   (edit after each MPC)
  policy_rates.csv     policy rates for the EM carry table  (edit when they change)
  market_pricing.csv   FRA pricing of SARB, from the news   (add a row weekly)

Everything on the Trading desk tab is built from free data, so some numbers
are stand-ins for what a desk would use (said on each chart). It is a
starting point for discussion, not investment advice.
"""
import math
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# style.py sits in the same folder as this file
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from style import *   # colours, CSS and chart helpers (same design as the SGD dashboard)
import fair_value         # the two fair-value models (medium-term BEER, short-term weekly)

st.set_page_config(page_title="ZAR Weekly", layout="wide")

DATA = os.path.join(HERE, "data")
MARKETS_FILE = os.path.join(DATA, "markets.csv")
INDEX_FILE = os.path.join(DATA, "weekly_index.csv")
ARTICLES_FILE = os.path.join(DATA, "weekly_articles.csv")
DECISIONS_FILE = os.path.join(DATA, "sarb_decisions.csv")
POLICY_FILE = os.path.join(DATA, "policy_rates.csv")
PRICING_FILE = os.path.join(DATA, "market_pricing.csv")

# Channel colours: inflation = orange family, growth = blue, policy and rates = greys
CHANNELS = [
    ["Imported inflation", ORANGE],
    ["Domestic inflation", LIGHT_ORANGE],
    ["Growth and output gap", BLUE],
    ["Global rates and USD", GREY],
    ["SARB signals", SLATE],
    ["Fiscal and politics", LIGHT_GREY],
]

CURRENCIES = ["USD", "EUR", "GBP", "CNY", "JPY", "BRL", "MXN", "TRY", "INR", "IDR"]
EM_PEERS = ["BRL", "MXN", "TRY", "INR", "IDR"]
EQUITIES = ["JSE Top 40 (Satrix 40)", "MSCI South Africa (USD)", "MSCI EM (USD)", "S&P 500"]
SHORT_NAMES = {"JSE Top 40 (Satrix 40)": "JSE Top 40", "MSCI South Africa (USD)": "MSCI SA ($)",
               "MSCI EM (USD)": "MSCI EM ($)", "S&P 500": "S&P 500"}
COMMODITIES = ["Gold", "Platinum", "Palladium", "Brent oil"]

TRADING_DAYS = 252

apply_css()


def show_table(data, **options):
    """st.dataframe at full width on any Streamlit version: newer versions
    take width="stretch", older ones use_container_width=True."""
    try:
        st.dataframe(data, width="stretch", **options)
    except TypeError:
        st.dataframe(data, use_container_width=True, **options)



# ================================================================ data
@st.cache_data(ttl=3600)
def load_markets():
    table = pd.read_csv(MARKETS_FILE, index_col="date", parse_dates=True)
    table = table.sort_index()
    table = fair_value.remove_spikes(table)
    table = table.ffill()   # fill holidays with the last value
    # The rand against each currency: units of that currency per 1 ZAR
    # = (currency per USD) / (ZAR per USD).  Going UP = rand stronger.
    for code in CURRENCIES:
        if code == "USD":
            table["ZAR/USD"] = 1.0 / table["USD/ZAR"]
        elif "USD/" + code in table.columns:
            table["ZAR/" + code] = table["USD/" + code] / table["USD/ZAR"]
    return table


@st.cache_data(ttl=3600)
def load_index():
    """(weeks, articles) for the 'events once' version, or (None, None)."""
    if not os.path.exists(INDEX_FILE) or not os.path.exists(ARTICLES_FILE):
        return None, None
    weeks = pd.read_csv(INDEX_FILE)
    weeks = weeks[weeks["version"] == "events once"].copy()
    weeks["week_end"] = pd.to_datetime(weeks["week_end"]).dt.date
    weeks = weeks.sort_values("week_end").reset_index(drop=True)
    articles = pd.read_csv(ARTICLES_FILE)
    articles["week_end"] = pd.to_datetime(articles["week_end"]).dt.date
    return weeks, articles


@st.cache_data(ttl=3600)
def load_small_tables():
    decisions = pd.read_csv(DECISIONS_FILE, parse_dates=["date"]).sort_values("date")
    policy = pd.read_csv(POLICY_FILE)
    pricing = pd.read_csv(PRICING_FILE, parse_dates=["date"]).sort_values("date")
    return decisions, policy, pricing


def repo_on(decisions, day):
    """The repo rate in force on a given day (the last decision on or before it)."""
    rate = None
    for _, row in decisions.iterrows():
        if row["date"] <= pd.Timestamp(day):
            rate = row["repo_after"]
    return rate


def repo_series(decisions, index):
    """Repo rate for every date in 'index' (a step line)."""
    values = []
    for day in index:
        values.append(repo_on(decisions, day))
    return pd.Series(values, index=index, dtype="float64")


def realised_vol(series, days):
    """Annualised volatility of daily % moves over the last 'days' trading days.
    = standard deviation of daily log changes x square root of 252."""
    logs = np.log(series.dropna())
    moves = logs.diff().dropna().tail(days)
    if len(moves) < days * 0.8:
        return None
    return float(moves.std() * math.sqrt(TRADING_DAYS) * 100)


def rolling_vol(series, days):
    logs = np.log(series.dropna())
    return logs.diff().rolling(days).std() * math.sqrt(TRADING_DAYS) * 100


def weekly(series):
    """Friday closes (or the last day of each week)."""
    return series.dropna().resample("W-FRI").last().dropna()


def least_squares(y, columns):
    """Ordinary least squares: y = a + b1*x1 + b2*x2 + ...
    Returns (coefficients with the constant first, fitted values, R squared)."""
    X = np.column_stack([np.ones(len(y))] + columns)
    coefficients, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coefficients
    total = ((y - y.mean()) ** 2).sum()
    left_over = ((y - fitted) ** 2).sum()
    r_squared = 1 - left_over / total if total > 0 else float("nan")
    return coefficients, fitted, r_squared


def bar_chart(names, values, colours, hover_label, height):
    """Horizontal bars with bold labels, house style."""
    texts = []
    for value in values:
        texts.append("<b>%s</b>" % signed(value, 2, "%"))
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=colours, line=dict(width=0)),
        text=texts, textposition="outside", cliponaxis=False,
        textfont=dict(family=FONT, size=11),
        hovertemplate="<b>" + hover_label + "%{y}</b>: %{x:+.2f}%<extra></extra>"))
    house_layout(fig, height, hover="closest", right_margin=50)
    pad_bars(fig, values)
    fig.update_xaxes(showspikes=False, ticksuffix="%", tickformat="+.1f", showgrid=True,
                     gridcolor=GRID)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12))
    fig.add_vline(x=0, line_color=GREY, line_width=1.4)
    return fig


# ============================================================== header
if not os.path.exists(MARKETS_FILE):
    st.markdown("<div class='kicker'>SOUTH AFRICAN RAND · WEEKLY</div>"
                "<div class='page-title'>ZAR Weekly</div>", unsafe_allow_html=True)
    st.warning("No market data yet (data/markets.csv is missing). On GitHub, open the "
               "Actions tab, click 'Daily update', then 'Run workflow'.")
    st.stop()

markets = load_markets()
index_weeks, index_articles = load_index()
decisions, policy_rates, pricing = load_small_tables()

weeks = completed_weeks(date.today(), 12)
labels = []
for monday, sunday in weeks:
    labels.append("%s – %s" % (monday.strftime("%d %b"), sunday.strftime("%d %b %Y")))

top_left, top_right = st.columns([3, 1], vertical_alignment="bottom")
with top_right:
    choice = st.selectbox("Week", labels, index=0, key="zar_week")
monday, sunday = weeks[labels.index(choice)]
previous_sunday = monday - timedelta(days=1)

with top_left:
    st.markdown("<div class='kicker'>SOUTH AFRICAN RAND · WEEKLY</div>"
                "<div class='page-title'>ZAR Weekly</div>", unsafe_allow_html=True)

index_row = None
if index_weeks is not None:
    match = index_weeks[index_weeks["week_end"] == sunday]
    if len(match) > 0:
        index_row = match.iloc[0]

# ============================================== headline for the call
moves = []
for code in CURRENCIES:
    column = "ZAR/" + code
    if column in markets.columns:
        change = pct_change(markets[column], previous_sunday, sunday)
        if not is_missing(change):
            moves.append([code, change])
moves.sort(key=lambda row: row[1])

usd_move = 0.0
peer_total = 0.0
peer_count = 0
for code, change in moves:
    if code == "USD":
        usd_move = change
    if code in EM_PEERS:
        peer_total = peer_total + change
        peer_count = peer_count + 1
peer_move = peer_total / peer_count if peer_count > 0 else None

headline = "The rand %s <b>%.2f%%</b> against the US dollar" % (
    "rose" if usd_move >= 0 else "fell", abs(usd_move))
if peer_move is not None:
    headline = headline + " and %s <b>%.2f%%</b> against EM peers on average" % (
        "rose" if peer_move >= 0 else "fell", abs(peer_move))
headline = headline + "."
if peer_move is not None:
    # peer_move is the rand's own move AGAINST the EM peers: near zero means
    # the rand moved with them (a global story); clearly negative means it lagged
    if abs(peer_move) < 0.5:
        headline = headline + " The rand moved with its EM peers: a mostly <b>global</b> move, not a South African one."
    elif peer_move < 0:
        headline = headline + " The rand <b>lagged</b> its EM peers: look for South African news."
    else:
        headline = headline + " The rand <b>beat</b> its EM peers: look for South African news."
if index_row is not None:
    value = index_row["index"]
    tone = "neutral"
    if value > 5:
        tone = "hawkish"
    if value < -5:
        tone = "dovish"
    headline = headline + " The SARB Hawkishness Index read <b>%s</b> (%s)." % (signed(value), tone)
st.markdown("<div class='headline'>%s</div>" % headline, unsafe_allow_html=True)

tab_markets, tab_index, tab_fair, tab_desk = st.tabs(
    ["Markets", "SARB Hawkishness Index", "Fair value", "Trading desk"])

# the two fair-value models (cached: they only change when the data does)
@st.cache_data(ttl=3600)
def run_fair_value_models():
    return fair_value.beer_model()


beer = run_fair_value_models()
spot_now = float(markets["USD/ZAR"].dropna().iloc[-1])
short_term = fair_value.short_term_model(markets)

MARKET_SOURCE = ("Source: Yahoo Finance, daily closes. Last updated %s."
                 % markets.index[-1].strftime("%d %b %Y"))

# =====================================================================
#                              MARKETS TAB
# =====================================================================
with tab_markets:
    usdzar_end = value_on_or_before(markets["USD/ZAR"], sunday)
    usdzar_chg = pct_change(markets["USD/ZAR"], previous_sunday, sunday)
    items = [["USD/ZAR", level(usdzar_end, "{:.3f}"),
              move_note(usdzar_chg, "rand weaker" if not is_missing(usdzar_chg) and usdzar_chg > 0
                        else "rand stronger")]]
    for name, pattern in [["Gold", "${:,.0f}"], ["Platinum", "${:,.0f}"], ["Brent oil", "${:.2f}"]]:
        if name in markets.columns:
            items.append([name, level(value_on_or_before(markets[name], sunday), pattern),
                          move_note(pct_change(markets[name], previous_sunday, sunday))])
    kpi_row(items)

    left, right = st.columns([1, 1], gap="large")

    # ------------------------------------------- the rand against each currency
    with left:
        best = moves[-1]
        worst = moves[0]
        chart_header(
            "The rand against each currency",
            "% change over the week. Right of zero = rand stronger. EM peers in blue.",
            [["vs USD", signed(usd_move, 2, "%"), ORANGE],
             ["vs EM peers (avg)", signed(peer_move, 2, "%"), BLUE],
             ["Best", "%s %s" % (best[0], signed(best[1], 2, "%")), None],
             ["Worst", "%s %s" % (worst[0], signed(worst[1], 2, "%")), None]],
            [["box", ORANGE, "US dollar", "the headline cross"],
             ["box", BLUE, "EM peers", "BRL, MXN, TRY, INR, IDR"],
             ["box", LIGHT_GREY, "Majors", ""]])
        names = []
        values = []
        colours = []
        for code, change in moves:
            names.append(code)
            values.append(change)
            if code == "USD":
                colours.append(ORANGE)
            elif code in EM_PEERS:
                colours.append(BLUE)
            else:
                colours.append(LIGHT_GREY)
        show(bar_chart(names, values, colours, "ZAR vs ", 400))
        source_line(MARKET_SOURCE)

    # ------------------------------------------- USD/ZAR over time
    with right:
        history = markets["USD/ZAR"].dropna()
        periods = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "5Y": 1830}
        period = st.session_state.get("usdzar_period") or "6M"
        window_start = history.index[-1] - pd.Timedelta(days=periods[period])
        window = history[history.index >= window_start]
        chart_header(
            "USD/ZAR",
            "Daily close. Higher = weaker rand. Shaded: the selected week.",
            [["Latest", "%.3f" % window.iloc[-1], ORANGE],
             ["%s high" % period, "%.3f" % window.max(), None],
             ["%s low" % period, "%.3f" % window.min(), None],
             ["%s change" % period, signed((window.iloc[-1] / window.iloc[0] - 1) * 100, 2, "%"), None]],
            [["line", ORANGE, "USD/ZAR", "rand per US dollar"]])
        st.segmented_control("Period", list(periods.keys()), default="6M",
                             label_visibility="collapsed", key="usdzar_period")
        fig = go.Figure(go.Scatter(
            x=window.index, y=window.values, mode="lines", line=dict(color=ORANGE, width=2),
            hovertemplate="%{y:.3f}<extra>USD/ZAR</extra>"))
        if pd.Timestamp(monday) >= window.index[0]:
            week_band(fig, pd.Timestamp(monday), pd.Timestamp(sunday) + pd.Timedelta(hours=23), "Selected week")
        end_badge(fig, window.index[-1], window.iloc[-1], "%.3f" % window.iloc[-1], ORANGE)
        house_layout(fig, 400, right_margin=80)
        padding = (window.max() - window.min()) * 0.08
        fig.update_yaxes(tickformat=".2f", range=[window.min() - padding, window.max() + padding])
        show(fig)
        source_line(MARKET_SOURCE)

    st.divider()
    left, right = st.columns([1, 1], gap="large")

    # ------------------------------------------- commodities
    with left:
        rows = []
        for name in COMMODITIES:
            if name in markets.columns:
                change = pct_change(markets[name], previous_sunday, sunday)
                if not is_missing(change):
                    rows.append([change, name])
        rows.sort()
        chart_header(
            "Commodities: the terms of trade and the fuel bill",
            "% over the week. Gold and platinum group metals are big exports (good for the rand); "
            "oil is the main import (bad for inflation).",
            [], [["box", ORANGE, "Gold", "the main export link"], ["box", LIGHT_GREY, "Others", ""]])
        names = []
        values = []
        colours = []
        for change, name in rows:
            names.append(name)
            values.append(change)
            colours.append(ORANGE if name == "Gold" else LIGHT_GREY)
        if len(rows) > 0:
            show(bar_chart(names, values, colours, "", 260))
        source_line(MARKET_SOURCE)

        rows = []
        for name in EQUITIES:
            if name in markets.columns:
                change = pct_change(markets[name], previous_sunday, sunday)
                if not is_missing(change):
                    rows.append([change, name])
        rows.sort()
        chart_header("Equities this week", "% over the week. JSE in local currency; MSCI ETFs in US dollars.",
                     [], [["box", ORANGE, "JSE Top 40", ""], ["box", LIGHT_GREY, "Others", ""]])
        names = []
        values = []
        colours = []
        for change, name in rows:
            names.append(SHORT_NAMES.get(name, name))
            values.append(change)
            colours.append(ORANGE if name == "JSE Top 40 (Satrix 40)" else LIGHT_GREY)
        if len(rows) > 0:
            show(bar_chart(names, values, colours, "", 240))
        source_line(MARKET_SOURCE)

    # ------------------------------------------- rand vs gold over a year
    with right:
        start = pd.Timestamp(sunday) - pd.Timedelta(days=365)
        rand = markets.loc[markets.index >= start, "ZAR/USD"].dropna()
        chart_header(
            "The rand and gold, last 12 months",
            "Both rebased to 100 a year ago. Rand line UP = stronger rand.",
            [["Rand, 12m", signed((rand.iloc[-1] / rand.iloc[0] - 1) * 100, 1, "%"), ORANGE]],
            [["line", ORANGE, "Rand", "US dollars per rand"],
             ["line", BLUE, "Gold", "US dollars per ounce"]])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rand.index, y=rand / rand.iloc[0] * 100, mode="lines",
                                 line=dict(color=ORANGE, width=2.2),
                                 hovertemplate="%{y:.1f}<extra>Rand</extra>"))
        if "Gold" in markets.columns:
            gold = markets.loc[markets.index >= start, "Gold"].dropna()
            fig.add_trace(go.Scatter(x=gold.index, y=gold / gold.iloc[0] * 100, mode="lines",
                                     line=dict(color=BLUE, width=1.8),
                                     hovertemplate="%{y:.1f}<extra>Gold</extra>"))
        fig.add_hline(y=100, line_color=GREY, line_width=1)
        house_layout(fig, 560, right_margin=20)
        show(fig)
        source_line(MARKET_SOURCE + " SA government bond yields are not on Yahoo: add from investing.com or SARB later.")

# =====================================================================
#                        SARB HAWKISHNESS INDEX TAB
# =====================================================================
INDEX_SOURCE = ("Source: Moneyweb, BusinessTech, Daily Maverick, SAnews, SARB's own feed and others. "
                "Each article scored by Mistral Medium against a written codebook; each story counted once.")

with tab_index:
    # ---- SARB's own voice: the repo rate and every MPC vote (always shown)
    left, right = st.columns([1, 1], gap="large")
    with left:
        recent = decisions[decisions["date"] >= pd.Timestamp("2025-01-01")]
        last = decisions.iloc[-1]
        chart_header(
            "SARB's own voice: the repo rate and the MPC vote",
            "Line: repo rate (left scale). Bars: how many MPC members voted to hike (up) or cut (down) "
            "at each meeting (right scale). A split vote is a signal in itself.",
            [["Repo rate", "%.2f%%" % last["repo_after"], ORANGE],
             ["Last vote", "%s, %s" % (last["date"].strftime("%d %b %Y"), str(last["note"]).split(".")[0]), None]],
            [["line", ORANGE, "Repo rate", "%"], ["box", DOWN, "Voted to hike", ""],
             ["box", BLUE, "Voted to cut", ""]])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        steps_x = []
        steps_y = []
        for _, row in recent.iterrows():
            steps_x.append(row["date"])
            steps_y.append(row["repo_after"])
        steps_x.append(pd.Timestamp(date.today()))
        steps_y.append(steps_y[-1])
        fig.add_trace(go.Scatter(x=steps_x, y=steps_y, mode="lines", line=dict(color=ORANGE, width=2.5, shape="hv"),
                                 hovertemplate="%{y:.2f}%<extra>Repo</extra>"), secondary_y=False)
        hike_votes = []
        cut_votes = []
        for _, row in recent.iterrows():
            hike_votes.append(0 if is_missing(row["vote_hike"]) else row["vote_hike"])
            cut_votes.append(0 if is_missing(row["vote_cut"]) else -row["vote_cut"])
        fig.add_trace(go.Bar(x=recent["date"], y=hike_votes, marker=dict(color=DOWN), width=12 * 86400000,
                             hovertemplate="%{y} voted to hike<extra></extra>"), secondary_y=True)
        fig.add_trace(go.Bar(x=recent["date"], y=cut_votes, marker=dict(color=BLUE), width=12 * 86400000,
                             hovertemplate="%{y} voted to cut<extra></extra>"), secondary_y=True)
        end_badge(fig, steps_x[-1], steps_y[-1], "%.2f%%" % steps_y[-1], ORANGE)
        house_layout(fig, 380, right_margin=70)
        fig.update_yaxes(ticksuffix="%", secondary_y=False, range=[5.5, 8.5])
        fig.update_yaxes(range=[-7, 7], showgrid=False, secondary_y=True, tickfont=dict(color=GREY),
                         tickvals=[-6, -4, -2, 0, 2, 4, 6], ticktext=["6", "4", "2", "0", "2", "4", "6"])
        show(fig)
        source_line("Source: SARB MPC statements (data/sarb_decisions.csv; add a row after each MPC). "
                    "Votes before 2026 not filled in yet.")

    with right:
        chart_header(
            "What the market prices for SARB",
            "Basis points of hikes priced in forward-rate agreements (FRAs), as reported in the news. "
            "Positive = hikes priced. Add a row to data/market_pricing.csv each week.",
            [["Latest entry", pricing.iloc[-1]["date"].strftime("%d %b %Y") if len(pricing) > 0 else "none", None]],
            [["box", ORANGE, "Next meeting", "bp"], ["box", LIGHT_GREY, "Next 12 months", "bp"]])
        if len(pricing) > 0:
            pricing_labels = []
            for day in pricing["date"]:
                pricing_labels.append(day.strftime("%d %b %y"))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=pricing_labels, y=pricing["bp_next_meeting"], marker=dict(color=ORANGE),
                                 name="Next meeting", hovertemplate="%{y:+.0f}bp<extra>Next meeting</extra>"))
            fig.add_trace(go.Bar(x=pricing_labels, y=pricing["bp_12m"], marker=dict(color=LIGHT_GREY),
                                 name="12 months", hovertemplate="%{y:+.0f}bp<extra>12 months</extra>"))
            zero_line(fig)
            house_layout(fig, 300)
            fig.update_yaxes(ticksuffix="bp")
            show(fig)
            with st.expander("The entries"):
                show_table(pricing, hide_index=True)
        source_line("Source: Bloomberg FRA pricing as quoted by BusinessTech and Daily Investor. "
                    "Free data has no live FRA curve; JIBAR FRAs are also moving to ZARONIA (SARB, Nov 2026).")

    st.divider()

    if index_weeks is None or len(index_weeks) == 0:
        st.info("No SARB index yet: data/weekly_index.csv is missing. It appears after the first "
                "daily run that collects and scores South African news (scoring/zar/).")
    else:
        if index_row is None:
            latest = index_weeks.iloc[-1]["week_end"]
            st.warning("No index reading for the week ending %s. The latest is the week ending %s: "
                       "pick it in the Week box above." % (sunday.strftime("%d %b"), latest.strftime("%d %b")))
        else:
            row = index_row
            partial = "" if bool(row["complete"]) else " · partial week"
            sarb_net = row["sarb_net"]
            if is_missing(sarb_net) or row["sarb_news"] == 0:
                sarb_text = "none"
                sarb_note = "no MPC decision, speech or SARB publication"
            else:
                sarb_text = signed(sarb_net)
                sarb_note = "a surprise decision ≈ 18"
            corrected_note = "needs hand labels"
            if not is_missing(row["ppi_low"]):
                corrected_note = "95%% range <b>%s</b> to <b>%s</b>" % (signed(row["ppi_low"]), signed(row["ppi_high"]))
            kpi_row([
                ["Index", signed(row["index"]),
                 "%d relevant articles%s" % (row["relevant_articles"], partial)],
                ["Corrected", signed(row["ppi_index"]), corrected_note],
                ["Pressure on SARB", signed(row["pressure_index"]), "all news except SARB's own words"],
                ["SARB's own signal", sarb_text, sarb_note],
            ])

        x_labels = []
        selected = None
        position = 0
        for week_end in index_weeks["week_end"]:
            x_labels.append(week_label(week_end))
            if week_end == sunday:
                selected = position
            position = position + 1
        last_point = len(x_labels) - 1
        latest_row = index_weeks.iloc[-1]

        def shade_selected(fig):
            if selected is not None:
                week_band(fig, selected - 0.5, selected + 0.5, "Selected")

        left, right = st.columns([1, 1], gap="large")

        with left:
            chart_header(
                "Is the news pushing SARB to hike or cut?",
                "+100 = every relevant story hawkish, −100 = every story dovish. "
                "Corrected = adjusted for the AI's measured bias against hand labels (once they exist).",
                [["Latest" + ("" if bool(latest_row["complete"]) else " (partial week)"),
                  signed(latest_row["index"]), ORANGE],
                 ["Corrected", signed(latest_row["ppi_index"]), BLUE],
                 ["4-week average", signed(latest_row["index_4wk_avg"]), None]],
                [["line", ORANGE, "Index", "AI scores"],
                 ["dash", BLUE, "Corrected", "with hand labels"],
                 ["box", LIGHT_GREY, "95% range", "of the corrected value"]])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["ppi_high"], mode="lines",
                                     line=dict(width=0), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["ppi_low"], mode="lines",
                                     line=dict(width=0), fill="tonexty", fillcolor=RANGE_FILL,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["ppi_index"], mode="lines",
                                     line=dict(color=BLUE, width=2, dash="dash"),
                                     hovertemplate="%{y:+.0f}<extra>Corrected</extra>"))
            fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["index"], mode="lines+markers",
                                     line=dict(color=ORANGE, width=2.5),
                                     marker=dict(size=7, color=ORANGE),
                                     hovertemplate="<b>%{y:+.0f}</b><extra>Index</extra>"))
            zero_line(fig)
            end_badge(fig, x_labels[last_point], latest_row["index"], signed(latest_row["index"]), ORANGE)
            fig.add_annotation(x=0, xref="paper", y=96, text="HAWKISH ↑", showarrow=False,
                               xanchor="left", font=dict(size=10, color=GREY))
            fig.add_annotation(x=0, xref="paper", y=-96, text="DOVISH ↓", showarrow=False,
                               xanchor="left", font=dict(size=10, color=GREY))
            shade_selected(fig)
            house_layout(fig, 430, right_margin=60)
            fig.update_yaxes(range=[-100, 100], tickformat="+d", dtick=25)
            show(fig)
            source_line(INDEX_SOURCE)

        with right:
            sarb_weeks = 0
            for value in index_weeks["sarb_news"]:
                if value > 0:
                    sarb_weeks = sarb_weeks + 1
            chart_header(
                "Pressure on SARB vs SARB's own words",
                "Line: the index from all news except SARB's own statements (left scale). "
                "Bars: the push from MPC decisions, speeches and SARB publications (right scale).",
                [["Pressure, latest", signed(latest_row["pressure_index"]), ORANGE],
                 ["Weeks with SARB news", "%d of %d" % (sarb_weeks, len(x_labels)), BLUE]],
                [["line", ORANGE, "Pressure on SARB", "−100 to +100"],
                 ["box", BLUE, "SARB's own signal", "surprise decision ≈ 18"]])
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            sarb_values = []
            for value in index_weeks["sarb_net"]:
                sarb_values.append(0 if is_missing(value) else value)
            fig.add_trace(go.Bar(x=x_labels, y=sarb_values, marker=dict(color=BLUE), width=0.32,
                                 opacity=0.85, hovertemplate="%{y:+.0f}<extra>SARB's own signal</extra>"),
                          secondary_y=True)
            fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["pressure_index"], mode="lines+markers",
                                     line=dict(color=ORANGE, width=2.5), marker=dict(size=7, color=ORANGE),
                                     hovertemplate="<b>%{y:+.0f}</b><extra>Pressure</extra>"),
                          secondary_y=False)
            end_badge(fig, x_labels[last_point], latest_row["pressure_index"],
                      signed(latest_row["pressure_index"]), ORANGE)
            zero_line(fig)
            shade_selected(fig)
            house_layout(fig, 430, right_margin=60)
            fig.update_yaxes(range=[-100, 100], tickformat="+d", dtick=25, secondary_y=False)
            fig.update_yaxes(range=[-24, 24], showgrid=False, secondary_y=True,
                             tickvals=[-18, -12, -6, 0, 6, 12, 18],
                             ticktext=["−18", "−12", "−6", "0", "+6", "+12", "+18"],
                             tickfont=dict(color=BLUE, size=11))
            show(fig)
            source_line(INDEX_SOURCE)

        st.divider()

        chosen = latest_row if index_row is None else index_row
        contributions = []
        for channel, colour in CHANNELS:
            column = "contrib: " + channel
            if column in index_weeks.columns:
                contributions.append([chosen[column], channel])
        contributions.sort()
        legend = []
        for channel, colour in CHANNELS:
            legend.append(["box", colour, channel, ""])
        legend.append(["box", "#FFFFFF; border:2px solid #262626", "Index", "sum of the bars"])
        politics = 0.0
        for value, channel in contributions:
            if channel == "Fiscal and politics":
                politics = value
        chart_header(
            "Which kinds of news moved it",
            "Index points by channel; they add up to the index. Inflation channels in orange, growth in "
            "blue, policy, politics and rates in grey.",
            [["Week ending", chosen["week_end"].strftime("%d %b"), None],
             ["Biggest hawkish push", "%s %s" % (contributions[-1][1], signed(contributions[-1][0])), None],
             ["Biggest dovish push", "%s %s" % (contributions[0][1], signed(contributions[0][0])), None],
             ["Politics and fiscal", signed(politics), None]],
            legend)
        fig = go.Figure()
        for channel, colour in CHANNELS:
            column = "contrib: " + channel
            if column in index_weeks.columns:
                fig.add_trace(go.Bar(x=x_labels, y=index_weeks[column], name=channel,
                                     marker=dict(color=colour, line=dict(width=0)),
                                     hovertemplate="%{y:+.1f}<extra>" + channel + "</extra>"))
        fig.add_trace(go.Scatter(x=x_labels, y=index_weeks["index"], mode="markers", name="Index",
                                 marker=dict(size=12, color="#FFFFFF", line=dict(width=2.5, color="#262626")),
                                 hovertemplate="<b>%{y:+.0f}</b><extra>Index</extra>"))
        fig.update_layout(barmode="relative")
        zero_line(fig)
        shade_selected(fig)
        house_layout(fig, 440)
        fig.update_xaxes(showspikes=False)
        fig.update_yaxes(tickformat="+d")
        show(fig)
        source_line(INDEX_SOURCE)

        st.divider()

        st.markdown("<div class='chart-title'>The week's biggest stories</div>", unsafe_allow_html=True)
        if index_row is None:
            st.markdown("<div class='subtitle'>Pick a week with an index reading.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='subtitle'>One article per story, ranked by how hard it pushed. "
                        "Push = channel weight × importance × direction (+ hawkish, − dovish).</div>",
                        unsafe_allow_html=True)
            week_articles = index_articles[index_articles["week_end"] == sunday].copy()
            week_articles["size"] = week_articles["push"].abs()
            week_articles = week_articles.sort_values("size", ascending=False)
            week_articles = week_articles.drop_duplicates(subset="group")
            week_articles = week_articles[week_articles["size"] > 0].head(10)
            rows = []
            for _, article in week_articles.iterrows():
                rows.append({"Push": article["push"], "Headline": article["headline"],
                             "Source": article["source"], "Channel": article["channel"],
                             "Why (AI)": article["ai_summary"], "Link": article["link"]})
            show_table(
                pd.DataFrame(rows), hide_index=True, height=400,
                column_config={
                    "Push": st.column_config.NumberColumn(format="%+.1f", width="small"),
                    "Headline": st.column_config.TextColumn(width="large"),
                    "Why (AI)": st.column_config.TextColumn(width="large"),
                    "Link": st.column_config.LinkColumn(display_text="open", width="small"),
                })
            source_line(INDEX_SOURCE)

    with st.expander("How the SARB index works"):
        st.markdown("""
1. **Collect.** Every article from South African business feeds (Moneyweb, BusinessTech, Daily Maverick,
   SAnews, and more once checked) plus **SARB's own publications feed** (MPC statements, speeches, reviews).
2. **Score.** Mistral Medium reads each article with a written codebook and SARB's latest MPC stance, and
   gives a **channel**, an **importance** (relevance × (impact + surprise), 0 to 18) and a **direction**
   (towards a hike or a cut).
3. **Combine.** Push = channel weight × importance × direction. Index = 100 × total push ÷ total weight,
   from −100 to +100. Each story counts once.
4. **Split.** *Pressure on SARB* = all news except SARB's own words. *SARB's own signal* = the push from
   MPC decisions, vote splits, speeches and SARB publications.

South Africa-specific rules: a **weaker rand is hawkish** (it raises fuel and import prices); the **monthly
fuel price adjustment** is always relevant; inflation is judged against the **3% target**; a hold with a
**split vote** towards hikes is hawkish; party politics counts only through fiscal risk and the rand.

| Channel | Covers | Weight |
|---|---|---|
| Imported inflation | Oil, fuel price adjustment, food, drought, the rand | 1.0 |
| Domestic inflation | CPI, core, wages, Eskom/municipal tariffs, expectations | 1.0 |
| SARB signals | MPC decisions and votes, speeches, previews | 1.0 |
| Growth and output gap | GDP, mining, manufacturing, Eskom, Transnet | 0.7 |
| Fiscal and politics | Budget, MTBPS, ratings, GNU, AGOA | 0.5 |
| Global rates and USD | The Fed, US data, the dollar, EM risk | 0.4 |
""")

# =====================================================================
#                              FAIR VALUE TAB
# =====================================================================
FAIR_SOURCE = ("Source: BIS real effective exchange rate, IMF commodity prices, OECD yields and US CPI via FRED; "
               "Yahoo Finance for gold, platinum and palladium. Ordinary least squares on monthly levels since 2005.")

with tab_fair:
    st.markdown("<div class='subtitle'>Two questions: is the rand cheap or expensive against its <b>fundamentals</b> "
                "(months to years), and against its <b>usual drivers</b> right now (weeks)? Neither is a timing "
                "tool on its own.</div>", unsafe_allow_html=True)

    # ------------------------------------------- layer 1: the BEER
    if beer is None:
        st.info("The medium-term model needs data/fundamentals_monthly.csv (run python3 fetch_data.py).")
    else:
        if beer["gap_now"] > 0:
            reading = "OVERVALUED"
        else:
            reading = "UNDERVALUED"
        left, right = st.columns([3, 2], gap="large")
        with left:
            chart_header(
                "Medium term: the trade-weighted rand vs its fundamentals",
                "Orange: the rand's real effective exchange rate (REER: against all trading partners, adjusted "
                "for inflation; UP = stronger rand). Blue: the level explained by the terms of trade, the SA-US "
                "yield gap, the current account and a long-run downward drift.",
                [["Rand vs fair", "%s (%s)" % (signed(beer["gap_now"], 1, "%"), reading.lower()),
                  ORANGE if beer["gap_now"] > 0 else BLUE],
                 ["In standard deviations", "%.1f" % beer["z_now"], None],
                 ["Fit (R²)", "%.2f" % beer["r_squared"], None],
                 ["Latest month", beer["last_month"].strftime("%b %Y"), None]],
                [["line", ORANGE, "REER", "actual"], ["dash", BLUE, "Fair REER", "model"]])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=beer["months"], y=beer["fair"], mode="lines",
                                     line=dict(color=BLUE, width=2, dash="dash"),
                                     hovertemplate="%{y:.1f}<extra>Fair REER</extra>"))
            fig.add_trace(go.Scatter(x=beer["months"], y=beer["actual"], mode="lines",
                                     line=dict(color=ORANGE, width=2.2),
                                     hovertemplate="%{y:.1f}<extra>REER</extra>"))
            end_badge(fig, beer["months"][-1], float(beer["actual"].iloc[-1]),
                      "%.1f" % float(beer["actual"].iloc[-1]), ORANGE)
            house_layout(fig, 380, right_margin=60)
            show(fig)
            source_line(FAIR_SOURCE)

        with right:
            gaps = beer["gap"]
            colours = []
            for value in gaps:
                colours.append(ORANGE if value > 0 else BLUE)
            chart_header(
                "Over- or undervalued, %",
                "Above zero: rand stronger than fundamentals justify (overvalued). Shaded: ±1 standard deviation.",
                [["Now", signed(beer["gap_now"], 1, "%"), ORANGE if beer["gap_now"] > 0 else BLUE],
                 ["1 sd", "±%.1f%%" % beer["gap_sd"], None]],
                [["box", ORANGE, "Overvalued", ""], ["box", BLUE, "Undervalued", ""]])
            fig = go.Figure(go.Bar(x=beer["months"], y=gaps, marker=dict(color=colours, line=dict(width=0)),
                                   hovertemplate="%{y:+.1f}%<extra></extra>"))
            fig.add_hrect(y0=-beer["gap_sd"], y1=beer["gap_sd"], fillcolor=RANGE_FILL, line_width=0, layer="below")
            zero_line(fig)
            house_layout(fig, 380)
            fig.update_yaxes(ticksuffix="%", tickformat="+.0f")
            show(fig)
            source_line("Gap = actual ÷ fitted − 1. Fitted on the whole period, so the gaps average zero.")

        left, right = st.columns([1, 1], gap="large")
        with left:
            names = []
            values = []
            colours = []
            for name, effect in sorted(beer["changes"], key=lambda row: row[1]):
                names.append(name)
                values.append(effect)
                colours.append(ORANGE if effect > 0 else BLUE)
            chart_header("What moved fair value over the past 12 months",
                         "% change in the fair REER caused by each fundamental. Above zero = pushed the rand's "
                         "fair value up (stronger).", [], [])
            show(bar_chart(names, values, colours, "", 240))
            source_line(FAIR_SOURCE)
        with right:
            fair_usdzar = fair_value.fair_usdzar_from_beer(beer, spot_now)
            chart_header("Reading the model",
                         "The estimated sensitivities, and what the gap means for USD/ZAR.",
                         [["Spot USD/ZAR", "%.2f" % spot_now, ORANGE],
                          ["Fair USD/ZAR (rough)", "%.2f" % fair_usdzar, BLUE]], [])
            rows = []
            for name, b, text in beer["sensitivities"]:
                rows.append({"Fundamental": name, "Effect": text})
            show_table(pd.DataFrame(rows), hide_index=True)
            note = ("Fair USD/ZAR assumes the whole REER gap closes through the rand against the dollar, with "
                    "inflation and other currencies unchanged: a translation for readability, not a target.")
            if not beer["uses_current_account"]:
                note = note + (" The current account is not in the model: run python3 fetch_data.py "
                               "to download its history.")
            source_line(note)

    st.divider()

    # ------------------------------------------- layer 2: short term
    left, right = st.columns([3, 2], gap="large")
    if short_term is None:
        st.info("The short-term model needs gold, platinum, palladium, Brent, the VIX and the US 10-year "
                "yield in data/markets.csv.")
    else:
        with left:
            if short_term["z_now"] > 1:
                reading = "rand cheap vs its drivers"
            elif short_term["z_now"] < -1:
                reading = "rand rich vs its drivers"
            else:
                reading = "rand close to where its drivers put it"
            chart_header(
                "Short term: USD/ZAR vs its weekly drivers",
                "Blue: where USD/ZAR 'should' be given export metal prices (gold, platinum, palladium), oil, the VIX "
                "and the US 10-year yield, over 2 years of weekly levels. No dollar index. Orange above blue = rand cheap.",
                [["USD/ZAR", "%.3f" % float(short_term["actual"].iloc[-1]), ORANGE],
                 ["Fair", "%.3f" % float(short_term["fair"].iloc[-1]), BLUE],
                 ["Gap", "%s (%.1f sd)" % (signed(short_term["gap_now"], 1, "%"), short_term["z_now"]), None],
                 ["Reading", reading, None]],
                [["line", ORANGE, "USD/ZAR", ""], ["dash", BLUE, "Fair value", "model"]])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=short_term["weeks"], y=short_term["fair"], mode="lines",
                                     line=dict(color=BLUE, width=2, dash="dash"),
                                     hovertemplate="%{y:.3f}<extra>Fair value</extra>"))
            fig.add_trace(go.Scatter(x=short_term["weeks"], y=short_term["actual"], mode="lines",
                                     line=dict(color=ORANGE, width=2),
                                     hovertemplate="%{y:.3f}<extra>USD/ZAR</extra>"))
            end_badge(fig, short_term["weeks"][-1], float(short_term["actual"].iloc[-1]),
                      "%.3f" % float(short_term["actual"].iloc[-1]), ORANGE)
            house_layout(fig, 360, right_margin=70)
            show(fig)
            source_line("R² %.2f. " % short_term["r_squared"] + MARKET_SOURCE)
        with right:
            names = []
            values = []
            colours = []
            for name, effect in sorted(short_term["changes"], key=lambda row: row[1]):
                names.append(name)
                values.append(effect)
                colours.append(DOWN if effect > 0 else UP)
            chart_header("What moved fair USD/ZAR in the past 4 weeks",
                         "% change in fair USD/ZAR from each driver. Above zero = pushed fair USD/ZAR up (rand "
                         "weaker).", [], [])
            show(bar_chart(names, values, colours, "", 300))
            source_line(MARKET_SOURCE)

    st.divider()

    # ------------------------------------------- risk-off performance
    rows = fair_value.risk_off_table(markets, EM_PEERS)
    if rows:
        labels_x = []
        rand_values = []
        peer_values = []
        counts = []
        for row in rows:
            labels_x.append(row["bucket"])
            rand_values.append(row["rand"])
            peer_values.append(row["peers"])
            counts.append(row["weeks"])
        worst = rows[-1]
        chart_header(
            "How the rand does when risk is off",
            "Average weekly move against the US dollar, in weeks grouped by how much the VIX (Wall Street's "
            "'fear gauge') changed. Above zero = currency stronger. Grey: the average of BRL, MXN, TRY, INR, IDR.",
            [["Rand when VIX jumps 5+", signed(worst["rand"], 2, "%"), ORANGE],
             ["EM peers", signed(worst["peers"], 2, "%"), None],
             ["Weeks", "%d" % worst["weeks"], None]],
            [["box", ORANGE, "Rand", ""], ["box", LIGHT_GREY, "EM peers", "average"]])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=labels_x, y=peer_values, name="EM peers", marker=dict(color=LIGHT_GREY),
                             customdata=counts,
                             hovertemplate="%{y:+.2f}%<extra>EM peers (%{customdata} weeks)</extra>"))
        fig.add_trace(go.Bar(x=labels_x, y=rand_values, name="Rand", marker=dict(color=ORANGE),
                             customdata=counts,
                             hovertemplate="%{y:+.2f}%<extra>Rand (%{customdata} weeks)</extra>"))
        zero_line(fig)
        house_layout(fig, 330)
        fig.update_xaxes(showspikes=False)
        fig.update_yaxes(ticksuffix="%", tickformat="+.1f")
        show(fig)
        source_line("Weekly closes, last 5 years. " + MARKET_SOURCE)

    with st.expander("How the fair-value models work"):
        st.markdown("""
**Medium term (BEER, the 'behavioural equilibrium exchange rate').** Each month since 2005, the rand's
real effective exchange rate (BIS) is regressed on:
1. the **terms of trade**: an export price basket (platinum, palladium, coal and iron ore, weighted by their 2025
   shares of SA exports) divided by the oil price (the main import), in real terms. One ratio, because metals and
   oil move together with the global commodity cycle. Gold is left out: SA's gold output has shrunk for decades,
   and the fit is better without it;
2. the **SA-US 10-year yield gap**. In SA a wider gap usually signals a higher risk premium (fiscal or political
   worry), so it tends to come with a WEAKER rand, not a stronger one;
3. the **current account** (% of GDP): OECD history via FRED to 2024, then data/current_account.csv;
4. a **time trend**: the rand's real value has drifted down by roughly 15% a decade for structural reasons
   (productivity, Eskom, governance) that the other drivers don't capture. Without it the model gets the wrong
   signs. A judgement call worth watching: reforms could flatten this drift.

The fitted line is the "fair" REER; the gap is over- or undervaluation. Using the trade-weighted REER instead of
USD/ZAR keeps the dollar's own swings out. Fitted over the whole period, so it explains the past well by design:
judge it by whether big gaps tend to close over the following year, not by R².

**Short term.** Two years of weekly USD/ZAR levels on the export-metals basket, Brent, the VIX (in logs) and the
US 10-year yield. It shows how stretched the rand is against what usually moves it.

**Risk-off.** No model: just the rand's average weekly move when the VIX rises or falls by different amounts,
next to EM peers.
""")

# =====================================================================
#                              TRADING DESK TAB
# =====================================================================
DESK_NOTE = ("Built from free data, so a few inputs are stand-ins: the repo rate for the rand's short rate "
             "(a desk would use 3m JIBAR/ZARONIA), the US 3-month T-bill for USD, and realised volatility "
             "where a desk would use option-implied volatility. For discussion, not investment advice.")

with tab_desk:
    spot_series = markets["USD/ZAR"].dropna()
    spot = float(spot_series.iloc[-1])
    as_of = spot_series.index[-1]
    zar_rate = repo_on(decisions, as_of)
    usd_rate = None
    if "US 3-month yield" in markets.columns:
        usd_rate = float(markets["US 3-month yield"].dropna().iloc[-1])
    if usd_rate is None:
        usd_rate = 4.0
    carry = zar_rate - usd_rate                       # % a year for long ZAR vs USD
    vol_1m = realised_vol(spot_series, 21)
    vol_3m = realised_vol(spot_series, 63)
    vol_1y = realised_vol(spot_series, 252)
    carry_to_vol = carry / vol_3m if vol_3m else None

    st.markdown("<div class='subtitle'>As of %s. %s</div>" % (as_of.strftime("%d %b %Y"), DESK_NOTE),
                unsafe_allow_html=True)
    kpi_row([
        ["Carry, long ZAR vs USD", signed(carry, 2, "%"),
         "repo <b>%.2f%%</b> − US 3m <b>%.2f%%</b>, a year" % (zar_rate, usd_rate)],
        ["Realised vol, 3m", level(vol_3m, "{:.1f}%"),
         "1m <b>%s</b> · 1y <b>%s</b>" % (level(vol_1m, "{:.1f}%"), level(vol_1y, "{:.1f}%"))],
        ["Carry-to-vol", level(carry_to_vol, "{:.2f}"),
         "carry ÷ 3m vol: above ~0.5 is attractive"],
        ["1-week range (1 sd)", "%.2f–%.2f" % (spot * (1 - vol_3m / 100 * math.sqrt(5 / TRADING_DAYS)),
                                           spot * (1 + vol_3m / 100 * math.sqrt(5 / TRADING_DAYS))) if vol_3m else "–",
         "USD/ZAR, about 2 weeks in 3 stay inside"],
    ])

    # ------------------------------------------- forwards, breakevens and the forecast cone
    left, right = st.columns([1, 1], gap="large")
    horizons = [["1M", 1 / 12.0], ["3M", 0.25], ["6M", 0.5], ["12M", 1.0]]
    forward_rows = []
    for name, years in horizons:
        # Covered interest parity: the forward is the spot adjusted for the two interest rates.
        forward = spot * (1 + zar_rate / 100 * years) / (1 + usd_rate / 100 * years)
        points = (forward - spot) * 10000
        sigma = vol_3m / 100 * math.sqrt(years) if vol_3m else None
        forward_rows.append({
            "Horizon": name,
            "Forward (CIP)": forward,
            "Forward points": points,
            "Weakening allowed": (forward / spot - 1) * 100,
            "1σ range low": spot * math.exp(-sigma) if sigma else None,
            "1σ range high": spot * math.exp(sigma) if sigma else None,
        })

    with left:
        chart_header(
            "Forecast cone: where USD/ZAR could be",
            "Orange: spot history. Blue dashed: the forward (what interest rates alone imply). "
            "Shaded: 1σ and 2σ ranges from 3-month realised volatility. "
            "Spot staying below the forward line = a long-rand carry trade makes money.",
            [["Spot", "%.3f" % spot, ORANGE],
             ["3M forward", "%.3f" % forward_rows[1]["Forward (CIP)"], BLUE],
             ["12M forward", "%.3f" % forward_rows[3]["Forward (CIP)"], None]],
            [["line", ORANGE, "Spot", ""], ["dash", BLUE, "Forward", "the carry breakeven"],
             ["box", LIGHT_GREY, "1σ / 2σ", "≈ 68% / 95% of outcomes"]])
        fig = go.Figure()
        past = spot_series[spot_series.index >= as_of - pd.Timedelta(days=365)]
        future_days = []
        forward_line = []
        low1 = []
        high1 = []
        low2 = []
        high2 = []
        for step in range(0, 53):
            years = step * 7 / 365.0
            future_days.append(as_of + pd.Timedelta(days=step * 7))
            forward_line.append(spot * (1 + zar_rate / 100 * years) / (1 + usd_rate / 100 * years))
            sigma = (vol_3m or 0) / 100 * math.sqrt(years)
            low1.append(spot * math.exp(-sigma))
            high1.append(spot * math.exp(sigma))
            low2.append(spot * math.exp(-2 * sigma))
            high2.append(spot * math.exp(2 * sigma))
        fig.add_trace(go.Scatter(x=future_days, y=high2, mode="lines", line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=future_days, y=low2, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(140,140,140,0.14)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=future_days, y=high1, mode="lines", line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=future_days, y=low1, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=RANGE_FILL, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=future_days, y=forward_line, mode="lines",
                                 line=dict(color=BLUE, width=2, dash="dash"),
                                 hovertemplate="%{y:.3f}<extra>Forward</extra>"))
        fig.add_trace(go.Scatter(x=past.index, y=past.values, mode="lines", line=dict(color=ORANGE, width=2),
                                 hovertemplate="%{y:.3f}<extra>USD/ZAR</extra>"))
        end_badge(fig, as_of, spot, "%.3f" % spot, ORANGE)
        house_layout(fig, 430, right_margin=70)
        fig.update_yaxes(tickformat=".2f")
        show(fig)
        source_line("Forward = spot × (1 + SA rate × t) ÷ (1 + US rate × t). " + MARKET_SOURCE)

    with right:
        chart_header("Forwards and carry breakevens",
                     "How far the rand can weaken before a long-rand position (bought through a forward) "
                     "loses money, against the 1σ range for that horizon.", [], [])
        show_table(
            pd.DataFrame(forward_rows), hide_index=True,
            column_config={
                "Forward (CIP)": st.column_config.NumberColumn(format="%.3f"),
                "Forward points": st.column_config.NumberColumn(format="%.0f"),
                "Weakening allowed": st.column_config.NumberColumn(format="%+.2f%%"),
                "1σ range low": st.column_config.NumberColumn(format="%.3f"),
                "1σ range high": st.column_config.NumberColumn(format="%.3f"),
            })
        source_line("If the 1σ range is much wider than the weakening allowed, the carry is small "
                    "compared with the risk.")

        # carry-to-vol through time
        repo_daily = repo_series(decisions, spot_series.index)
        if "US 3-month yield" in markets.columns:
            us_daily = markets["US 3-month yield"].reindex(spot_series.index).ffill()
            carry_daily = repo_daily - us_daily
            vol_daily = rolling_vol(spot_series, 63)
            ratio = (carry_daily / vol_daily).dropna()
            ratio = ratio[ratio.index >= as_of - pd.Timedelta(days=3 * 365)]
            if len(ratio) > 20:
                chart_header("Carry-to-vol over 3 years",
                             "Carry ÷ 3-month realised vol. Higher = more carry for each unit of risk.",
                             [["Now", "%.2f" % ratio.iloc[-1], ORANGE],
                              ["3y average", "%.2f" % ratio.mean(), None]],
                             [["line", ORANGE, "Carry-to-vol", ""]])
                fig = go.Figure(go.Scatter(x=ratio.index, y=ratio.values, mode="lines",
                                           line=dict(color=ORANGE, width=2),
                                           hovertemplate="%{y:.2f}<extra>Carry-to-vol</extra>"))
                fig.add_hline(y=float(ratio.mean()), line_color=GREY, line_dash="dot", line_width=1)
                end_badge(fig, ratio.index[-1], ratio.iloc[-1], "%.2f" % ratio.iloc[-1], ORANGE)
                house_layout(fig, 250, right_margin=60)
                show(fig)
                source_line(MARKET_SOURCE)

    st.divider()

    # ------------------------------------------- carry backtest
    left, right = st.columns([1, 1], gap="large")
    with left:
        if "US 3-month yield" in markets.columns:
            us_daily = markets["US 3-month yield"].reindex(spot_series.index).ffill()
            repo_daily = repo_series(decisions, spot_series.index)
            logs = np.log(spot_series)
            dates = list(spot_series.index)
            # Long ZAR / short USD, rolled daily:
            # return = rand's move (minus the USD/ZAR change) + one day of carry
            wealth = [100.0]
            spot_only = [100.0]
            for k in range(1, len(dates)):
                spot_part = -(logs.iloc[k] - logs.iloc[k - 1])
                days = (dates[k] - dates[k - 1]).days
                carry_part = 0.0
                if not is_missing(repo_daily.iloc[k - 1]) and not is_missing(us_daily.iloc[k - 1]):
                    carry_part = (repo_daily.iloc[k - 1] - us_daily.iloc[k - 1]) / 100 * days / 365.0
                wealth.append(wealth[-1] * math.exp(spot_part + carry_part))
                spot_only.append(spot_only[-1] * math.exp(spot_part))
            total_years = (dates[-1] - dates[0]).days / 365.0
            daily_returns = np.diff(np.log(wealth))
            annual_return = (wealth[-1] / 100) ** (1 / total_years) * 100 - 100 if total_years > 0 else 0
            annual_vol = float(np.std(daily_returns) * math.sqrt(TRADING_DAYS) * 100)
            sharpe = annual_return / annual_vol if annual_vol > 0 else float("nan")
            peak = wealth[0]
            worst_drawdown = 0.0
            for value in wealth:
                if value > peak:
                    peak = value
                drawdown = (value / peak - 1) * 100
                if drawdown < worst_drawdown:
                    worst_drawdown = drawdown
            chart_header(
                "The rand carry trade, last %d years" % round(total_years),
                "Long ZAR vs USD, rolled daily: the rand's move plus the interest gap earned. "
                "Grey: the rand's move alone. Rebased to 100.",
                [["Return a year", signed(annual_return, 1, "%"), ORANGE],
                 ["Volatility", "%.1f%%" % annual_vol, None],
                 ["Return ÷ risk", "%.2f" % sharpe, None],
                 ["Worst fall", "%.1f%%" % worst_drawdown, None]],
                [["line", ORANGE, "Carry trade", "spot + carry"], ["line", GREY, "Spot only", ""]])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates, y=spot_only, mode="lines", line=dict(color=GREY, width=1.6),
                                     hovertemplate="%{y:.1f}<extra>Spot only</extra>"))
            fig.add_trace(go.Scatter(x=dates, y=wealth, mode="lines", line=dict(color=ORANGE, width=2.2),
                                     hovertemplate="%{y:.1f}<extra>Carry trade</extra>"))
            end_badge(fig, dates[-1], wealth[-1], "%.0f" % wealth[-1], ORANGE)
            fig.add_hline(y=100, line_color=GREY, line_width=1)
            house_layout(fig, 360, right_margin=60)
            show(fig)
            source_line("No trading costs. Repo − US 3m bill as the carry. " + MARKET_SOURCE)

    # ------------------------------------------- what drives the rand (weekly regression)
    with right:
        driver_names = []
        for name in ["Gold", "Platinum", "Palladium", "VIX", "US 10-year yield", "Brent oil"]:
            if name in markets.columns:
                driver_names.append(name)
        weekly_rand = weekly(markets["USD/ZAR"])
        table = pd.DataFrame({"USD/ZAR": np.log(weekly_rand).diff() * 100})
        for name in driver_names:
            series = weekly(markets[name])
            if name in ["VIX", "US 10-year yield"]:
                table[name] = series.diff()            # points / percentage points
            else:
                table[name] = np.log(series).diff() * 100
        table = table.dropna()
        table = table[table.index >= table.index[-1] - pd.Timedelta(days=3 * 365)]
        if len(table) > 30:
            columns = []
            for name in driver_names:
                columns.append(table[name].values)
            coefficients, fitted, r_squared = least_squares(table["USD/ZAR"].values, columns)
            # share of each driver = its coefficient x its own standard deviation (a 1-sd move)
            effects = []
            for k in range(len(driver_names)):
                effects.append([coefficients[k + 1] * table[driver_names[k]].std(), driver_names[k]])
            effects.sort()
            chart_header(
                "What moves USD/ZAR week to week",
                "Effect on USD/ZAR (%) of a typical (1 standard deviation) weekly move in each driver, "
                "holding the others fixed. Above zero = that driver rising weakens the rand. 3 years of weeks.",
                [["Explained", "%.0f%% of weekly moves" % (r_squared * 100), ORANGE],
                 ["Weeks", "%d" % len(table), None]],
                [["box", ORANGE, "Biggest driver", ""], ["box", LIGHT_GREY, "Others", ""]])
            names = []
            values = []
            colours = []
            biggest = 0
            for value, name in effects:
                if abs(value) > biggest:
                    biggest = abs(value)
            for value, name in effects:
                names.append(name)
                values.append(value)
                colours.append(ORANGE if abs(value) == biggest else LIGHT_GREY)
            show(bar_chart(names, values, colours, "", 300))
            source_line("Weekly changes; ordinary least squares. " + MARKET_SOURCE)

    st.divider()

    # ------------------------------------------- fair value at a glance and EM carry basket
    left, right = st.columns([1, 1], gap="large")
    with left:
        chart_header("Fair value at a glance",
                     "From the Fair value tab. Over- or undervaluation of the rand, and what it means for USD/ZAR.",
                     [], [])
        glance = []
        if beer is not None:
            glance.append({"Model": "Medium term (REER vs fundamentals, monthly)",
                           "Rand vs fair": beer["gap_now"], "In sd": beer["z_now"],
                           "Fair USD/ZAR": fair_value.fair_usdzar_from_beer(beer, spot),
                           "As of": beer["last_month"].strftime("%b %Y")})
        if short_term is not None:
            glance.append({"Model": "Short term (USD/ZAR vs metals, oil, VIX, US 10y)",
                           "Rand vs fair": -short_term["gap_now"], "In sd": -short_term["z_now"],
                           "Fair USD/ZAR": float(short_term["fair"].iloc[-1]),
                           "As of": short_term["weeks"][-1].strftime("%d %b %Y")})
        if len(glance) > 0:
            show_table(pd.DataFrame(glance), hide_index=True,
                         column_config={
                             "Model": st.column_config.TextColumn(width="large"),
                             "Rand vs fair": st.column_config.NumberColumn(format="%+.1f%%"),
                             "In sd": st.column_config.NumberColumn(format="%+.1f"),
                             "Fair USD/ZAR": st.column_config.NumberColumn(format="%.2f"),
                         })
            source_line("Rand vs fair: + = rand OVERVALUED (stronger than fundamentals justify).")
        else:
            st.info("Fair value needs data/fundamentals_monthly.csv: run python3 fetch_data.py.")

    with right:
        us_policy = None
        for _, row in policy_rates.iterrows():
            if row["currency"] == "USD":
                us_policy = row["policy_rate"]
        basket = []
        for _, row in policy_rates.iterrows():
            code = row["currency"]
            if code == "USD" or is_missing(row["policy_rate"]) or us_policy is None:
                continue
            column = "USD/" + code
            if column not in markets.columns:
                continue
            vol = realised_vol(markets[column], 63)
            if vol is None or vol == 0:
                continue
            carry_k = row["policy_rate"] - us_policy
            basket.append({"Currency": code, "Carry vs USD": carry_k, "3m vol": vol,
                           "Carry-to-vol": carry_k / vol})
        chart_header(
            "EM carry: who pays best for the risk?",
            "Policy rate minus the Fed's, divided by 3-month realised vol. Illustrative basket weights "
            "∝ carry ÷ vol² (more weight to high carry, less to high risk), long-only. "
            "Fill in missing rates in data/policy_rates.csv.", [], [])
        if len(basket) > 0:
            total = 0.0
            for item in basket:
                score = max(item["Carry vs USD"], 0) / (item["3m vol"] ** 2)
                item["score"] = score
                total = total + score
            for item in basket:
                item["Weight"] = item["score"] / total * 100 if total > 0 else 0.0
                del item["score"]
            basket.sort(key=lambda item: item["Carry-to-vol"], reverse=True)
            show_table(
                pd.DataFrame(basket), hide_index=True,
                column_config={
                    "Carry vs USD": st.column_config.NumberColumn(format="%+.2f%%"),
                    "3m vol": st.column_config.NumberColumn(format="%.1f%%"),
                    "Carry-to-vol": st.column_config.NumberColumn(format="%.2f"),
                    "Weight": st.column_config.NumberColumn(format="%.0f%%"),
                })
        else:
            st.info("Add policy rates to data/policy_rates.csv to fill this table.")
        source_line("Policy rates: data/policy_rates.csv (central bank websites). Vol: " + MARKET_SOURCE)

    st.divider()

    # ------------------------------------------- signal checklist and trade ideas
    chart_header(
        "Signal checklist for a rand view",
        "Each signal votes +1 (supports a stronger rand), 0, or −1. The total is a starting point for "
        "a conversation on the desk, not a trading rule; none of this is backtested yet.", [], [])
    signals = []
    total_score = 0

    if carry_to_vol is not None:
        vote = 1 if carry_to_vol > 0.5 else (-1 if carry_to_vol < 0.2 else 0)
        signals.append(["Carry-to-vol", "%.2f" % carry_to_vol, vote,
                        "Above 0.5: paid well to hold the rand. Below 0.2: carry too small for the risk."])
        total_score = total_score + vote

    if beer is not None:
        # rand undervalued (gap below -1 sd) supports a stronger rand
        beer_vote = 1 if beer["z_now"] < -1 else (-1 if beer["z_now"] > 1 else 0)
        signals.append(["Fair value, medium term", "%s (%.1f sd)" % (signed(beer["gap_now"], 1, "%"), beer["z_now"]),
                        beer_vote, "REER vs terms of trade and yield gap. Undervalued by over 1 sd: room to "
                                   "recover over months (and vice versa). Slow: for direction, not timing."])
        total_score = total_score + beer_vote

    if short_term is not None:
        short_vote = 1 if short_term["z_now"] > 1 else (-1 if short_term["z_now"] < -1 else 0)
        signals.append(["Fair value, short term", "%s (%.1f sd)" % (signed(-short_term["gap_now"], 1, "%"),
                                                                    -short_term["z_now"]),
                        short_vote, "USD/ZAR vs export metals, oil, VIX and US yields. Rand over 1 sd cheap: "
                                    "room to bounce within weeks."])
        total_score = total_score + short_vote

    average_50 = spot_series.tail(50).mean()
    trend_vote = 1 if spot < average_50 else -1
    signals.append(["Trend", "spot %.3f vs 50-day avg %.3f" % (spot, average_50), trend_vote,
                    "USD/ZAR below its 50-day average = the rand is in an up-trend."])
    total_score = total_score + trend_vote

    if "VIX" in markets.columns:
        vix = float(markets["VIX"].dropna().iloc[-1])
        vix_vote = -1 if vix > 25 else (1 if vix < 16 else 0)
        signals.append(["Risk appetite (VIX)", "%.1f" % vix, vix_vote,
                        "Carry trades unwind when fear spikes; the rand is a classic EM risk proxy."])
        total_score = total_score + vix_vote

    if index_weeks is not None and len(index_weeks) > 0:
        pressure = index_weeks["pressure_index"].tail(4).mean()
        pressure_vote = 1 if pressure > 20 else (-1 if pressure < -20 else 0)
        signals.append(["News pressure on SARB (4 wk)", signed(pressure), pressure_vote,
                        "Hawkish pressure = more hikes likely = more carry. Careful: part of it can be the "
                        "rand's own weakness feeding back."])
        total_score = total_score + pressure_vote

    if len(decisions) > 0:
        last_vote = decisions.iloc[-1]
        lean = 0
        if not is_missing(last_vote["vote_hike"]) and last_vote["vote_hike"] > 0:
            lean = 1
        if not is_missing(last_vote["vote_cut"]) and last_vote["vote_cut"] > 0:
            lean = -1
        signals.append(["Last MPC vote", "%s hike / %s hold / %s cut" % (
            "–" if is_missing(last_vote["vote_hike"]) else int(last_vote["vote_hike"]),
            "–" if is_missing(last_vote["vote_hold"]) else int(last_vote["vote_hold"]),
            "–" if is_missing(last_vote["vote_cut"]) else int(last_vote["vote_cut"])), lean,
            "Dissent towards hikes keeps the rand's carry high."])
        total_score = total_score + lean

    rows = []
    for name, value, vote, why in signals:
        rows.append({"Signal": name, "Now": value,
                     "Vote": "▲ +1" if vote > 0 else ("▼ −1" if vote < 0 else "0"), "Why it matters": why})
    show_table(pd.DataFrame(rows), hide_index=True,
                 column_config={"Why it matters": st.column_config.TextColumn(width="large")})

    if total_score >= 2:
        view = "lean <b>long the rand</b>"
    elif total_score <= -2:
        view = "lean <b>short the rand</b>"
    else:
        view = "<b>no strong lean</b>"
    st.markdown("<div class='headline'>Total %s out of %d: %s.</div>" % (
        signed(total_score), len(signals), view), unsafe_allow_html=True)

    three_month = forward_rows[1]
    ideas = []
    ideas.append(
        "**Carry: long ZAR vs USD, 3 months (through a forward).** Earns about **%s a year** of interest gap. "
        "Breakeven USD/ZAR **%.3f** (the rand can weaken %.2f%%); the 3-month 1σ range is **%.2f–%.2f**. "
        "Worth it when carry-to-vol is high and the VIX is calm."
        % (signed(carry, 2, "%"), three_month["Forward (CIP)"], three_month["Weakening allowed"],
           three_month["1σ range low"] or 0, three_month["1σ range high"] or 0))
    if len(pricing) > 0 and index_weeks is not None and len(index_weeks) > 0:
        latest_pricing = pricing.iloc[-1]
        ideas.append(
            "**Front end: is SARB priced right?** The last recorded FRA pricing (%s) had **%s bp** for the next "
            "meeting. News pressure on SARB over 4 weeks is **%s**. If pressure is hawkish but little is "
            "priced, *paying* FRAs (betting on higher rates) is the expression; if pressure is dovish while "
            "hikes are priced, *receiving*. Update market_pricing.csv before reading this."
            % (latest_pricing["date"].strftime("%d %b"), signed(latest_pricing["bp_next_meeting"]),
               signed(index_weeks["pressure_index"].tail(4).mean())))
    if peer_move is not None:
        gap_vs_peers = usd_move - peer_move
        ideas.append(
            "**Relative value: rand vs EM peers.** This week the rand moved %s vs the dollar and %s vs the "
            "EM average (a gap of **%s**). A long-ZAR / short-EM-basket trade isolates South African news "
            "from global risk: it pays if SA-specific factors (SARB, fuel, fiscal) improve."
            % (signed(usd_move, 2, "%"), signed(peer_move, 2, "%"), signed(gap_vs_peers, 2, "%")))
    ideas.append(
        "**Hedge for the carry: options.** Instead of an outright forward, a long-rand position can be "
        "protected with a USD call / ZAR put (pays if the rand collapses). Implied vols and risk reversals "
        "are not in free data, so check the price on Bloomberg or with a bank before sizing.")
    st.markdown("<div class='chart-title'>Trade ideas to discuss</div>", unsafe_allow_html=True)
    for idea in ideas:
        st.markdown("- " + idea)
    source_line(DESK_NOTE)
