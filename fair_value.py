"""
fair_value.py
Two models of where the rand "should" be, following Manan's comments
(use the trade-weighted rand, terms of trade and the balance of payments;
the VIX is about risk-off; the dollar index is noisy).

LAYER 1  Medium-term fair value (monthly)  -  a "BEER" model
         BEER = behavioural equilibrium exchange rate: the long-run link
         between the rand's REAL EFFECTIVE exchange rate (REER: the rand
         against all trading partners, adjusted for inflation) and the
         fundamentals that should drive it:
           - export commodity prices (gold, PGMs, coal, iron ore), in real terms
           - oil, the main import (in real terms)
             (exports up / oil down = better TERMS OF TRADE)
           - the SA-US 10-year yield gap (what foreign bond investors earn)
           - the current account (% of GDP), once data/current_account.csv
             has 40+ quarters
         The gap between the actual REER and the fitted one = over- or
         undervaluation. Changes slowly; for direction, not timing.

LAYER 2  Short-term fair value (weekly)
         USD/ZAR explained by the daily terms-of-trade basket (gold, platinum,
         palladium), Brent oil, the VIX and the US 10-year yield. No dollar
         index. Gap = how stretched the rand is vs those drivers right now.

Plus     Risk-off performance: how the rand moves in weeks when the VIX jumps.

Run on its own to print the results:   python3 fair_value.py
"""
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FUNDAMENTALS_FILE = os.path.join(HERE, "data", "fundamentals_monthly.csv")
CURRENT_ACCOUNT_FILE = os.path.join(HERE, "data", "current_account.csv")
MARKETS_FILE = os.path.join(HERE, "data", "markets.csv")

# Shares of South Africa's 2025 exports (% of all exports). Only the RATIOS
# matter: they set each commodity's weight in the export basket.
# Platinum's 10.2% covers the platinum group; split 60/40 platinum/palladium.
EXPORT_WEIGHTS_MONTHLY = [
    ["Platinum", 6.1],
    ["Palladium", 4.1],
    ["Gold", 7.9],
    ["Iron ore", 5.3],
    ["Coal", 4.8],
]
# Daily: coal and iron ore are not on Yahoo, so only the metals.
EXPORT_WEIGHTS_DAILY = [
    ["Platinum", 6.1],
    ["Palladium", 4.1],
    ["Gold", 7.9],
]

START_MONTH = "2005-01-01"      # fit the BEER on 20 years of months

# Terms of trade = export prices / import prices. We only have oil on the
# import side, and oil is a smaller share of SA's imports than these metals
# are of its exports, so oil gets a weight below 1:
#   log(terms of trade) = log(export basket) - OIL_WEIGHT x log(oil)
# Why combine them at all? Metals and oil rise and fall together with the
# global commodity cycle. Entered separately, the regression can't tell them
# apart and gives nonsense signs (exports ~0, oil positive). As one ratio,
# only their RELATIVE move counts, which is what terms of trade means.
OIL_WEIGHT = 0.5

# Gold in the terms of trade? Tested on 2005-2026 data (Dec 2026): with gold the
# terms-of-trade effect is +1.6% per 10%, without it +2.0% with a tighter fit.
# SA's gold OUTPUT has shrunk for decades, and gold's recent boom (central-bank
# buying) did little for SA's export earnings, so it is left out by default.
INCLUDE_GOLD = False

# A time trend: the rand's real value has drifted down for structural reasons
# (productivity, Eskom, governance) that commodity prices and yields don't
# capture. Without it the model blames the drift on everything else, gets the
# wrong signs, and calls the rand ~15% undervalued. With it: right signs.
USE_TREND = True


# ================================================================ helpers
def least_squares(y, columns):
    """y = a + b1*x1 + b2*x2 + ...  Returns (coefficients, fitted, R squared)."""
    X = np.column_stack([np.ones(len(y))] + columns)
    coefficients, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coefficients
    total = ((y - y.mean()) ** 2).sum()
    left_over = ((y - fitted) ** 2).sum()
    r_squared = 1 - left_over / total if total > 0 else float("nan")
    return coefficients, fitted, r_squared


def basket(table, weights):
    """Log of a weighted export-price basket: sum of weight x log(price),
    with the weights scaled to add up to 1. Rows missing any price are NaN."""
    total_weight = 0.0
    for name, weight in weights:
        total_weight = total_weight + weight
    result = pd.Series(0.0, index=table.index)
    for name, weight in weights:
        result = result + (weight / total_weight) * np.log(table[name])
    return result


def has_columns(table, names):
    for name in names:
        if name not in table.columns:
            return False
    return True


def remove_spikes(table):
    """Yahoo sometimes prints one bad day (e.g. USD/ZAR at 15.4 between two days
    near 18.9). A day is treated as bad if it is more than 4% away from BOTH
    neighbours and the neighbours agree with each other (within 2%). Bad days
    become empty and are filled from the day before. Yields and the VIX are
    left alone: they really can jump."""
    skip = ["VIX", "US 3-month yield", "US 5-year yield", "US 10-year yield"]
    for name in table.columns:
        if name in skip:
            continue
        series = table[name]
        values = series.values.copy()
        positions = []
        for k in range(len(values)):
            if not pd.isna(values[k]):
                positions.append(k)
        removed = 0
        for i in range(1, len(positions) - 1):
            before = values[positions[i - 1]]
            today = values[positions[i]]
            after = values[positions[i + 1]]
            if before <= 0 or today <= 0 or after <= 0:
                continue
            jump_in = abs(today / before - 1)
            jump_out = abs(after / today - 1)
            neighbours = abs(after / before - 1)
            if jump_in > 0.04 and jump_out > 0.04 and neighbours < 0.02:
                values[positions[i]] = np.nan
                removed = removed + 1
        if removed > 0:
            table[name] = values
    return table


# ================================================ LAYER 1: monthly BEER
def current_account_monthly(table, months):
    """Current account (% of GDP) for every month: each month gets its
    quarter's value. History from FRED (column 'Current account' in the
    fundamentals file, Q1 1960 to Q4 2024); later quarters, or corrections,
    from data/current_account.csv (that file wins where both have a value).
    Returns None if fewer than 40 quarters are available."""
    quarters = {}
    if "Current account" in table.columns:
        fred = table["Current account"].dropna()
        for day, value in fred.items():
            quarters[pd.Timestamp(day).to_period("Q")] = float(value)
    if os.path.exists(CURRENT_ACCOUNT_FILE):
        manual = pd.read_csv(CURRENT_ACCOUNT_FILE)
        for _, row in manual.iterrows():
            if pd.isna(row["ca_pct_gdp"]):
                continue
            quarters[pd.Timestamp(row["quarter_end"]).to_period("Q")] = float(row["ca_pct_gdp"])
    if len(quarters) < 40:
        return None
    values = []
    for month in months:
        values.append(quarters.get(pd.Timestamp(month).to_period("Q"), np.nan))
    # the latest months' quarter may not be published yet: carry the last
    # known quarter forward for up to 3 months
    return pd.Series(values, index=months).ffill(limit=3)


def beer_model(spec="tot", trend=None):
    """Fit the medium-term model. Returns a dictionary, or None if data missing.
    spec="tot": terms of trade as one ratio (used on the dashboard)
    spec="separate": export prices and oil as two drivers (for comparison)
    trend: True/False to force the time trend on or off (default USE_TREND)"""
    if trend is None:
        trend = USE_TREND
    if not os.path.exists(FUNDAMENTALS_FILE):
        return None
    table = pd.read_csv(FUNDAMENTALS_FILE, index_col="month", parse_dates=True).sort_index()
    needed = ["REER", "Brent", "US CPI", "SA 10y", "US 10y"]
    for name, weight in EXPORT_WEIGHTS_MONTHLY:
        needed.append(name)
    if not has_columns(table, needed):
        return None

    # carry DRIVERS forward for series published later than others, up to
    # 3 months (so nothing is invented for long). Never the REER itself:
    # its latest months stay empty until BIS publishes them.
    # Yahoo's monthly metal prices have empty months: fill a gap of up to 2
    # months by drawing a straight line between its neighbours
    for name in ["Gold", "Platinum", "Palladium"]:
        if name in table.columns:
            table[name] = table[name].interpolate(limit=2, limit_area="inside")
    for name in table.columns:
        if name not in ["REER", "NEER", "Current account"]:
            table[name] = table[name].ffill(limit=3)

    # real prices = dollar prices divided by the US price level
    deflator = table["US CPI"] / table["US CPI"].dropna().iloc[-1]
    real = pd.DataFrame(index=table.index)
    for name, weight in EXPORT_WEIGHTS_MONTHLY:
        real[name] = table[name] / deflator
    real["Brent"] = table["Brent"] / deflator

    frame = pd.DataFrame(index=table.index)
    frame["log REER"] = np.log(table["REER"])
    weights = []
    for name, weight in EXPORT_WEIGHTS_MONTHLY:
        if name == "Gold" and not INCLUDE_GOLD:
            continue
        weights.append([name, weight])
    export_basket = basket(real, weights)
    oil = np.log(real["Brent"])
    if spec == "separate":
        frame["Export prices"] = export_basket
        frame["Oil price"] = oil
        drivers = ["Export prices", "Oil price"]
    else:
        frame["Terms of trade"] = export_basket - OIL_WEIGHT * oil
        drivers = ["Terms of trade"]
    frame["Yield gap"] = table["SA 10y"] - table["US 10y"]
    drivers.append("Yield gap")

    ca_monthly = current_account_monthly(table, frame.index)
    if ca_monthly is not None:
        frame["Current account"] = ca_monthly
        drivers.append("Current account")

    if trend:
        # years since 2005, so the coefficient reads "per year"
        years = []
        for month in frame.index:
            years.append((month - pd.Timestamp(START_MONTH)).days / 365.25)
        frame["Trend"] = years
        drivers.append("Trend")

    frame = frame[frame.index >= START_MONTH]
    # the latest months may still miss the REER (it lags): keep them apart
    complete = frame.dropna()
    if len(complete) < 60:
        return None

    columns = []
    for name in drivers:
        columns.append(complete[name].values)
    coefficients, fitted, r_squared = least_squares(complete["log REER"].values, columns)

    fair = pd.Series(np.exp(fitted), index=complete.index)
    actual = np.exp(complete["log REER"])
    gap = (actual / fair - 1) * 100          # + = rand STRONGER than fair value (overvalued)
    gap_sd = float(gap.std())

    # contribution of each driver to the change in fair value over 12 months
    changes = []
    last = complete.iloc[-1]
    year_ago = complete.iloc[-13] if len(complete) > 13 else complete.iloc[0]
    for k in range(len(drivers)):
        name = drivers[k]
        effect = coefficients[k + 1] * (last[name] - year_ago[name]) * 100
        changes.append([name, float(effect)])

    # what the coefficients mean, in plain words
    sensitivities = []
    for k in range(len(drivers)):
        name = drivers[k]
        b = coefficients[k + 1]
        if name in ["Export prices", "Oil price", "Terms of trade"]:
            text = "10%% better %s -> fair REER %+.1f%%" % (name.lower(), (math.exp(b * math.log(1.1)) - 1) * 100)
            if name != "Terms of trade":
                text = text.replace("better", "higher")
        elif name == "Yield gap":
            text = "1 point wider SA-US yield gap -> fair REER %+.1f%%" % (b * 100)
        elif name == "Trend":
            text = "Structural drift: fair REER %+.1f%% per decade" % ((math.exp(b * 10) - 1) * 100)
        else:
            text = "1 point of GDP better current account -> fair REER %+.1f%%" % (b * 100)
        sensitivities.append([name, float(b), text])

    return {
        "months": complete.index,
        "actual": actual,
        "fair": fair,
        "gap": gap,
        "gap_now": float(gap.iloc[-1]),
        "z_now": float(gap.iloc[-1] / gap_sd) if gap_sd > 0 else 0.0,
        "gap_sd": gap_sd,
        "r_squared": float(r_squared),
        "last_month": complete.index[-1],
        "drivers": drivers,
        "changes": changes,
        "sensitivities": sensitivities,
        "uses_current_account": "Current account" in drivers,
        "uses_trend": "Trend" in drivers,
    }


def fair_usdzar_from_beer(beer, spot):
    """Turn the REER gap into a USD/ZAR level.
    If the rand is 10% overvalued on its REER, fair USD/ZAR is ~10% ABOVE spot
    (assuming the gap closes through the rand alone, with other currencies
    and inflation unchanged). A rough translation, for readability."""
    return spot * (1 + beer["gap_now"] / 100)


# ================================================ LAYER 2: weekly model
def short_term_model(markets, years=2):
    """USD/ZAR (weekly levels) on the terms-of-trade basket, oil, VIX and the
    US 10-year yield. Returns a dictionary or None."""
    needed = ["USD/ZAR", "Brent oil", "VIX", "US 10-year yield"]
    for name, weight in EXPORT_WEIGHTS_DAILY:
        needed.append(name)
    if not has_columns(markets, needed):
        return None

    weekly = markets[needed].resample("W-FRI").last().dropna()
    weekly = weekly[weekly.index >= weekly.index[-1] - pd.Timedelta(days=int(365 * years))]
    if len(weekly) < 40:
        return None

    frame = pd.DataFrame(index=weekly.index)
    frame["log USD/ZAR"] = np.log(weekly["USD/ZAR"])
    frame["Export metals"] = basket(weekly, EXPORT_WEIGHTS_DAILY)
    frame["Oil price"] = np.log(weekly["Brent oil"])
    frame["VIX"] = np.log(weekly["VIX"])
    frame["US 10y"] = weekly["US 10-year yield"]
    drivers = ["Export metals", "Oil price", "VIX", "US 10y"]

    columns = []
    for name in drivers:
        columns.append(frame[name].values)
    coefficients, fitted, r_squared = least_squares(frame["log USD/ZAR"].values, columns)

    fair = pd.Series(np.exp(fitted), index=frame.index)
    actual = weekly["USD/ZAR"]
    gap = (actual / fair - 1) * 100          # + = USD/ZAR above fair = rand CHEAP
    gap_sd = float(gap.std())

    # effect of each driver's move over the last 4 weeks on fair USD/ZAR (%)
    changes = []
    for k in range(len(drivers)):
        name = drivers[k]
        move = frame[name].iloc[-1] - frame[name].iloc[-5]
        changes.append([name, float(coefficients[k + 1] * move * 100)])

    return {
        "weeks": frame.index,
        "actual": actual,
        "fair": fair,
        "gap": gap,
        "gap_now": float(gap.iloc[-1]),
        "z_now": float(gap.iloc[-1] / gap_sd) if gap_sd > 0 else 0.0,
        "r_squared": float(r_squared),
        "changes": changes,
    }


# ================================================ risk-off performance
VIX_BUCKETS = [
    ["VIX fell 2+", -1000, -2],
    ["VIX -2 to 0", -2, 0],
    ["VIX 0 to +2", 0, 2],
    ["VIX +2 to +5", 2, 5],
    ["VIX up 5+", 5, 1000],
]


def risk_off_table(markets, peers):
    """Average weekly % move of the rand (vs USD) and of EM peers in weeks
    grouped by how much the VIX moved. + = currency STRONGER."""
    if "VIX" not in markets.columns or "USD/ZAR" not in markets.columns:
        return None
    weekly = markets.resample("W-FRI").last()
    vix_change = weekly["VIX"].diff()
    rand = -np.log(weekly["USD/ZAR"]).diff() * 100
    peer_moves = []
    for code in peers:
        column = "USD/" + code
        if column in weekly.columns:
            peer_moves.append(-np.log(weekly[column]).diff() * 100)

    rows = []
    for label, low, high in VIX_BUCKETS:
        rand_total = 0.0
        peer_total = 0.0
        count = 0
        for k in range(len(weekly)):
            change = vix_change.iloc[k]
            if pd.isna(change) or pd.isna(rand.iloc[k]):
                continue
            if change >= low and change < high:
                count = count + 1
                rand_total = rand_total + rand.iloc[k]
                peer_sum = 0.0
                peer_count = 0
                for series in peer_moves:
                    if not pd.isna(series.iloc[k]):
                        peer_sum = peer_sum + series.iloc[k]
                        peer_count = peer_count + 1
                if peer_count > 0:
                    peer_total = peer_total + peer_sum / peer_count
        if count > 0:
            rows.append({"bucket": label, "weeks": count,
                         "rand": rand_total / count, "peers": peer_total / count})
    return rows


# ================================================ run on its own
if __name__ == "__main__":
    versions = [["separate", False, "export prices and oil separately, no trend (first version)"],
                ["tot", False, "terms of trade, no trend (second version)"],
                ["tot", True, "terms of trade + time trend (used on the dashboard)"]]
    for spec, trend, label in versions:
        beer = beer_model(spec, trend)
        if beer is None:
            print("Layer 1: not enough data (run python3 fetch_data.py first)")
            continue
        print("")
        print("=== " + label + " ===")
        print("LAYER 1  BEER on the REER, %d months to %s, R squared %.2f"
              % (len(beer["months"]), beer["last_month"].strftime("%b %Y"), beer["r_squared"]))
        print("  Rand vs fair value: %+.1f%% (%.1f sd)  (+ = overvalued)" % (beer["gap_now"], beer["z_now"]))
        for name, b, text in beer["sensitivities"]:
            print("   ", text)
        print("  Current account used:", beer["uses_current_account"])
    print("")
    print("Check: terms of trade and current account should be POSITIVE (better")
    print("fundamentals = stronger fair rand). The yield gap can be negative: in SA")
    print("a wider gap usually means a higher risk premium, not more attractive carry.")
    if os.path.exists(MARKETS_FILE):
        markets = pd.read_csv(MARKETS_FILE, index_col="date", parse_dates=True).sort_index()
        markets = remove_spikes(markets).ffill()
        short = short_term_model(markets)
        if short is not None:
            print("LAYER 2  weekly, R squared %.2f; USD/ZAR %.3f vs fair %.3f (%+.1f%%, %.1f sd; + = rand cheap)"
                  % (short["r_squared"], short["actual"].iloc[-1], short["fair"].iloc[-1],
                     short["gap_now"], short["z_now"]))
        rows = risk_off_table(markets, ["BRL", "MXN", "TRY", "INR", "IDR"])
        if rows:
            print("RISK-OFF  average weekly move (+ = stronger)")
            for row in rows:
                print("  %-14s %3d weeks  rand %+.2f%%  EM peers %+.2f%%"
                      % (row["bucket"], row["weeks"], row["rand"], row["peers"]))
