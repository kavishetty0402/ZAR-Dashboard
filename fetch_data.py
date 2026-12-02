"""
fetch_data.py
Downloads daily closing prices from Yahoo Finance for everything the ZAR
dashboard shows and saves them in data/markets.csv (last 5 years: the carry
backtest and volatility history need a long run).

  python3 fetch_data.py

It also downloads the MONTHLY fundamentals for the fair-value model into
data/fundamentals_monthly.csv (FRED + Yahoo monthly metals, since 2000).

GitHub Actions runs this every day. A series that fails prints MISSING and
is skipped; the dashboard copes with missing columns.
"""

import os
import pandas as pd
import yfinance as yf

OUTPUT_FILE = "data/markets.csv"
TICKERS = [
    ["USD/ZAR", "ZAR=X"],
    ["USD/EUR", "EUR=X"],
    ["USD/GBP", "GBP=X"],
    ["USD/CNY", "CNY=X"],
    ["USD/JPY", "JPY=X"],
    # EM peers (the rand often trades as an EM "risk proxy")
    ["USD/BRL", "BRL=X"],
    ["USD/MXN", "MXN=X"],
    ["USD/TRY", "TRY=X"],
    ["USD/INR", "INR=X"],
    ["USD/IDR", "IDR=X"],
    ["Dollar index", "DX-Y.NYB"],
    ["VIX", "^VIX"],
    # Equities. Satrix 40 is an ETF that tracks the JSE Top 40 (the index
    # itself is not reliable on Yahoo). EZA = MSCI South Africa in dollars.
    ["JSE Top 40 (Satrix 40)", "STX40.JO"],
    ["MSCI South Africa (USD)", "EZA"],
    ["MSCI EM (USD)", "EEM"],
    ["S&P 500", "^GSPC"],
    # Rates (US Treasury yields, %). SA yields are not on Yahoo.
    ["US 3-month yield", "^IRX"],
    ["US 5-year yield", "^FVX"],
    ["US 10-year yield", "^TNX"],
    # Commodities: SA's terms of trade and its fuel bill
    ["Gold", "GC=F"],
    ["Platinum", "PL=F"],
    ["Palladium", "PA=F"],
    ["Brent oil", "BZ=F"],
]


def download(tickers, period, output_file):
    """Download closes for [name, Yahoo code] pairs and save one CSV.
    A ticker that fails is reported as MISSING and skipped (no crash)."""
    yahoo_codes = []
    for name, code in tickers:
        yahoo_codes.append(code)

    print("Downloading", len(yahoo_codes), "series from Yahoo Finance...")
    raw = yf.download(yahoo_codes, period=period, interval="1d",
                      auto_adjust=False, progress=False)
    closes = raw["Close"]

    # rename Yahoo codes to our names, one by one
    table = pd.DataFrame(index=closes.index)
    for name, code in tickers:
        if code in closes.columns:
            table[name] = closes[code]
            count = closes[code].notna().sum()
            print("  %-24s %5d days" % (name, count))
        else:
            print("  %-24s MISSING" % name)

    table.index = pd.to_datetime(table.index).date
    table.index.name = "date"
    table = table.dropna(how="all")

    folder = os.path.dirname(output_file)
    os.makedirs(folder, exist_ok=True)
    table.to_csv(output_file)
    print("Saved", output_file, "with", len(table), "days, last date", table.index[-1])
    print("")


# ------------------------------------------------------------------
# Monthly fundamentals for the fair-value model (fair_value.py)
# ------------------------------------------------------------------
FUNDAMENTALS_FILE = "data/fundamentals_monthly.csv"

# [our name, FRED code]. FRED needs no key for this download.
FRED_SERIES = [
    ["REER", "RBZABIS"],            # rand real effective exchange rate (BIS, 2020=100; up = stronger rand)
    ["NEER", "NBZABIS"],            # rand nominal effective exchange rate (BIS)
    ["Coal", "PCOALAUUSDM"],        # $/tonne (IMF)
    ["Iron ore", "PIORECRUSDM"],    # $/tonne (IMF)
    ["Brent", "POILBREUSDM"],       # $/barrel (IMF)
    ["SA 10y", "IRLTLT01ZAM156N"],  # % (OECD)
    ["US 10y", "GS10"],             # %
    ["US CPI", "CPIAUCSL"],         # to turn dollar prices into real prices
    # QUARTERLY: SA current account, % of GDP (OECD). Stored on the first month
    # of each quarter. FRED's copy stops in Q4 2024: later quarters go in
    # data/current_account.csv by hand (from SARB's current account releases).
    ["Current account", "ZAFB6BLTT02STSAQ"],
]

# [our name, Yahoo code]: precious metals are not in FRED's monthly set.
# Monthly AVERAGES of daily closes, like the IMF prices from FRED.
YAHOO_MONTHLY = [
    ["Gold", "GC=F"],
    ["Platinum", "PL=F"],
    ["Palladium", "PA=F"],
]


def fred_series(code):
    """One FRED series as a pandas Series (dates = first day of the month)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + code
    table = pd.read_csv(url)
    table.columns = ["date", "value"]
    table["date"] = pd.to_datetime(table["date"])
    table["value"] = pd.to_numeric(table["value"], errors="coerce")   # "." = missing
    return table.set_index("date")["value"]


def download_fundamentals():
    print("Downloading monthly fundamentals (FRED + Yahoo)...")
    # Collect every series first, then join them all at once, so no series
    # loses months that another series doesn't have yet.
    columns = {}
    for name, code in FRED_SERIES:
        try:
            series = fred_series(code)
            series = series[series.index >= "2000-01-01"]
            columns[name] = series
            print("  %-15s %4d values, last %s" % (name, series.notna().sum(),
                                                   series.dropna().index[-1].strftime("%b %Y")))
        except Exception as error:
            print("  %-15s MISSING (%s)" % (name, error))

    for name, code in YAHOO_MONTHLY:
        try:
            # daily closes averaged over each month: Yahoo's own monthly
            # series has empty months; daily data does not
            raw = yf.download(code, start="2000-01-01", interval="1d", auto_adjust=False, progress=False)
            closes = raw["Close"]
            if isinstance(closes, pd.DataFrame):
                closes = closes.iloc[:, 0]
            closes.index = pd.to_datetime(closes.index)
            closes = closes.resample("MS").mean()
            columns[name] = closes
            print("  %-15s %4d values" % (name, closes.notna().sum()))
        except Exception as error:
            print("  %-15s MISSING (%s)" % (name, error))

    if len(columns) == 0:
        print("Nothing downloaded: fundamentals file not changed.")
        return
    table = pd.concat(columns, axis=1).sort_index()
    table.index.name = "month"
    os.makedirs("data", exist_ok=True)
    table.to_csv(FUNDAMENTALS_FILE)
    print("Saved", FUNDAMENTALS_FILE, "with", len(table), "months")
    print("")


def main():
    # Each part separately: if one fails, the other still saves.
    try:
        download(TICKERS, "5y", OUTPUT_FILE)
    except Exception as error:
        print("Market download failed:", error)
    try:
        download_fundamentals()
    except Exception as error:
        print("Fundamentals download failed:", error)


main()
