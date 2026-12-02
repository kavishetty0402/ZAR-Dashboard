# ZAR Weekly: South African rand dashboard and SARB Hawkishness Index

A separate test version of the SGD dashboard, for the rand. Once it works, it can become the second page
of the SGD dashboard.

| File / folder | What it is |
|---|---|
| `app.py` | The Streamlit dashboard: Markets, SARB Hawkishness Index, Fair value, Trading desk |
| `fair_value.py` | The two fair-value models (medium-term REER model, short-term weekly model) and the risk-off table. `python3 fair_value.py` prints the results |
| `style.py` | Colours, CSS and chart helpers (same design as the SGD dashboard) |
| `fetch_data.py` | Yahoo prices -> `data/markets.csv`; FRED + Yahoo monthly fundamentals -> `data/fundamentals_monthly.csv` |
| `data/` | Market data, the weekly index, and three small files you edit by hand (below) |
| `scoring/` | The news pipeline: collect -> score (Mistral) -> weekly index. See `scoring/README.md` |
| `.github/workflows/daily.yml` | Runs everything daily at 04:00 India time |

Files you edit by hand:
- `data/sarb_decisions.csv`: a row after each MPC (next: 28 Jan 2027)
- `data/policy_rates.csv`: EM policy rates for the carry table
- `data/market_pricing.csv`: FRA pricing of SARB from the news, weekly
- `data/current_account.csv` (optional): current account % of GDP, one row per quarter (`2026-06-30,-1.1`). The
  fair-value model adds it once there are 40+ quarters

Everything uses free data, so some desk inputs are stand-ins (repo rate for JIBAR/ZARONIA, realised vol for
implied vol). For discussion, not investment advice.
