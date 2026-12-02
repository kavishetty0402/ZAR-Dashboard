# scoring: the SARB Hawkishness Index

A copy of the SGD pipeline (scoring/) with South African feeds, the SARB codebook and SA time.
Output goes to `data/` for the dashboard (app.py). Run every command from this folder.

| Step | Command | What it does |
|---|---|---|
| 1 | `python3 collect_news.py check` | Reads each feed once and prints article counts. Delete feeds that print ERROR or 0 |
| 2 | `python3 collect_news.py` | Adds new articles to `news_pool.csv` (GitHub runs this daily) |
| 3 | `python3 collect_news.py sample` | Once the pool has 200+ articles: 80 random articles to label by hand |
| 4 | `python3 score_articles.py test` | AI vs your 80 labels (aim: ~85%+ direction, no hawkish/dovish flips) |
| 4b | `python3 score_articles.py test holdout nocontext` | The same 30 hold-out articles WITHOUT the state of play: compare with `test holdout` (≈3 cents each) |
| 5a | `python3 score_articles.py estimate` | Free: how many articles are unscored and the rough cost, before you spend anything |
| 5 | `python3 score_articles.py pool` | Scores every new article, newest first (GitHub runs this daily) |
| 6 | `python3 build_index.py` then `python3 export_to_dashboard.py ..` | Weekly index into `data/` |

Differences from the SGD copy:
- `score_articles.py`: new codebook (repo rate, 3% target, vote splits, fuel prices, "a weaker rand is hawkish"),
  `SARB_STANCES` (one entry per MPC since Nov 2025), and the article's source is sent to the AI so items from
  SARB's own feed count as SARB's own words.
- `collect_news.py`: SA feeds plus SARB's publications feed (only monetary-policy items kept), and a `check` mode.
- Column names say `sarb_` where the SGD files say `mas_`.

Not copied (they live on your Mac): `train_filter.py`, `mistral_api_key.txt`. Copy both in here.
Train the filter only after 2-3 weeks of scored SA articles; until then every article goes to the AI.

What the AI is told with every article (check it, free): `python3 score_articles.py context 2026-11-24`
- SARB's stance from the latest MPC (`SARB_STANCES`, you check each one)
- A short "state of play" built only from `../data/cpi.csv`, `../data/market_pricing.csv` and `../data/markets.csv`,
  using rows dated on or before the article's date (no look-ahead)

After each MPC (next: 28 Jan 2027): paste the statement into a .txt file, run
`python3 draft_stance.py mpc_2027-01-28.txt 2027-01-28`, check the draft, then add an entry to `SARB_STANCES` in `score_articles.py` and a row to
`data/sarb_decisions.csv`.
