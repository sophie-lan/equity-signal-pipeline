# ML-Driven Algorithmic Trading Pipeline

An end-to-end pipeline that trains machine learning models on historical stock price data, selects the strongest performers, and backtests trading strategies — producing QuantStats HTML performance reports.

---

## Architecture

```
Yahoo Finance
     │
     ▼
data_pipeline.py ──► Raw OHLCV CSVs (data/raw/)
     │
     ▼
Feature Engineering ──► Feature CSVs (data/features/)
     │                   ret_1d/5d/10d, MA5/10/20/60,
     │                   volatility, HL/OC range
     ▼
Model Training & Tuning
  • Logistic Regression  (grid search over C)
  • Random Forest        (grid search over depth, min_leaf)
  • Gradient Boosting    (grid search over lr, depth)
  Two-stage: hyperparameter search on val set → threshold tuning
     │
     ▼
Prediction CSVs (data/predictions/)
     │
     ▼
backtest.py ──► BackTrader Strategies
  • MLProbStrategy      – trade on model probability alone
  • MLProbTrendStrategy – model probability + MA10 > MA30 filter
     │
     ▼
QuantStats HTML Reports (output/reports/)
     │
     ▼
Ranked results CSVs (output/)
```

**Small universe** (8 stocks): all 3 models × 2 strategies, 4 HTML reports generated for the top combos.

**Large universe** (150 stocks sampled from NASDAQ/NYSE): logistic regression only, top-10 selected by OOS accuracy, 10 HTML reports generated.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running Tests

```bash
pytest tests/ -v
```

36 unit tests covering `add_features()`, `clean_df()`, and `train_test_split_time()` — no network or disk required.

---

## Running the Pipeline

```bash
# Full pipeline (small + large universe)
python main.py

# With verbose debug logging
python main.py --verbose
```

The pipeline expects intermediate data (raw prices, features, predictions) to already exist under `data/`. To regenerate from scratch, uncomment the relevant steps in `main.py`.

---

## Output Files

| File | Description |
|---|---|
| `output/model_eval_summary.csv` | Accuracy & precision for each (ticker, model) pair — small universe |
| `output/all_strategy_results.csv` | Backtest results for all (model, strategy) combos — small universe |
| `output/large_universe_eval_logreg.csv` | Logreg OOS accuracy for all 150 large-universe tickers |
| `output/large_universe_top10_logreg.csv` | Top-10 selected tickers |
| `output/large_universe_top10_ranked.csv` | Top-10 ranked by Sharpe ratio and max drawdown |
| `output/reports/small/` | 4 HTML QuantStats reports (small universe) |
| `output/reports/large/` | 10 individual + 1 portfolio HTML QuantStats reports (large universe) |
| `output/large_universe_top10_wfcv.csv` | Walk-forward CV results per fold for each top-10 ticker |
| `output/large_universe_portfolio_result.csv` | Equal-weight portfolio aggregate metrics |
| `output/portfolio_significance_test.csv` | Permutation test p-value for portfolio Sharpe ratio |

---

## Key Design Decisions

- **Time-based train/test split** (60/40) — no random shuffling to prevent data leakage.
- **Two-stage tuning**: grid search on a held-out validation slice, then probability threshold tuning.
- **Walk-forward cross-validation** (`walk_forward_cv()`) — 5-fold `TimeSeriesSplit` on each top-10 ticker, saved to `output/large_universe_top10_wfcv.csv`.
- **Equal-weight portfolio backtest** (`run_portfolio_backtest()`) — single BackTrader run with all top-10 tickers simultaneously, allocating 1/N of portfolio value per ticker.
- **Permutation test on Sharpe ratio** (`permutation_test_sharpe()`) — 1,000 shuffles to build a null distribution; p-value saved to `output/portfolio_significance_test.csv`.
- **Modular pipeline**: `config.py` → `data_pipeline.py` → `backtest.py` → `main.py`, each independently importable.
