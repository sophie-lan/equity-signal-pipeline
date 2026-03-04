"""
A complete pipeline for building, evaluating, and backtesting a large
universe of stocks. I use this module to:

1) load and filter NASDAQ/NYSE tickers,
2) randomly sample a large universe,
3) download data → build features → train a single ML model (logistic regression),
4) select the top 10 tickers based on out-of-sample accuracy,
5) generate BackTrader-ready CSV files,
6) run backtests and rank the 10 stocks by Sharpe + Max Drawdown.

I intentionally keep the large-universe pipeline simple:
    - only one model (logreg),
    - one evaluation CSV,
    - one top-10 CSV,
    - one backtest/ranking output.
"""

import argparse
import logging
import os
import random
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import OUTPUT_DIR, FEATURE_LARGE, LOGREG_PRED_LARGE, RAW_LARGE, TICKERS
from data_pipeline import (
    download_all,
    build_features_all,
    run_all_models_for_universe,
    make_bt_ready,
    train_model_for_ticker,
    walk_forward_cv,
)
from backtest import (
    run_large_universe_top10_backtest,
    run_all_strategies,
    generate_small_universe_reports,
    run_portfolio_backtest,
    permutation_test_sharpe,
    generate_html_report,
)

logger = logging.getLogger(__name__)

# -------------------------------------------------------
# Config (paths not already in config.py)
# -------------------------------------------------------
FEATURE_DIR_LARGE = FEATURE_LARGE
PRED_DIR_LARGE = LOGREG_PRED_LARGE

# Flags to skip expensive steps when intermediate data already exists.
SKIP_DOWNLOAD = True
SKIP_FEATURES = True
SKIP_TRAIN = True


# -------------------------------------------------------
# 1. Load and filter NASDAQ/NYSE tickers
# -------------------------------------------------------
def load_and_filter_large_universe():
    """I load NASDAQ + NYSE tickers and apply basic filters:

        - LastSale is valid
        - price > 5
        - IPO year early enough (<= 2015)
        - exclude all special characters (only letters / digits)
    """
    nasd = pd.read_csv("data/tickers_nasd.csv")
    nyse = pd.read_csv("data/tickers_nyse.csv")

    def clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Remove invalid LastSale
        df = df[df["LastSale"].astype(str) != "n/a"]
        df["LastSale"] = df["LastSale"].astype(float)

        # Fill missing IPO year
        df["IPOyear"] = df["IPOyear"].fillna(1990).astype(int)

        # Keep only alphanumeric tickers (exclude all special characters)
        df = df[
            (df["LastSale"] > 5)
            & (df["IPOyear"] <= 2018)
            & (df["Symbol"].str.fullmatch(r"[A-Za-z0-9]+"))
        ]

        return df

    nasd_f = clean(nasd)
    nyse_f = clean(nyse)

    # Combine the final candidate list
    candidates = pd.concat([nasd_f["Symbol"], nyse_f["Symbol"]]).unique().tolist()
    return candidates


# -------------------------------------------------------
# 2. Sample a large universe (50–200 stocks)
# -------------------------------------------------------
def sample_large_universe(n: int = 150, save_path: str = "data/large_universe_sample.csv"):
    """I randomly sample N tickers from the filtered universe
    and save the list for reproducibility.
    """
    candidates = load_and_filter_large_universe()
    large_universe = random.sample(candidates, n)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticker": large_universe}).to_csv(save_path, index=False)
    logger.debug(f"[LARGE] Sampled {n} tickers and saved to {save_path}")
    return large_universe


def load_large_universe_sample(path: str = "data/large_universe_sample.csv"):
    """I reload the previously sampled large universe from disk."""
    df = pd.read_csv(path)
    return df["ticker"].tolist()


# -------------------------------------------------------
# 3. Train logreg on large universe and select Top10
# -------------------------------------------------------
# -------------------------------------------------------
# NEW: Directly use results from predictions/large/logreg to evaluate large universe
# -------------------------------------------------------
def evaluate_ticker_from_predictions(ticker: str, pred_path: Path) -> dict | None:
    """Compute OOS accuracy and precision for one ticker from saved prediction files.

    Loads true labels from ``data/features/large/{ticker}.csv`` and predicted
    labels from the supplied ``pred_path``, inner-joins on date, then computes
    classification metrics on the overlapping window.

    Args:
        ticker:    Ticker symbol (e.g. "AAPL").
        pred_path: Path to the ``*_logreg_predictions.csv`` file for this ticker.

    Returns:
        Dict with keys {ticker, n_test, accuracy, precision}, or None if either
        file is missing, columns are absent, or the date overlap is empty.
    """
    feat_path = FEATURE_DIR_LARGE / f"{ticker}.csv"

    if not feat_path.exists():
        logger.debug(f"[WARN] features file not found for {ticker}: {feat_path}")
        return None

    try:
        feat_df = pd.read_csv(feat_path)
        pred_df = pd.read_csv(pred_path)
    except Exception as e:
        logger.debug(f"[ERROR] reading CSV for {ticker}: {e}")
        return None

    if "date" not in feat_df.columns or "date" not in pred_df.columns:
        logger.debug(f"[WARN] Missing 'date' column for {ticker}")
        return None

    if "label" not in feat_df.columns:
        logger.debug(f"[WARN] Missing 'label' column in features for {ticker}")
        return None

    if "pred_label_logreg" not in pred_df.columns or "pred_proba_up_logreg" not in pred_df.columns:
        logger.debug(f"[WARN] Missing prediction columns for {ticker}")
        return None

    feat_df["date"] = pd.to_datetime(feat_df["date"])
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    feat_df = feat_df[["date", "label"]]
    pred_df = pred_df[["date", "pred_label_logreg", "pred_proba_up_logreg"]]

    merged = pd.merge(feat_df, pred_df, on="date", how="inner").dropna()

    if merged.empty:
        logger.debug(f"[WARN] No overlapping dates for {ticker}")
        return None

    y_true = merged["label"].astype(int)
    y_pred = merged["pred_label_logreg"].astype(int)

    from sklearn.metrics import accuracy_score, precision_score

    n_test = len(merged)
    acc = accuracy_score(y_true, y_pred)
    try:
        prec = precision_score(y_true, y_pred)
    except Exception:
        prec = 0.0

    return {
        "ticker": ticker,
        "n_test": n_test,
        "accuracy": acc,
        "precision": prec,
    }


def build_eval_from_ready_predictions(universe: str = "large") -> pd.DataFrame:
    """Build an evaluation DataFrame from pre-saved logreg prediction files.

    Iterates over every ``*_logreg_predictions.csv`` file in
    ``data/predictions/{universe}/logreg/``, merges with the corresponding
    feature file to recover true labels, and computes accuracy and precision.

    Skips tickers where the prediction file is missing, malformed, or produces
    an empty date overlap with the feature file.

    Args:
        universe: "large" (default) or "small".

    Returns:
        DataFrame sorted by (accuracy DESC, precision DESC) with columns:
        [ticker, n_test, accuracy, precision].

    Raises:
        RuntimeError: If no valid prediction files are found.
    """
    results = []

    logger.debug("\n=== Step 3 (NEW): Evaluating large universe from ready predictions ===")

    for file in os.listdir(PRED_DIR_LARGE):
        if not file.endswith("_logreg_predictions.csv"):
            continue

        pred_path = PRED_DIR_LARGE / file
        ticker = file.replace("_logreg_predictions.csv", "")

        res = evaluate_ticker_from_predictions(ticker, pred_path)
        if res is not None:
            results.append(res)

    if not results:
        raise RuntimeError("No valid prediction files found in predictions/large/logreg.")

    eval_df = pd.DataFrame(results)

    # Sort by accuracy / precision for readability (optional)
    eval_df = eval_df.sort_values(["accuracy", "precision"], ascending=[False, False])

    eval_path = Path("output/large_universe_eval_logreg.csv")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_path, index=False)
    logger.debug(f"[LARGE] Saved evaluation summary from predictions to {eval_path}")

    return eval_df

def train_logreg_for_large_universe(tickers, universe: str = "large") -> pd.DataFrame:
    """I train a single logistic regression model per ticker in the
    large universe and collect accuracy / precision in one DataFrame.

    The configuration is identical to the small-universe logreg setup.
    """
    results = []

    logger.debug("\n=== Step 3: Training logistic regression on large universe ===")

    for t in tickers:
        try:
            model = LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                class_weight="balanced",
            )
            res = train_model_for_ticker(
                ticker=t,
                model_name="logreg",
                model=model,
                scale=True,
                feature_cols=None,
                universe=universe,
            )
            results.append(res)
        except FileNotFoundError:
            # This happens when a ticker failed to download or build features.
            logger.debug(f"[SKIP] No feature file for {t} in large universe; skipping.")
        except Exception as e:
            logger.debug(f"[ERROR] {t} logreg: {e}")

    if not results:
        raise RuntimeError("No large-universe models were successfully trained.")

    eval_df = pd.DataFrame(results)

    # Save evaluation summary (one clean CSV for the whole large universe)
    eval_path = Path("output/large_universe_eval_logreg.csv")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_path, index=False)
    logger.debug(f"[LARGE] Saved evaluation summary to {eval_path}")

    return eval_df


def build_and_select_top10(eval_df: pd.DataFrame, universe: str) -> pd.DataFrame:
    """Filter and rank tickers by out-of-sample performance, returning the top 10.

    Filters applied (in order):
        1. Precision > 0  — ticker must generate at least one positive prediction.
        2. n_test >= 300  — enough test samples to trust the metric.
        3. Precision >= 0.40 — removes the worst models.

    Remaining tickers are sorted by accuracy (primary) then precision (tiebreaker).

    Args:
        eval_df: DataFrame with columns [ticker, n_test, accuracy, precision].
        universe: "small" or "large" — used for the output CSV filename.

    Returns:
        DataFrame of the top-10 tickers with their eval metrics.
    """
    logger.debug(f"   [SELECT] Selecting top 10 tickers based on OOS performance...")

    # ---- Simple but more stable filtering ----
    # 1) Require at least 300 test samples to avoid overfitted tickers with extreme acc/prec on small samples
    min_test_size: int = 300
    # 2) Set a loose precision threshold to only filter out very poor models
    min_precision: float = 0.40

    # Step 1: Clean missing values
    # Remove tickers that never generate a positive prediction
    df_clean = eval_df.copy()
    df_clean["nonzero_pred"] = df_clean["precision"] > 0  # precision > 0 means at least one positive prediction
    df_clean = df_clean[df_clean["nonzero_pred"]]

    # Step 2: Filter by n_test and precision
    df_filtered = df_clean[
        (df_clean["n_test"] >= min_test_size)
        & (df_clean["precision"] >= min_precision)
    ]

    if df_filtered.empty:
        logger.debug("[WARN] After applying filters, no tickers remain; falling back to using all tickers.")
        df_filtered = df_clean

    # Step 3: Sort primarily by accuracy; precision is only a tiebreaker
    top10 = df_filtered.sort_values(
        by=["accuracy", "precision"],
        ascending=[False, False],
    ).head(10)

    logger.debug("\n=== Top 10 tickers based on logreg accuracy (large universe, with basic filters) ===")
    logger.debug(str(top10))

    # Step 4: Save top10
    out_path = Path(f"output/{universe}_universe_top10_logreg.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top10.to_csv(out_path, index=False)
    logger.debug(f"[LARGE] Saved top-10 list to {out_path}")

    return top10



# -------------------------------------------------------
# 4. Generate BackTrader-ready CSV for top10
# -------------------------------------------------------
def build_bt_ready_for_top10(top10_df: pd.DataFrame, universe: str = "large"):
    """I generate BackTrader-ready CSV files for each of the top-10
    tickers using logistic regression predictions.
    """
    tickers = top10_df["ticker"].tolist()
    logger.debug("\n=== Step 4: Creating BackTrader-ready CSV for top10 (logreg) ===")
    make_bt_ready("logreg", tickers=tickers, universe=universe)
    logger.debug(f"[LARGE] BackTrader-ready files created for {universe} universe: {tickers}")


# -------------------------------------------------------
# 5. Backtest the top10 and rank results
# -------------------------------------------------------
def backtest_and_rank_top10(top10_path: str = "output/large_universe_top10_logreg.csv"):
    """I load the top-10 file, run backtests for all tickers using
    the large-universe backtest helper, and print the final ranked table."""
    logger.debug("\n=== Step 5: Backtesting Top10 (large universe, logreg) ===")
    ranked_df = run_large_universe_top10_backtest(top10_path)

    logger.debug("\n=== Final Ranking (Top10 Stocks, large universe) ===")
    logger.debug(str(ranked_df))

    return ranked_df


# -------------------------------------------------------
# 6. One-click pipeline
# -------------------------------------------------------
def run_large_universe_pipeline():
    """New large-universe workflow:

        Read predictions directly from predictions/large/logreg →
        Merge with features/large to compute metrics →
        Select top10 →
        Make BackTrader files →
        Backtest + rank.
    """
    logger.debug("\n================ LARGE UNIVERSE PIPELINE (FROM READY PREDICTIONS) START ================")

    universe = "large"

    # Step 3 (NEW): No longer train; directly build eval_df from ready predictions
    eval_df = build_eval_from_ready_predictions(universe=universe)

    # Step 4: Select top10 based on accuracy / precision filtering
    top10_df = build_and_select_top10(eval_df, universe=universe)

    # Step 5: Produce bt-ready files (using logreg + large universe)
    build_bt_ready_for_top10(top10_df, universe=universe)

    # Step 6: backtest top10 & rank
    final_rank = backtest_and_rank_top10(
        top10_path=f"output/{universe}_universe_top10_logreg.csv"
    )

    logger.debug("\n================ LARGE UNIVERSE PIPELINE COMPLETE ================\n")
    return final_rank


# -------------------------------------------------------
# Walk-forward CV for top-10 tickers
# -------------------------------------------------------
def run_wfcv_for_top10(top10_df: pd.DataFrame, universe: str = "large") -> pd.DataFrame:
    """Run walk-forward cross-validation on each of the top-10 tickers.

    Calls ``walk_forward_cv()`` with 5 folds and logistic regression for each
    ticker in ``top10_df``, concatenates results, and saves to
    ``output/large_universe_top10_wfcv.csv``.

    Args:
        top10_df: DataFrame with a ``ticker`` column (output of build_and_select_top10).
        universe: "small" or "large".

    Returns:
        Combined DataFrame of all per-fold results.
    """
    tickers = top10_df["ticker"].tolist()
    all_rows = []

    for ticker in tickers:
        try:
            df = walk_forward_cv(ticker, universe=universe, n_splits=5, model_name="logreg")
            all_rows.append(df)
        except Exception as e:
            logger.debug(f"[WFCV] Skipping {ticker}: {e}")

    if not all_rows:
        return pd.DataFrame()

    combined = pd.concat(all_rows, ignore_index=True)
    out_path = OUTPUT_DIR / "large_universe_top10_wfcv.csv"
    combined.to_csv(out_path, index=False)
    logger.debug(f"[WFCV] Saved walk-forward CV results to {out_path}")
    return combined


# -------------------------------------------------------
# Portfolio backtest + significance test for top-10
# -------------------------------------------------------
def run_portfolio_analysis(top10_df: pd.DataFrame, universe: str = "large") -> dict:
    """Run the equal-weight portfolio backtest and permutation Sharpe test.

    Steps:
        1. Run ``run_portfolio_backtest()`` across all top-10 tickers.
        2. Save aggregate metrics to ``output/large_universe_portfolio_result.csv``.
        3. Generate a QuantStats HTML report for the portfolio.
        4. Run ``permutation_test_sharpe()`` on the portfolio daily returns.
        5. Save the significance test result to ``output/portfolio_significance_test.csv``.

    Args:
        top10_df: DataFrame with a ``ticker`` column.
        universe: "small" or "large".

    Returns:
        Dict with keys ``portfolio`` (backtest metrics) and ``significance``
        (permutation test result).
    """
    tickers = top10_df["ticker"].tolist()

    # --- Portfolio backtest ---
    portfolio = run_portfolio_backtest(
        tickers=tickers, model="logreg", universe=universe,
        buy_threshold=0.51, sell_threshold=0.49,
    )

    # Save aggregate metrics (excluding the returns Series)
    metrics = {k: v for k, v in portfolio.items() if k != "returns"}
    metrics["tickers"] = ", ".join(portfolio["tickers"])
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "large_universe_portfolio_result.csv", index=False)
    logger.debug("[PORTFOLIO] Saved portfolio backtest result.")

    # Generate HTML report
    returns = portfolio["returns"]
    if not returns.empty:
        generate_html_report(
            ticker="EqualWeightPortfolio",
            model="logreg",
            strategy="EqualWeightMLPortfolioStrategy",
            returns=returns,
            universe=universe,
        )

    # --- Permutation Sharpe test ---
    sig = permutation_test_sharpe(returns, n_permutations=1000)
    pd.DataFrame([sig]).to_csv(OUTPUT_DIR / "portfolio_significance_test.csv", index=False)
    logger.debug(
        f"[SIG TEST] Sharpe={sig['observed_sharpe']:.4f}, "
        f"p={sig['p_value']:.3f}, significant={sig['significant']}"
        if sig["observed_sharpe"] is not None else "[SIG TEST] Insufficient data."
    )

    return {"portfolio": portfolio, "significance": sig}


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Trading Pipeline")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable verbose debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Make sure the main output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # ---------------------------------------------------
    # 1. SMALL-UNIVERSE PIPELINE
    # ---------------------------------------------------
    logger.debug("\n================ SMALL UNIVERSE PIPELINE START ================\n")

    # (Optional) One-time data / feature / training steps for the small universe.
    # I keep them here as reference but usually run them once and then comment out.
    #
    # Step 1: Download raw daily price data for small-universe tickers
    # download_all(TICKERS, universe="small")
    #
    # Step 2: Build ML features for each ticker in the small universe
    # build_features_all(TICKERS, universe="small")
    #
    # Step 3: Train and evaluate ML models (logreg / rf / gb) on the small universe
    # run_all_models_for_universe(
    #     tickers=TICKERS,
    #     run_xgb=False,
    #     universe="small",
    # )

    # Step 4 & 5: Run all (model, strategy) combos on the small universe
    # and save the aggregated results to output/all_strategy_results.csv
    df_all = run_all_strategies()
    logger.debug("\n[SMALL] Finished running all strategy backtests on the small universe.")
    logger.debug(df_all.head().to_string())

    # Step 6: Based on output/all_strategy_results.csv, generate 4 HTML reports
    # (2 strategies × top-2 (ticker, model) combos per strategy)
    generate_small_universe_reports()
    logger.debug("\n[SMALL] HTML reports for the small universe have been generated.\n")

    # ---------------------------------------------------
    # 2. LARGE-UNIVERSE PIPELINE
    # ---------------------------------------------------
    logger.debug("\n================ LARGE UNIVERSE PIPELINE START ================\n")

    # Run the large-universe pipeline:
    #   - read ready-made predictions
    #   - build evaluation metrics
    #   - pick Top-10 tickers
    #   - build BackTrader-ready CSVs
    #   - run backtests + ranking + HTML reports
    final_rank = run_large_universe_pipeline()

    logger.debug("\n[LARGE] Final ranked Top-10 list "
        "(also saved to output/large_universe_top10_ranked.csv):")
    logger.debug(final_rank.head().to_string())

    # ---------------------------------------------------
    # 3. WALK-FORWARD CV ON TOP-10
    # ---------------------------------------------------
    top10_df = pd.read_csv(OUTPUT_DIR / "large_universe_top10_logreg.csv")
    run_wfcv_for_top10(top10_df, universe="large")
    logger.debug("\n[WFCV] Walk-forward CV complete for top-10 tickers.\n")

    # ---------------------------------------------------
    # 4. PORTFOLIO BACKTEST + SIGNIFICANCE TEST
    # ---------------------------------------------------
    run_portfolio_analysis(top10_df, universe="large")
    logger.debug("\n[PORTFOLIO] Portfolio backtest and significance test complete.\n")

    logger.debug("\n================ ALL PIPELINES COMPLETE ================\n")