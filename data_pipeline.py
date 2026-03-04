import logging

import yfinance as yf
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from config import (
    TICKERS, START, END, FEATURE_COLS,
    DATA_DIR,
    RAW_SMALL, RAW_LARGE,
    FEATURE_SMALL, FEATURE_LARGE,
    PRED_SMALL, PRED_LARGE,
    LOGREG_PRED_SMALL, RF_PRED_SMALL, GB_PRED_SMALL,
    LOGREG_PRED_LARGE,
    BT_READY_SMALL, BT_READY_LARGE,
    BT_READY_SMALL_LOGREG, BT_READY_SMALL_RF, BT_READY_SMALL_GB,
    BT_READY_LARGE_LOGREG,
)

logger = logging.getLogger(__name__)

# -------------------------
# Backward-compatible aliases
# -------------------------
RAW_DIR     = RAW_SMALL
FEATURE_DIR = FEATURE_SMALL
PRED_DIR    = PRED_SMALL
BT_DIR      = BT_READY_SMALL

for d in [
    RAW_SMALL, RAW_LARGE,
    FEATURE_SMALL, FEATURE_LARGE,

    # small universe predictions
    LOGREG_PRED_SMALL, RF_PRED_SMALL, GB_PRED_SMALL,

    # large universe predictions (logreg only)
    LOGREG_PRED_LARGE,

    # small universe bt_ready
    BT_READY_SMALL_LOGREG, BT_READY_SMALL_RF, BT_READY_SMALL_GB,

    # large universe bt_ready (logreg only)
    BT_READY_LARGE_LOGREG,
]:
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------
# Download & preprocessing
# ----------------------------------------------------
def download_prices(ticker: str) -> pd.DataFrame:
    """I download daily OHLCV data from Yahoo Finance using yfinance."""
    df = yf.download(ticker, start=START, end=END)
    df = df.reset_index()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower().replace(" ", "_") for c in df.columns]
    else:
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    df = df[["date", "open", "high", "low", "close", "volume"]]
    return df


def download_all(tickers=None, universe="small"):
    """
    I download price data for a list of tickers and save them to:
        data/raw/{small,large}/TICKER.csv
    """
    if tickers is None:
        tickers = TICKERS
    raw_dir = RAW_SMALL if universe == "small" else RAW_LARGE

    for t in tickers:
        try:
            df = download_prices(t)
            if df is None or df.empty:
                logger.debug(f"[SKIP] {t} has no price data (possibly delisted).")
                continue
            out_path = raw_dir / f"{t}.csv"
            df.to_csv(out_path, index=False)
            logger.debug(f"[RAW] {t} saved to {out_path}")
        except Exception as e:
            logger.debug(f"[ERROR] download {t}: {e}")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """I apply basic cleaning: sort by date, fill missing values, drop NaN rows."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df[["open", "high", "low", "close", "volume"]] = (
        df[["open", "high", "low", "close", "volume"]].ffill().bfill()
    )
    df["volume"] = df["volume"].fillna(0)
    df = df.dropna().reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    I add:
        - binary label: next-day return > 0 ?,
        - lagged returns,
        - moving averages,
        - volatility features,
        - price ranges.
    """
    df = df.copy()
    # ----------------------------------------------------
    # 1. Target Variable / Label Creation (Required for training)
    # ----------------------------------------------------
    # 'label' is 1 if the next day's close price is higher than today's close, 0 otherwise.
    # Note: df['close'].shift(-1) is the next day's close price (lookahead required for label).
    df["return_1d_fwd"] = df["close"].shift(-1) / df["close"] - 1
    df["label"] = (df["return_1d_fwd"] > 0).astype(int)

    # ----------------------------------------------------
    # 2. Momentum / Lagged Returns (ret_1d, ret_5d, ret_10d)
    # ----------------------------------------------------
    df["ret_1d"] = df["close"].pct_change()
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_10d"] = df["close"].pct_change(10)

    # ----------------------------------------------------
    # 3. Trend Indicators (Moving Averages: ma5, ma10, ma20, ma60)
    # ----------------------------------------------------
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(50).mean()

    # ----------------------------------------------------
    # 4. Volatility Features (vol5, vol10, vol20)
    # ----------------------------------------------------
    # Rolling standard deviation of daily returns
    df["vol5"] = df["ret_1d"].rolling(5).std()
    df["vol10"] = df["ret_1d"].rolling(10).std()
    df["vol20"] = df["ret_1d"].rolling(20).std()

    # ----------------------------------------------------
    # 5. Price Range Features (hl_range, oc_range)
    # ----------------------------------------------------
    # High-Low Range normalized by Close price (Intraday volatility)
    df["hl_range"] = (df["high"] - df["low"]) / df["close"]
    # Open-Close Range normalized by Close price (Daily directional pressure)
    df["oc_range"] = (df["open"] - df["close"]) / df["close"]

    df = df.dropna().reset_index(drop=True)
    return df


def build_features_for_ticker(ticker: str, universe="small"):
    """
    For one ticker, I go from:
        raw csv → clean data → engineered features → save one csv.
    """
    raw_dir = RAW_SMALL if universe == "small" else RAW_LARGE
    feat_dir = FEATURE_SMALL if universe == "small" else FEATURE_LARGE
    raw_path = raw_dir / f"{ticker}.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found for {ticker}: {raw_path}")

    df = pd.read_csv(raw_path)
    df = clean_df(df)
    df = add_features(df)

    feat_dir.mkdir(parents=True, exist_ok=True)

    out_path = feat_dir / f"{ticker}.csv"
    df.to_csv(out_path, index=False)
    logger.debug(f"[FEATURES] {ticker} features saved to {out_path}")


def build_features_all(tickers=None, universe="small"):
    """I build feature files for all tickers in a given universe."""
    if tickers is None:
        tickers = TICKERS
    for t in tickers:
        try:
            build_features_for_ticker(t, universe=universe)
        except Exception as e:
            logger.debug(f"[ERROR] features {t}: {e}")


# ----------------------------------------------------
# Train / test split
# ----------------------------------------------------
def load_feature_df(ticker: str, universe="small") -> pd.DataFrame:
    """I load the feature csv for one ticker and sort it by date."""
    feat_dir = FEATURE_SMALL if universe == "small" else FEATURE_LARGE
    path = feat_dir / f"{ticker}.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def train_test_split_time(
    df: pd.DataFrame,
    feature_cols,
    label_col: str = "label",
    train_ratio: float = 0.6,
):
    """
    I create a simple time-based train/test split using train_ratio.
    """
    n = len(df)
    n_train = int(n * train_ratio)
    train = df.iloc[:n_train].copy()
    test = df.iloc[n_train:].copy()

    X_train = train[feature_cols].values
    y_train = train[label_col].values
    X_test = test[feature_cols].values
    y_test = test[label_col].values

    return train, test, X_train, y_train, X_test, y_test


# ----------------------------------------------------
# Walk-forward cross-validation
# ----------------------------------------------------

_WFCV_MODELS = {
    "logreg": LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                 max_iter=1000, class_weight=None),
    "rf":     RandomForestClassifier(n_estimators=100, max_depth=5,
                                     min_samples_leaf=10, n_jobs=-1,
                                     random_state=42),
    "gb":     GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                          max_depth=3, random_state=42),
}


def walk_forward_cv(
    ticker: str,
    universe: str = "small",
    n_splits: int = 5,
    model_name: str = "logreg",
) -> pd.DataFrame:
    """Run walk-forward cross-validation for one ticker.

    Uses sklearn ``TimeSeriesSplit`` so each fold trains on all data up to a
    cutoff point and tests on the next contiguous window — no data leakage.
    Feature scaling (StandardScaler) is fit only on the training portion of
    each fold.

    Args:
        ticker:     Ticker symbol (e.g. "TSLA").
        universe:   "small" or "large".
        n_splits:   Number of CV folds (default 5).
        model_name: "logreg", "rf", or "gb".

    Returns:
        DataFrame with columns [ticker, model, fold, n_train, n_test,
        accuracy, precision]. The last two rows hold fold means and stds.
    """
    df = load_feature_df(ticker, universe=universe)
    X = df[FEATURE_COLS].values
    y = df["label"].values

    base_model = _WFCV_MODELS.get(model_name)
    if base_model is None:
        raise ValueError(f"model_name must be one of {list(_WFCV_MODELS)}; got '{model_name}'")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        model = clone(base_model)
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)

        rows.append({
            "ticker":    ticker,
            "model":     model_name,
            "fold":      fold_idx,
            "n_train":   len(train_idx),
            "n_test":    len(test_idx),
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
        })

    results = pd.DataFrame(rows)

    # Append summary rows (mean and std across folds)
    for stat, fn in [("mean", "mean"), ("std", "std")]:
        agg = results[["accuracy", "precision"]].agg(fn)
        results = pd.concat([results, pd.DataFrame([{
            "ticker": ticker, "model": model_name, "fold": stat,
            "n_train": None, "n_test": None,
            "accuracy": agg["accuracy"], "precision": agg["precision"],
        }])], ignore_index=True)

    return results


# ----------------------------------------------------
# Unified model training framework
# ----------------------------------------------------
def train_model_for_ticker(ticker: str,
                           model_name: str,
                           model,
                           scale: bool = False,
                           feature_cols=None,
                           universe="small"):
    """
    Generic trainer with Two-Stage Tuning:
    1. Hyperparameter Tuning (Brute Force on Validation Set)
    2. Threshold Tuning (on Validation Set)
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    logger.debug(f"\n===== Training {model_name} for {ticker} =====")
    df = load_feature_df(ticker, universe=universe)
    
    # 1. Primary Split: Train (60%) vs Test (40%)
    train_df, test_df, X_train_full, y_train_full, X_test, y_test = train_test_split_time(
        df, feature_cols, "label", train_ratio=0.6
    )

    # 2. Secondary Split: Core Train (80% of Train) vs Validation (20% of Train)
    n_train = len(train_df)
    n_core = int(n_train * 0.8)

    core_df = train_df.iloc[:n_core].copy()
    val_df = train_df.iloc[n_core:].copy()

    X_core = core_df[feature_cols].values
    y_core = core_df["label"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values

    # 3. Scaling
    if scale:
        scaler = StandardScaler()
        X_core_proc = scaler.fit_transform(X_core)
        X_val_proc = scaler.transform(X_val)
        X_train_proc = scaler.transform(X_train_full)
        X_test_proc = scaler.transform(X_test)
    else:
        X_core_proc = X_core
        X_val_proc = X_val
        X_train_proc = X_train_full
        X_test_proc = X_test

    # ------------------------------------------------------------------
    # STAGE 1: Hyperparameter Tuning (Brute Force Grid Search)
    # ------------------------------------------------------------------
    
    # FIX: Initialize variables BEFORE the loop to avoid 'UnboundLocalError'
    best_hyper_acc = -1.0
    best_model_instance = model
    best_params_str = "default"  # <--- [FIXED] Default value added here
    
    # Define parameter grids
    param_grid = []
    
    if model_name == "logreg":
        for c_val in [0.01, 0.1, 1.0, 10.0, 100.0]:
            param_grid.append({
                "model_obj": LogisticRegression(
                    C=c_val, penalty="l2", solver="lbfgs", 
                    max_iter=1000, class_weight=None
                ),
                "params": f"C={c_val}"
            })
            
    elif model_name == "rf":
        for d in [3, 5, None]:
            for s in [2, 10]:
                param_grid.append({
                    "model_obj": RandomForestClassifier(
                        n_estimators=100, max_depth=d, min_samples_leaf=s,
                        max_features="sqrt", n_jobs=-1, random_state=42
                    ),
                    "params": f"depth={d}, min_leaf={s}"
                })
                
    elif model_name == "gb":
        for lr in [0.01, 0.05, 0.1]:
            for d in [2, 3, 4]:
                param_grid.append({
                    "model_obj": GradientBoostingClassifier(
                        n_estimators=100, learning_rate=lr, max_depth=d,
                        subsample=0.9, random_state=42
                    ),
                    "params": f"lr={lr}, depth={d}"
                })
    
    if param_grid:
        logger.debug(f"   [Tuning] Starting Grid Search for {model_name}...")
        for p in param_grid:
            temp_model = p["model_obj"]
            try:
                temp_model.fit(X_core_proc, y_core)
                # FIX: Removed duplicate line from previous version
                val_acc = accuracy_score(y_val, temp_model.predict(X_val_proc)) 
                
                if val_acc > best_hyper_acc:
                    best_hyper_acc = val_acc
                    best_model_instance = temp_model
                    best_params_str = p["params"]
            except Exception as e:
                # If a specific param set fails, just skip it
                continue
        logger.debug(f"   [Tuning] Best Params: {best_params_str} (Val Acc: {best_hyper_acc:.4f})")
    else:
        # Fallback if no grid (fit default model)
        best_model_instance.fit(X_core_proc, y_core)

    # ------------------------------------------------------------------
    # STAGE 2: Threshold Tuning
    # ------------------------------------------------------------------
    best_thr = 0.5
    
    if hasattr(best_model_instance, "predict_proba") and len(val_df) > 0:
        val_proba = best_model_instance.predict_proba(X_val_proc)[:, 1]

        candidate_thresholds = [0.4, 0.45, 0.5, 0.55, 0.6]
        best_thr_acc = -1.0
        best_thr_prec = 0.0

        for thr in candidate_thresholds:
            val_pred = (val_proba > thr).astype(int)
            acc = accuracy_score(y_val, val_pred)
            prec = precision_score(y_val, val_pred, zero_division=0)

            if (acc > best_thr_acc) or (acc == best_thr_acc and prec > best_thr_prec):
                best_thr_acc = acc
                best_thr_prec = prec
                best_thr = thr
    else:
        best_thr = 0.5

    # ------------------------------------------------------------------
    # FINAL STEP: Refit on Full Training Data & Evaluate on Test
    # ------------------------------------------------------------------
    final_model = clone(best_model_instance)
    
    # Fit on the full 60% training set (Core + Val combined)
    final_model.fit(X_train_proc, y_train_full)

    if hasattr(final_model, "predict_proba"):
        y_proba = final_model.predict_proba(X_test_proc)[:, 1]
        y_pred = (y_proba > best_thr).astype(int)
    else:
        y_pred = final_model.predict(X_test_proc)
        y_proba = y_pred.astype(float)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)

    logger.debug(f"[{ticker}] {model_name} Final Test - Acc: {acc:.4f}, Prec: {prec:.4f} (Thr={best_thr:.2f})")

    # ------------------------------------------------------------------
    # Save Predictions
    # ------------------------------------------------------------------
    if universe == "small":
        if model_name == "logreg":
            pred_dir = LOGREG_PRED_SMALL
        elif model_name == "rf":
            pred_dir = RF_PRED_SMALL
        elif model_name == "gb":
            pred_dir = GB_PRED_SMALL
        else:
            # Fallback for unexpected model names
            pred_dir = PRED_SMALL / model_name
    else:  # universe == "large"
        if model_name == "logreg":
            pred_dir = LOGREG_PRED_LARGE
        elif model_name == "rf":
            pred_dir = RF_PRED_LARGE
        elif model_name == "gb":
            pred_dir = GB_PRED_LARGE
        else:
            pred_dir = PRED_LARGE / model_name

    pred_dir.mkdir(parents=True, exist_ok=True)

    out_df = test_df[["date"]].copy()
    label_col_name = f"pred_label_{model_name}"
    proba_col_name = f"pred_proba_up_{model_name}"
    out_df[label_col_name] = y_pred
    out_df[proba_col_name] = y_proba

    out_path = pred_dir / f"{ticker}_{model_name}_predictions.csv"
    out_df.to_csv(out_path, index=False)
    logger.debug(f"[PRED] {ticker} {model_name} predictions saved to {out_path}")

    return {
        "ticker": ticker,
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "best_params": best_params_str, # Now safe to access
        "best_threshold": best_thr
    }

def run_all_models_for_universe(tickers=None, universe="small", run_xgb=False):
    """
    I run multiple models (logreg / rf / gb) on a group of tickers and
    collect accuracy/precision into a single summary CSV.

    For each ticker I also mark:
        - which model has the best accuracy,
        - which model has the best precision.
    """
    if tickers is None:
        tickers = TICKERS

    models_cfg = {
        "logreg": {
            "model": LogisticRegression(
                penalty="l2",
                C=0.5,
                solver="lbfgs",
                max_iter=1000,
                class_weight=None,
            ),
            "scale": True,
        },
        "rf": {
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=20,
                min_samples_leaf=10,
                max_features="sqrt",
                n_jobs=-1,
                random_state=42,
            ),
            "scale": False,
        },
        "gb": {
            "model": GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.07,
                max_depth=3,
                subsample=0.9,
                random_state=42,
            ),
            "scale": False,
        },
    }

    all_results = []

    for t in tickers:
        for name, cfg in models_cfg.items():
            try:
                res = train_model_for_ticker(
                    ticker=t,
                    model_name=name,
                    model=cfg["model"],
                    scale=cfg["scale"],
                    feature_cols=FEATURE_COLS,
                    universe=universe,
                )
                all_results.append(res)
            except Exception as e:
                logger.debug(f"[ERROR] {t} {name}: {e}")

    if not all_results:
        logger.debug("[SUMMARY] No results produced.")
        return pd.DataFrame()

    eval_df = pd.DataFrame(all_results)

    # Mark the best accuracy / precision per ticker
    max_acc_by_ticker = eval_df.groupby("ticker")["accuracy"].transform("max")
    max_prec_by_ticker = eval_df.groupby("ticker")["precision"].transform("max")

    eval_df["is_best_acc"] = eval_df["accuracy"] == max_acc_by_ticker
    eval_df["is_best_prec"] = eval_df["precision"] == max_prec_by_ticker

    # Add readable columns for best models (only one row per ticker is non-null)
    eval_df["best_acc_model"] = eval_df.apply(
        lambda row: row["model"] if row["is_best_acc"] else None,
        axis=1,
    )
    eval_df["best_prec_model"] = eval_df.apply(
        lambda row: row["model"] if row["is_best_prec"] else None,
        axis=1,
    )

    # Sort so that rows for the same ticker are grouped and ordered by accuracy
    eval_df = eval_df.sort_values(
        by=["ticker", "accuracy"],
        ascending=[True, False],
    ).reset_index(drop=True)

    # Save summary (this is the final evaluation CSV used in my report)
    summary_path = "output/model_eval_summary.csv"
    eval_df.to_csv(summary_path, index=False)
    logger.debug(f"[SUMMARY] Saved model evaluation to {summary_path}")

    # I optionally compute a model-level overview for my own inspection
    model_overview = (
        eval_df.groupby("model")[["accuracy", "precision"]]
        .mean()
        .sort_values("accuracy", ascending=False)
    )
    logger.debug("\n[MODEL OVERVIEW] mean accuracy / precision by model:")
    logger.debug(str(model_overview))

    return eval_df


# ----------------------------------------------------
# BackTrader-ready files
# ----------------------------------------------------
def make_bt_ready(model: str, tickers=None, universe="small"):
    """
    I generate BackTrader-ready files for the specified tickers.

    The output CSV has:
        date, open, high, low, close, volume, pred, proba
    """
    if tickers is None:
        tickers = TICKERS

    if universe == "small":
        feat_dir = FEATURE_SMALL
        if model == "logreg":
            pred_dir = LOGREG_PRED_SMALL
            bt_dir = BT_READY_SMALL_LOGREG
            pred_col = "pred_label_logreg"
            proba_col = "pred_proba_up_logreg"
        elif model == "rf":
            pred_dir = RF_PRED_SMALL
            bt_dir = BT_READY_SMALL_RF
            pred_col = "pred_label_rf"
            proba_col = "pred_proba_up_rf"
        elif model == "gb":
            pred_dir = GB_PRED_SMALL
            bt_dir = BT_READY_SMALL_GB
            pred_col = "pred_label_gb"
            proba_col = "pred_proba_up_gb"
        else:
            raise ValueError("model must be 'logreg', 'rf', or 'gb'")
    else:  # universe == "large"
        feat_dir = FEATURE_LARGE
        if model == "logreg":
            pred_dir = LOGREG_PRED_LARGE
            bt_dir = BT_READY_LARGE_LOGREG
            pred_col = "pred_label_logreg"
            proba_col = "pred_proba_up_logreg"
        elif model == "rf":
            pred_dir = RF_PRED_LARGE
            bt_dir = BT_READY_LARGE_RF
            pred_col = "pred_label_rf"
            proba_col = "pred_proba_up_rf"
        elif model == "gb":
            pred_dir = GB_PRED_LARGE
            bt_dir = BT_READY_LARGE_GB
            pred_col = "pred_label_gb"
            proba_col = "pred_proba_up_gb"
        else:
            raise ValueError("model must be 'logreg', 'rf', or 'gb'")

    bt_dir.mkdir(parents=True, exist_ok=True)

    for t in tickers:
        pred_path = pred_dir / f"{t}_{model}_predictions.csv"
        feat_path = feat_dir / f"{t}.csv"

        if not pred_path.exists():
            logger.debug(f"[SKIP BT] prediction file missing for {t} ({model}, {universe})")
            continue
        if not feat_path.exists():
            logger.debug(f"[SKIP BT] feature file missing for {t} ({universe})")
            continue

        pred_df = pd.read_csv(pred_path)
        feat_df = pd.read_csv(feat_path)

        pred_df["date"] = pd.to_datetime(pred_df["date"])
        feat_df["date"] = pd.to_datetime(feat_df["date"])

        merged = pred_df.merge(
            feat_df[["date", "open", "high", "low", "close", "volume"]],
            on="date",
            how="left",
        )

        bt_df = merged[["date", "open", "high", "low", "close", "volume"]].copy()
        bt_df["pred"] = merged[pred_col].astype(int)
        bt_df["proba"] = merged[proba_col].astype(float)

        out_path = bt_dir / f"{t}_{model}_bt.csv"
        bt_df.to_csv(out_path, index=False)
        logger.debug(f"[BT READY] {t} ({model}, {universe}) → {out_path}")


# ----------------------------------------------------
# Main (I only run this manually when I want to regenerate all outputs)
# ----------------------------------------------------
if __name__ == "__main__":
    # This main is kept only for optional manual regeneration.
    # The official full pipeline is in main.py.

    # Step 1: download data (I usually run this once and then comment it out)
    # download_all()

    # Step 2: build features (raw → features)
    # build_features_all()

    # Step 3: run all models on the small universe and save summary
    eval_df = run_all_models_for_universe(run_xgb=False)

    # If I temporarily turn VERBOSE = True, I can see this table in the console.
    logger.debug(str(eval_df))

    # Step 4: generate BackTrader inputs for the models I actually use
    make_bt_ready("gb", tickers=TICKERS, universe="small")
    make_bt_ready("logreg", tickers=TICKERS, universe="small")
