"""
config.py — Central configuration for the ML trading pipeline.

All constants shared across data_pipeline.py, backtest.py, and main.py
live here so they can be changed in one place.
"""

from pathlib import Path

# ----------------------------------------------------
# Universe & Date Range
# ----------------------------------------------------
TICKERS = [
    "FIX", "TSLA", "CNP", "DLTR", "WMS",
    "HAS", "RHI", "TGT"
]

START = "2000-01-01"
END   = "2021-11-12"

# ----------------------------------------------------
# Feature columns used for model training
# ----------------------------------------------------
FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_10d",
    "ma5", "ma10", "ma20", "ma60",
    "vol5", "vol10", "vol20",
    "hl_range", "oc_range",
    "volume",
]

# ----------------------------------------------------
# Directory layout
# ----------------------------------------------------
DATA_DIR   = Path("data")
OUTPUT_DIR = Path("output")

RAW_SMALL  = DATA_DIR / "raw"    / "small"
RAW_LARGE  = DATA_DIR / "raw"    / "large"

FEATURE_SMALL = DATA_DIR / "features"    / "small"
FEATURE_LARGE = DATA_DIR / "features"    / "large"

PRED_SMALL = DATA_DIR / "predictions" / "small"
PRED_LARGE = DATA_DIR / "predictions" / "large"

LOGREG_PRED_SMALL = PRED_SMALL / "logreg"
RF_PRED_SMALL     = PRED_SMALL / "rf"
GB_PRED_SMALL     = PRED_SMALL / "gb"
LOGREG_PRED_LARGE = PRED_LARGE / "logreg"

BT_READY_SMALL = DATA_DIR / "bt_ready" / "small"
BT_READY_LARGE = DATA_DIR / "bt_ready" / "large"

BT_READY_SMALL_LOGREG = BT_READY_SMALL / "logreg"
BT_READY_SMALL_RF     = BT_READY_SMALL / "rf"
BT_READY_SMALL_GB     = BT_READY_SMALL / "gb"
BT_READY_LARGE_LOGREG = BT_READY_LARGE / "logreg"
