"""
test_csv_formats.py

Goal:
    I use this script to verify that my CustomCSVData class can correctly
    load the three sample CSV formats required in the project:

    1) aapl.csv            (Yahoo Finance style daily OHLCV)
    2) 002054.XSHE.csv     (A-share daily data with a different column order)
    3) ERCOTDA_price.csv   (Date + Hour_of_Day + Close, needs light preprocessing)

Run:
    python test_csv_formats.py
"""

import backtrader as bt
import pandas as pd
from pathlib import Path

# I import my shared CustomCSVData from the main trading module
from backtest import CustomCSVData

VERBOSE = False  # I set this to True only when I want to debug

def log(msg: str):
    if VERBOSE:
        print(msg)

class NoopStrategy(bt.Strategy):
    """
    I create an empty strategy so that Cerebro can run and iterate
    through the data feed. I do not place any orders here.
    """

    def next(self):
        # I intentionally do nothing in this test strategy.
        pass


# ----------------------------------------------------------------------
# 1) Test aapl.csv
# ----------------------------------------------------------------------

def test_aapl(base_dir: Path):
    path = base_dir / "aapl.csv"
    if not path.exists():
        log(f"[WARN] aapl.csv not found at {path}")
        return

    log(f"\n=== Testing AAPL CSV: {path} ===")

    # AAPL CSV layout (sample from the project):
    # Date, High, Low, Open, Close, Volume, Adj Close
    data = CustomCSVData(
        dataname=str(path),
        dtformat="%Y-%m-%d",
        datetime=0,   # Date
        high=1,       # High
        low=2,        # Low
        open=3,       # Open
        close=4,      # Close
        volume=5,     # Volume
        pred=-1,      # I do not use model outputs for this test
        proba=-1,
        headers=True,
    )

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(NoopStrategy)

    # I simply run to check that the feed can be iterated without errors
    cerebro.run(runonce=False)
    log("[OK] AAPL CSV loaded successfully via CustomCSVData.")


# ----------------------------------------------------------------------
# 2) Test 002054.XSHE.csv
# ----------------------------------------------------------------------

def test_xshe(base_dir: Path):
    path = base_dir / "002054.XSHE.csv"
    if not path.exists():
        log(f"[WARN] 002054.XSHE.csv not found at {path}")
        return

    log(f"\n=== Testing 002054.XSHE CSV: {path} ===")

    # Column example:
    # ['Unnamed: 0', 'open', 'close', 'high', 'low', 'volume', ...]
    # I treat 'Unnamed: 0' as the date column.
    data = CustomCSVData(
        dataname=str(path),
        dtformat="%Y-%m-%d",
        datetime=0,   # Unnamed: 0 (date)
        open=1,       # open
        close=2,      # close
        high=3,       # high
        low=4,        # low
        volume=5,     # volume
        pred=-1,
        proba=-1,
        headers=True,
    )

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(NoopStrategy)

    cerebro.run(runonce=False)
    log("[OK] 002054.XSHE CSV loaded successfully via CustomCSVData.")


# ----------------------------------------------------------------------
# 3) Test ERCOTDA_price.csv
#    I first preprocess it with pandas to build a standard OHLCV file.
# ----------------------------------------------------------------------

def preprocess_ercot(base_dir: Path) -> Path:
    """
    I convert the raw ERCOTDA_price.csv (Date, Hour_of_Day, Close)
    into a standard OHLCV CSV named ERCOTDA_bt.csv:

        date, open, high, low, close, volume

    Rules I apply:
    - Date is in a format like '4/20/19'.
    - Hour_of_Day is between 1 and 24.
      I treat hour 24 as '00:00 of the next day'.
    """
    raw_path = base_dir / "ERCOTDA_price.csv"
    out_path = base_dir / "ERCOTDA_bt.csv"

    if not raw_path.exists():
        log(f"[WARN] ERCOTDA_price.csv not found at {raw_path}")
        return None

    df = pd.read_csv(raw_path)

    # I parse the base date like '4/20/19'
    base_date = pd.to_datetime(df["Date"], format="%m/%d/%y")

    # I convert the hour column to integers
    hour = df["Hour_of_Day"].astype(int)

    # I mark rows where hour == 24 (to be rolled to the next day)
    carry_next_day = (hour == 24)

    # I replace 24 by 0 to get 00:00 of the next day
    hour = hour.where(~carry_next_day, 0)

    # I build a datetime from date + hour
    dt = base_date + pd.to_timedelta(hour, unit="h")
    # For hour == 24 I add one extra day
    dt = dt + pd.to_timedelta(carry_next_day.astype(int), unit="D")

    df["datetime"] = dt

    # For ERCOT I have only Close, so I copy it into OHLC and set volume=0
    df_bt = pd.DataFrame({
        "date": df["datetime"],
        "open": df["Close"],
        "high": df["Close"],
        "low": df["Close"],
        "close": df["Close"],
        "volume": 0,
    })

    # I sort by datetime to make sure the index is ascending
    df_bt = df_bt.sort_values("date").reset_index(drop=True)

    df_bt.to_csv(out_path, index=False)
    log(f"[INFO] Preprocessed ERCOTDA_price.csv → {out_path}")
    return out_path


def test_ercot(base_dir: Path):
    log("\n=== Testing ERCOTDA_price CSV ===")

    bt_path = preprocess_ercot(base_dir)
    if bt_path is None or not bt_path.exists():
        log("[WARN] ERCOTDA_bt.csv not created, skip test.")
        return

    data = CustomCSVData(
        dataname=str(bt_path),
        dtformat="%Y-%m-%d %H:%M:%S",
        datetime=0,   # full datetime
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5,
        pred=-1,
        proba=-1,
        headers=True,
    )

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(NoopStrategy)

    cerebro.run(runonce=False)
    log("[OK] ERCOTDA_bt.csv loaded successfully via CustomCSVData.")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

if __name__ == "__main__":
    base_dir = Path("data/test_csv")

    test_aapl(base_dir)
    test_xshe(base_dir)
    test_ercot(base_dir)

    log("\nAll CSV format tests completed.")
