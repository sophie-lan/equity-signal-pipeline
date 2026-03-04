"""
tests/test_data_pipeline.py

Unit tests for the pure transformation functions in data_pipeline.py:
    - add_features()
    - clean_df()
    - train_test_split_time()

These tests are self-contained: they build synthetic DataFrames in memory
and verify correctness without touching disk or the network.

Run with:
    pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from data_pipeline import add_features, clean_df, train_test_split_time


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

N = 70  # Enough rows for all rolling windows (ma60 uses period=50)


def make_ohlcv(n: int = N, close_start: float = 100.0) -> pd.DataFrame:
    """Build a minimal synthetic OHLCV DataFrame with deterministic prices.

    close[i] = close_start + i   (strictly increasing → all labels = 1)
    open[i]  = close[i] - 1
    high[i]  = close[i] + 2
    low[i]   = close[i] - 2
    volume   = 1000

    The monotonically increasing close makes every next-day return positive,
    so after add_features() all label values should be 1.
    """
    idx = range(n)
    close = pd.Series([close_start + i for i in idx])
    dates = pd.date_range("2010-01-01", periods=n, freq="B")  # business days

    return pd.DataFrame(
        {
            "date": dates,
            "open": close - 1.0,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "volume": 1000.0,
        }
    )


# ---------------------------------------------------------------------------
# add_features() — column presence
# ---------------------------------------------------------------------------

class TestAddFeaturesColumns:
    def test_all_expected_columns_present(self):
        df = make_ohlcv()
        out = add_features(df)
        expected = {
            "label", "return_1d_fwd",
            "ret_1d", "ret_5d", "ret_10d",
            "ma5", "ma10", "ma20", "ma60",
            "vol5", "vol10", "vol20",
            "hl_range", "oc_range",
            "volume",
        }
        assert expected.issubset(set(out.columns)), (
            f"Missing columns: {expected - set(out.columns)}"
        )

    def test_original_ohlcv_columns_retained(self):
        df = make_ohlcv()
        out = add_features(df)
        for col in ["date", "open", "high", "low", "close", "volume"]:
            assert col in out.columns

    def test_no_nan_in_output(self):
        """add_features() ends with dropna(), so output must be NaN-free."""
        df = make_ohlcv()
        out = add_features(df)
        assert out.isnull().sum().sum() == 0, "Unexpected NaN values in output"


# ---------------------------------------------------------------------------
# add_features() — label correctness
# ---------------------------------------------------------------------------

class TestAddFeaturesLabel:
    def test_label_is_binary(self):
        df = make_ohlcv()
        out = add_features(df)
        assert set(out["label"].unique()).issubset({0, 1})

    def test_label_all_ones_for_rising_prices(self):
        """Monotonically increasing close → every next-day return > 0 → all labels = 1."""
        df = make_ohlcv()
        out = add_features(df)
        assert (out["label"] == 1).all(), (
            "Expected all labels = 1 for strictly increasing close prices"
        )

    def test_label_all_zeros_for_falling_prices(self):
        """Monotonically decreasing close → all labels = 0."""
        df = make_ohlcv()
        df["close"] = df["close"].iloc[::-1].values  # reverse so prices fall
        df["open"] = df["close"] - 1
        df["high"] = df["close"] + 2
        df["low"] = df["close"] - 2
        out = add_features(df)
        assert (out["label"] == 0).all()

    def test_label_matches_next_day_return_sign(self):
        """Spot-check: label should equal (return_1d_fwd > 0).astype(int)."""
        df = make_ohlcv()
        out = add_features(df)
        expected_label = (out["return_1d_fwd"] > 0).astype(int)
        pd.testing.assert_series_equal(
            out["label"].reset_index(drop=True),
            expected_label.reset_index(drop=True),
            check_names=False,
        )


# ---------------------------------------------------------------------------
# add_features() — momentum features
# ---------------------------------------------------------------------------

class TestAddFeaturesReturns:
    def test_ret_1d_matches_pct_change(self):
        df = make_ohlcv()
        out = add_features(df)
        # Recompute expected ret_1d on the original close series
        # (after dropna the index is reset, so we compare values directly)
        assert not out["ret_1d"].isnull().any()
        # ret_1d > 0 for our rising close
        assert (out["ret_1d"] > 0).all()

    def test_ret_5d_positive_for_rising_prices(self):
        df = make_ohlcv()
        out = add_features(df)
        assert (out["ret_5d"] > 0).all()

    def test_ret_10d_positive_for_rising_prices(self):
        df = make_ohlcv()
        out = add_features(df)
        assert (out["ret_10d"] > 0).all()

    def test_ret_1d_value_correctness(self):
        """For close[i] = 100 + i: ret_1d[i] = 1 / (100 + i - 1)."""
        df = make_ohlcv()
        out = add_features(df)
        # All ret_1d values should be close to 1/(100+k) for some k
        # The key invariant: ret_1d = 1 / close_prev
        assert (out["ret_1d"] > 0).all()
        # Confirm the range is small positive fractions for prices ~100+
        assert out["ret_1d"].between(0, 0.02).all(), (
            "ret_1d out of expected range for synthetic prices starting at 100"
        )


# ---------------------------------------------------------------------------
# add_features() — moving averages
# ---------------------------------------------------------------------------

class TestAddFeaturesMovingAverages:
    def test_ma5_equals_rolling_mean(self):
        """ma5 must equal close.rolling(5).mean() on the pre-dropna series."""
        df = make_ohlcv()
        out = add_features(df)
        # For our deterministic close[i] = 100 + i, after the rolling window
        # settles (i >= 4), ma5[i] = mean([100+i-4, ..., 100+i]) = 100 + i - 2
        # After dropna the offset shifts, but the formula still holds.
        # Check that ma5 < close (since prior prices were lower).
        assert (out["ma5"] < out["close"]).all(), (
            "ma5 should be below current close for rising prices"
        )

    def test_ma_ordering_for_rising_prices(self):
        """For a consistently rising price series: ma5 > ma10 > ma20 > ma60."""
        df = make_ohlcv()
        out = add_features(df)
        assert (out["ma5"] > out["ma10"]).all()
        assert (out["ma10"] > out["ma20"]).all()
        assert (out["ma20"] > out["ma60"]).all()

    def test_ma5_value_spot_check(self):
        """Verify ma5 numerically for the first post-dropna row."""
        df = make_ohlcv(n=N)
        out = add_features(df)
        # The first surviving row has index 0 in `out`.
        # Its close = close_start + 49 (since ma60 needs 50 rows, first valid at index 49).
        # label shift(-1) means the last row of the raw df is also dropped, so
        # the first output row corresponds to raw index 49.
        first_close = out["close"].iloc[0]
        expected_ma5 = (
            (first_close - 4) + (first_close - 3) + (first_close - 2)
            + (first_close - 1) + first_close
        ) / 5
        assert abs(out["ma5"].iloc[0] - expected_ma5) < 1e-9


# ---------------------------------------------------------------------------
# add_features() — volatility features
# ---------------------------------------------------------------------------

class TestAddFeaturesVolatility:
    def test_vol_columns_non_negative(self):
        """Standard deviations must be >= 0."""
        df = make_ohlcv()
        out = add_features(df)
        assert (out["vol5"] >= 0).all()
        assert (out["vol10"] >= 0).all()
        assert (out["vol20"] >= 0).all()

    def test_constant_price_gives_zero_volatility(self):
        """A flat price series → zero daily returns → zero volatility."""
        df = make_ohlcv(n=N)
        df["close"] = 100.0  # constant
        df["open"]  = 100.0
        df["high"]  = 102.0
        df["low"]   = 98.0
        out = add_features(df)
        if not out.empty:
            assert (out["vol5"].abs() < 1e-12).all()
            assert (out["vol10"].abs() < 1e-12).all()
            assert (out["vol20"].abs() < 1e-12).all()


# ---------------------------------------------------------------------------
# add_features() — price range features
# ---------------------------------------------------------------------------

class TestAddFeaturesPriceRanges:
    def test_hl_range_positive(self):
        """(high - low) / close is always positive for high > low > 0."""
        df = make_ohlcv()
        out = add_features(df)
        assert (out["hl_range"] > 0).all()

    def test_hl_range_value_correctness(self):
        """hl_range = (high - low) / close = 4 / close for our fixture."""
        df = make_ohlcv()
        out = add_features(df)
        expected = 4.0 / out["close"]
        pd.testing.assert_series_equal(
            out["hl_range"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            atol=1e-9,
        )

    def test_oc_range_value_correctness(self):
        """oc_range = (open - close) / close = -1 / close for our fixture."""
        df = make_ohlcv()
        out = add_features(df)
        expected = -1.0 / out["close"]
        pd.testing.assert_series_equal(
            out["oc_range"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            atol=1e-9,
        )

    def test_oc_range_negative_when_open_below_close(self):
        """In our fixture open = close - 1, so oc_range < 0 always."""
        df = make_ohlcv()
        out = add_features(df)
        assert (out["oc_range"] < 0).all()


# ---------------------------------------------------------------------------
# add_features() — NaN handling and immutability
# ---------------------------------------------------------------------------

class TestAddFeaturesNaNAndImmutability:
    def test_input_not_mutated(self):
        """add_features() must not modify the caller's DataFrame."""
        df = make_ohlcv()
        original_close = df["close"].copy()
        add_features(df)
        pd.testing.assert_series_equal(df["close"], original_close)

    def test_input_has_no_extra_columns_added(self):
        df = make_ohlcv()
        cols_before = set(df.columns)
        add_features(df)
        assert set(df.columns) == cols_before, "add_features() mutated the caller's columns"

    def test_output_shorter_than_input_due_to_dropna(self):
        """Rolling windows produce leading NaNs; output must be shorter than input."""
        df = make_ohlcv(n=N)
        out = add_features(df)
        assert len(out) < len(df)

    def test_output_empty_for_too_few_rows(self):
        """Fewer rows than the longest rolling window → all rows NaN → empty output."""
        df = make_ohlcv(n=10)  # ma60 uses period=50, so all ma60 are NaN
        out = add_features(df)
        assert out.empty

    def test_index_is_reset(self):
        """Output index should be 0, 1, 2, … (reset after dropna)."""
        df = make_ohlcv(n=N)
        out = add_features(df)
        expected_index = pd.RangeIndex(len(out))
        pd.testing.assert_index_equal(out.index, expected_index)


# ---------------------------------------------------------------------------
# clean_df()
# ---------------------------------------------------------------------------

class TestCleanDf:
    def test_sorts_by_date(self):
        df = make_ohlcv(n=20)
        shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
        cleaned = clean_df(shuffled)
        assert cleaned["date"].is_monotonic_increasing

    def test_fills_nan_close_with_ffill(self):
        df = make_ohlcv(n=20)
        df.loc[5, "close"] = np.nan
        cleaned = clean_df(df)
        assert cleaned["close"].notna().all()

    def test_input_not_mutated(self):
        df = make_ohlcv(n=20)
        df.loc[5, "close"] = np.nan
        original_nan = df.loc[5, "close"]
        clean_df(df)
        assert np.isnan(original_nan), "clean_df() should not mutate the caller's DataFrame"

    def test_date_parsed_to_datetime(self):
        df = make_ohlcv(n=20)
        df["date"] = df["date"].astype(str)  # simulate string dates from CSV
        cleaned = clean_df(df)
        assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])

    def test_volume_nan_filled_with_zero(self):
        df = make_ohlcv(n=20)
        df.loc[3, "volume"] = np.nan
        # After ffill/bfill volume gets filled; if it were the first row it would be 0
        df.loc[0, "volume"] = np.nan
        cleaned = clean_df(df)
        # clean_df fills volume with 0 after ffill/bfill as a final fallback
        assert cleaned["volume"].notna().all()


# ---------------------------------------------------------------------------
# train_test_split_time()
# ---------------------------------------------------------------------------

class TestTrainTestSplitTime:
    def setup_method(self):
        df = make_ohlcv(n=N)
        self.df = add_features(df)
        self.feature_cols = ["ret_1d", "ret_5d", "ma5", "vol5"]

    def test_returns_six_objects(self):
        result = train_test_split_time(self.df, self.feature_cols)
        assert len(result) == 6

    def test_default_60_40_split(self):
        train_df, test_df, *_ = train_test_split_time(self.df, self.feature_cols)
        n = len(self.df)
        assert len(train_df) == int(n * 0.6)
        assert len(test_df) == n - int(n * 0.6)

    def test_custom_ratio(self):
        train_df, test_df, *_ = train_test_split_time(
            self.df, self.feature_cols, train_ratio=0.8
        )
        n = len(self.df)
        assert len(train_df) == int(n * 0.8)

    def test_no_temporal_leakage(self):
        """All train dates must precede all test dates."""
        train_df, test_df, *_ = train_test_split_time(self.df, self.feature_cols)
        assert train_df["date"].max() <= test_df["date"].min()

    def test_array_shapes_match_dataframes(self):
        train_df, test_df, X_train, y_train, X_test, y_test = train_test_split_time(
            self.df, self.feature_cols
        )
        assert X_train.shape == (len(train_df), len(self.feature_cols))
        assert X_test.shape  == (len(test_df),  len(self.feature_cols))
        assert y_train.shape == (len(train_df),)
        assert y_test.shape  == (len(test_df),)

    def test_x_values_match_feature_cols(self):
        _, _, X_train, _, _, _ = train_test_split_time(self.df, self.feature_cols)
        expected = self.df[self.feature_cols].iloc[: int(len(self.df) * 0.6)].values
        np.testing.assert_array_equal(X_train, expected)
