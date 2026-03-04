import logging
from pathlib import Path

import numpy as np
import backtrader as bt
import pandas as pd
import quantstats as qs
import matplotlib.pyplot as plt

from config import TICKERS, DATA_DIR, OUTPUT_DIR

logger = logging.getLogger(__name__)

class CustomCSVData(bt.feeds.GenericCSVData):
    """
    I use this generic CSV data feed for all my Backtrader runs.

    By default I assume the CSV has the following column order:
        date, open, high, low, close, volume, pred, proba

    The last two columns (pred, proba) are optional. When a CSV
    does not contain model predictions, I simply set their column
    index to -1 when initializing this data feed.

    For the three sample CSV formats from the project (AAPL, XSHE,
    ERCOT), I only need to pass different column indexes and date
    formats so that this same class can load all of them.
    """

    # I add two extra lines so I can feed model outputs (label + probability)
    lines = ("pred", "proba",)

    params = (
        # ----- General parameters -----
        ("fromdate", None),
        ("todate", None),
        ("nullvalue", float("nan")),

        # ----- Date / time formats -----
        ("dtformat", "%Y-%m-%d"),
        ("tmformat", "%H:%M:%S"),

        # ----- Column mapping (I override these if a CSV has a different layout) -----
        ("datetime", 0),
        ("time", -1),
        ("open", 1),
        ("high", 2),
        ("low", 3),
        ("close", 4),
        ("volume", 5),
        ("openinterest", -1),

        # Optional model output columns; I default to -1 (column not present)
        ("pred", -1),
        ("proba", -1),

        # I keep one header row in almost all of my CSV files
        ("headers", True),
    )


class MLProbStrategy(bt.Strategy):
    """
    In this strategy I directly trade on the model's probability output.

    Rules:
    - If I have no position and proba > buy_threshold → I buy.
    - If I hold a long position and proba < sell_threshold → I close.
    """

    params = dict(
        stake=100,
        buy_threshold=0.55,
        sell_threshold=0.45,
        printlog=False,
    )

    def __init__(self):
        self.data_proba = self.datas[0].proba
        self.data_close = self.datas[0].close

    def log(self, txt):
        if self.p.printlog:
            dt = self.datas[0].datetime.date(0).isoformat()
            print(f"{dt} - {txt}")

    def next(self):
        proba = self.data_proba[0]

        # I skip days where the model probability is NaN
        if proba != proba:
            return

        buy_threshold = self.p.buy_threshold
        sell_threshold = self.p.sell_threshold

        # No position → I consider opening a long position
        if not self.position or self.position.size == 0:
            if proba > buy_threshold:
                self.log(
                    f"BUY CREATE, Price: {self.data_close[0]:.2f}, "
                    f"proba={proba:.3f}"
                )
                self.buy(size=self.p.stake)

        # I already hold a long position → I consider closing it
        elif self.position.size > 0:
            if proba < sell_threshold:
                self.log(
                    f"SELL CREATE, Price: {self.data_close[0]:.2f}, "
                    f"proba={proba:.3f}"
                )
                self.close()


class MLProbTrendStrategy(bt.Strategy):
    """
    In this strategy I combine the model probability with a simple
    trend filter using two moving averages (MA10 and MA30).

    Rules:
    - No position:
        If proba > buy_threshold AND MA10 > MA30 → I buy.
    - Long position:
        If proba < sell_threshold OR MA10 < MA30 → I close.
    """

    params = dict(
        stake=100,
        buy_threshold=0.6,
        sell_threshold=0.4,
        printlog=False,
    )

    def __init__(self):
        self.data_proba = self.datas[0].proba
        self.data_close = self.datas[0].close

        # I define two simple moving averages to capture trend
        self.ma_fast = bt.indicators.SMA(self.data_close, period=10)
        self.ma_slow = bt.indicators.SMA(self.data_close, period=30)

    def log(self, txt):
        if self.p.printlog:
            dt = self.datas[0].datetime.date(0).isoformat()
            print(f"{dt} - {txt}")

    def next(self):
        proba = self.data_proba[0]
        if proba != proba:
            # I skip bars where the probability is NaN
            return

        buy_threshold = self.p.buy_threshold
        sell_threshold = self.p.sell_threshold

        fast = self.ma_fast[0]
        slow = self.ma_slow[0]

        # I wait until both moving averages are fully formed
        if fast != fast or slow != slow:
            return

        # No position: I only go long when both prob and trend agree
        if not self.position or self.position.size == 0:
            if fast > slow and proba > buy_threshold:
                self.log(
                    f"BUY CREATE, Price: {self.data_close[0]:.2f}, "
                    f"proba={proba:.3f}, fast={fast:.2f}, slow={slow:.2f}"
                )
                self.buy(size=self.p.stake)

        # I hold a long position: I exit on weak prob or trend reversal
        elif self.position.size > 0:
            if proba < sell_threshold or fast < slow:
                self.log(
                    f"SELL CREATE, Price: {self.data_close[0]:.2f}, "
                    f"proba={proba:.3f}, fast={fast:.2f}, slow={slow:.2f}"
                )
                self.close()


def compute_buy_hold_returns(data_path: str) -> dict:
    """Compute Buy & Hold benchmark metrics from a bt-ready CSV.

    Loads the close price series, computes:
        - bh_return_pct : total return over the test period (%)
        - bh_sharpe     : annualised Sharpe ratio (0% risk-free rate)

    Returns a dict with those two keys, or None values if the file is missing
    or has fewer than 2 rows.
    """
    result = {"bh_return_pct": None, "bh_sharpe": None}
    try:
        df = pd.read_csv(data_path, parse_dates=["date"])
        if len(df) < 2:
            return result
        df = df.sort_values("date").reset_index(drop=True)
        daily_ret = df["close"].pct_change().dropna()
        bh_total = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100.0
        if daily_ret.std() > 0:
            bh_sharpe = (daily_ret.mean() / daily_ret.std()) * (252 ** 0.5)
        else:
            bh_sharpe = None
        result["bh_return_pct"] = bh_total
        result["bh_sharpe"] = bh_sharpe
    except Exception:
        pass
    return result


def permutation_test_sharpe(
    returns: pd.Series,
    n_permutations: int = 1000,
    annualization: int = 252,
    random_seed: int = 42,
) -> dict:
    """Test whether the observed Sharpe ratio is statistically significant.

    The null hypothesis is that returns are i.i.d. (no predictive signal).
    Shuffling destroys any temporal structure while preserving the marginal
    distribution, so the resulting null Sharpes represent what chance looks like.

    Args:
        returns:        Daily return series (pd.Series), e.g. from
                        ``get_returns_series_from_single_backtest()``.
        n_permutations: Number of shuffles to build the null distribution (default 1000).
        annualization:  Trading days per year for Sharpe scaling (default 252).
        random_seed:    RNG seed for reproducibility (default 42).

    Returns:
        Dict with keys:
            observed_sharpe  (float | None)
            p_value          (float | None) — fraction of null Sharpes >= observed
            significant      (bool | None)  — True if p_value < 0.05
            n_permutations   (int)
    """
    returns = returns.dropna()
    null_result = {
        "observed_sharpe": None,
        "p_value": None,
        "significant": None,
        "n_permutations": n_permutations,
    }

    if len(returns) < 2 or returns.std() == 0:
        return null_result

    scale = annualization ** 0.5
    observed_sharpe = (returns.mean() / returns.std()) * scale

    rng = np.random.default_rng(random_seed)
    null_sharpes = []
    vals = returns.values.copy()
    for _ in range(n_permutations):
        shuffled = rng.permutation(vals)
        s = shuffled.std()
        if s > 0:
            null_sharpes.append((shuffled.mean() / s) * scale)

    if not null_sharpes:
        return null_result

    p_value = float(np.mean(np.array(null_sharpes) >= observed_sharpe))
    return {
        "observed_sharpe": observed_sharpe,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "n_permutations": n_permutations,
    }


class EqualWeightMLPortfolioStrategy(bt.Strategy):
    """Equal-weight ML portfolio across N tickers simultaneously.

    For each data feed (one ticker per feed), independently:
    - Buy when ``proba > buy_threshold`` and no position is held.
    - Close when ``proba < sell_threshold``.

    Target size per ticker = floor((portfolio value / N) / current price),
    re-evaluated on every bar so the allocation scales with portfolio growth.
    """

    params = dict(buy_threshold=0.51, sell_threshold=0.49)

    def __init__(self):
        self.probas = [d.proba for d in self.datas]

    def next(self):
        n = len(self.datas)
        per_ticker_budget = self.broker.getvalue() / n

        for i, data in enumerate(self.datas):
            proba = self.probas[i][0]
            if proba != proba:   # NaN guard (faster than math.isnan)
                continue

            pos = self.getposition(data)

            if not pos:
                if proba > self.p.buy_threshold and data.close[0] > 0:
                    size = int(per_ticker_budget / data.close[0])
                    if size > 0:
                        self.buy(data=data, size=size)
            else:
                if proba < self.p.sell_threshold:
                    self.close(data=data)


def run_portfolio_backtest(
    tickers: list,
    model: str = "logreg",
    universe: str = "large",
    cash: float = 100_000.0,
    buy_threshold: float = 0.51,
    sell_threshold: float = 0.49,
) -> dict:
    """Run an equal-weight ML portfolio backtest across all tickers at once.

    Loads all bt-ready CSVs into a single BackTrader ``Cerebro`` instance and
    runs ``EqualWeightMLPortfolioStrategy``. Returns both aggregate metrics and
    a daily returns series suitable for QuantStats HTML report generation.

    Args:
        tickers:       List of ticker symbols to include in the portfolio.
        model:         ML model whose bt-ready files to use (default "logreg").
        universe:      "small" or "large" (determines which bt_ready subfolder).
        cash:          Starting portfolio cash (default 100,000).
        buy_threshold: Probability threshold to open a long (default 0.51).
        sell_threshold:Probability threshold to close a long (default 0.49).

    Returns:
        Dict with keys: tickers, n_tickers, start_value, final_value,
        return_pct, sharpe, max_drawdown, returns (pd.Series).
        ``returns`` is the daily TimeReturn series for QuantStats.
        Returns None values for metrics if no valid tickers can be loaded.
    """
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=0.001)

    loaded_tickers = []
    for ticker in tickers:
        data_path = DATA_DIR / "bt_ready" / universe / model / f"{ticker}_{model}_bt.csv"
        if not data_path.exists():
            logger.debug(f"[PORTFOLIO] bt-ready file missing for {ticker}; skipping.")
            continue
        feed = CustomCSVData(
            dataname=str(data_path),
            dtformat="%Y-%m-%d",
            datetime=0, open=1, high=2, low=3, close=4,
            volume=5, pred=6, proba=7, headers=True,
        )
        cerebro.adddata(feed, name=ticker)
        loaded_tickers.append(ticker)

    if not loaded_tickers:
        logger.debug("[PORTFOLIO] No valid bt-ready files found; aborting portfolio backtest.")
        return {
            "tickers": tickers, "n_tickers": 0,
            "start_value": cash, "final_value": cash,
            "return_pct": 0.0, "sharpe": None, "max_drawdown": None,
            "returns": pd.Series(dtype=float),
        }

    cerebro.addstrategy(
        EqualWeightMLPortfolioStrategy,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                        timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturns")

    start_value = cerebro.broker.getvalue()
    results = cerebro.run(runonce=False)
    strat = results[0]
    final_value = cerebro.broker.getvalue()

    sharpe_res = strat.analyzers.sharpe.get_analysis()
    sharpe = sharpe_res.get("sharperatio", None)

    dd_res = strat.analyzers.drawdown.get_analysis()
    max_dd = dd_res["max"]["drawdown"] if "max" in dd_res else None

    returns_dict = strat.analyzers.timereturns.get_analysis()
    returns_series = pd.Series(returns_dict)
    returns_series.index = pd.to_datetime(returns_series.index)

    return_pct = (final_value - start_value) / start_value * 100.0

    return {
        "tickers":     loaded_tickers,
        "n_tickers":   len(loaded_tickers),
        "start_value": start_value,
        "final_value": final_value,
        "return_pct":  return_pct,
        "sharpe":      sharpe,
        "max_drawdown": max_dd,
        "returns":     returns_series,
    }


def run_single_backtest(
    ticker: str,
    model: str = "logreg",
    strategy_cls=MLProbStrategy,
    cash: float = 100000.0,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
    printlog: bool = False,
    universe: str = "small",
):
    """
    I run one backtest for a single ticker + a single ML model.

    The input CSV is the BackTrader-ready file produced by make_bt_ready(),
    which has the following columns in order:
        date, open, high, low, close, volume, pred, proba
    """

    cerebro = bt.Cerebro()

    # I locate the bt_ready file for this ticker / model / universe
    bt_dir = Path("data/bt_ready") / universe / model
    data_path = bt_dir / f"{ticker}_{model}_bt.csv"

    data = CustomCSVData(
        dataname=str(data_path),
        dtformat="%Y-%m-%d",
        datetime=0,
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5,
        pred=6,
        proba=7,
        headers=True,
    )

    cerebro.adddata(data)

    cerebro.addstrategy(
        strategy_cls,
        stake=100,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        printlog=printlog,
    )

    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=0.001)

    # I attach analyzers for Sharpe ratio, max drawdown, and trade stats
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                        timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade")

    start_value = cerebro.broker.getvalue()
    results = cerebro.run()
    strat = results[0]
    final_value = cerebro.broker.getvalue()

    # Sharpe ratio
    sharpe_res = strat.analyzers.sharpe.get_analysis()
    sharpe = sharpe_res.get("sharperatio", None)

    # Max drawdown
    dd_res = strat.analyzers.drawdown.get_analysis()
    max_dd = dd_res["max"]["drawdown"] if "max" in dd_res else None

    # Win / loss statistics
    trade_res = strat.analyzers.trade.get_analysis()
    wins = trade_res["won"]["total"] if trade_res.get("won") else 0
    losses = trade_res["lost"]["total"] if trade_res.get("lost") else 0
    win_loss_ratio = wins / losses if losses > 0 else None

    # Total return in percentage
    return_pct = (final_value - start_value) / start_value * 100.0

    # Buy & Hold benchmark for this ticker's test window
    bh = compute_buy_hold_returns(str(data_path))

    return {
        "ticker": ticker,
        "model": model,
        "strategy": strategy_cls.__name__,
        "start_value": start_value,
        "final_value": final_value,
        "return_pct": return_pct,
        "bh_return_pct": bh["bh_return_pct"],
        "bh_sharpe": bh["bh_sharpe"],
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "wins": wins,
        "losses": losses,
        "win_loss_ratio": win_loss_ratio,
    }

def get_returns_series_from_single_backtest(
    ticker: str,
    model: str = "logreg",
    strategy_cls=None,
    buy_threshold: float = 0.6,
    sell_threshold: float = 0.4,
    universe: str = "small",
) -> pd.Series:
    """
    Rerun one backtest only to extract the TimeReturn series for QuantStats.

    I load the BackTrader-ready CSV from:
        data/bt_ready/{universe}/{model}/{ticker}_{model}_bt.csv

    and run exactly the same strategy, but with an extra TimeReturn analyzer.
    """
    if strategy_cls is None:
        raise ValueError("Strategy class must be provided for returns extraction.")

    # 1. find the directory
    data_path = DATA_DIR / "bt_ready" / universe / model / f"{ticker}_{model}_bt.csv"
    if not data_path.exists():
        logger.debug(f"[ERROR] BT-ready file not found for {ticker} ({model}, {universe}) at {data_path}")
        return pd.Series([])

    data = CustomCSVData(
            dataname=str(data_path),
            dtformat="%Y-%m-%d",
            datetime=0,
            open=1,
            high=2,
            low=3,
            close=4,
            volume=5,
            pred=6,
            proba=7,
            headers=True,
        )


    # 2. set Cerebro
    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.broker.setcash(100000.0)
    cerebro.broker.setcommission(commission=0.001)

    # 3. add strategy
    cerebro.addstrategy(
        strategy_cls,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturns')

    # 4. execute strategy
    try:
        results = cerebro.run(runonce=False)
        returns_dict = results[0].analyzers.timereturns.get_analysis()
        returns_series = pd.Series(returns_dict)
        returns_series.index = pd.to_datetime(returns_series.index)
        return returns_series
    except Exception as e:
        logger.debug(f"[ERROR] Backtest run failed for {ticker} ({model}, {universe}) returns extraction: {e}")
        return pd.Series([])

def run_batch_backtests(
    model: str = "logreg",
    strategy_cls=MLProbStrategy,
    tickers=None,
    cash: float = 100000.0,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
    universe: str = "small",
):
    """
    I batch-run backtests for a list of tickers using the same model
    and strategy class, and return the results as a DataFrame.
    """
    if tickers is None:
        # If I do not pass a custom list, I fall back to the default small universe
        tickers = TICKERS

    rows = []

    for t in tickers:
        try:
            res = run_single_backtest(
                ticker=t,
                model=model,
                strategy_cls=strategy_cls,
                cash=cash,
                buy_threshold=buy_threshold,
                sell_threshold=sell_threshold,
                printlog=False,
                universe=universe,
            )
            rows.append(res)
            logger.debug(
                f"Completed backtest for {t} with model {model} "
                f"({strategy_cls.__name__}) in {universe} universe."
            )
        except Exception as e:
            # I catch exceptions so that one failed ticker does not stop the whole batch
            logger.debug(f"Error running backtest for {t} with model {model}: {e}")

    df = pd.DataFrame(rows)
    return df

def run_all_strategies():
    """
    I run four (model, strategy) combinations on the small universe:

        1) Logreg  + MLProbStrategy       → "Logreg (Prob Only)"
        2) Logreg  + MLProbTrendStrategy  → "Logreg (Prob + Trend)"
        3) GB  + MLProbStrategy       → "GB (Prob Only)"
        4) GB  + MLProbTrendStrategy  → "GB (Prob + Trend)"

    I concatenate all results into a single DataFrame and save it to:
        output/all_strategy_results.csv
    """
    combos = [
        ("logreg", MLProbStrategy,      "Logreg (Prob Only)"),
        ("logreg", MLProbTrendStrategy, "Logreg (Prob + Trend)"),
        ("gb", MLProbStrategy,      "GB (Prob Only)"),
        ("gb", MLProbTrendStrategy, "GB (Prob + Trend)"),
    ]

    all_results = []

    for model, strat_cls, combo_name in combos:
        logger.debug(f"\n=== Running combo: {combo_name} (model={model}) ===")
        df = run_batch_backtests(
            model=model,
            strategy_cls=strat_cls,
            tickers=None,        # I use the default small-universe tickers
            cash=100000.0,
            buy_threshold=0.55,
            sell_threshold=0.45,
            universe="small",
        )
        # I tag each row with its (model, strategy) combo name
        df["combo"] = combo_name
        all_results.append(df)

    # I combine all four DataFrames together
    all_df = pd.concat(all_results, ignore_index=True)

    # I save the full table to disk
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    out_path = output_dir / "all_strategy_results.csv"
    all_df.to_csv(out_path, index=False)

    logger.debug(f"\n=== Saved all strategy results to {out_path} ===")
    return all_df


def summarize_strategy_combos():
    """
    I read output/all_strategy_results.csv and compute an aggregate
    performance summary for each strategy combo.

    For every combo (e.g. "Logreg (Prob Only)") I calculate:
        - mean_return_pct  : average total return (%)
        - mean_sharpe      : average Sharpe ratio
        - mean_max_dd      : average maximum drawdown
        - mean_win_loss    : average win/loss ratio

    I sort the summary by (mean_sharpe DESC, mean_max_dd ASC) so that
    higher Sharpe and lower drawdown appear at the top.
    """
    path = Path("output/all_strategy_results.csv")
    df = pd.read_csv(path)

    summary = (
        df.groupby("combo")
          .agg(
              mean_return_pct=("return_pct", "mean"),
              mean_sharpe=("sharpe", "mean"),
              mean_max_dd=("max_drawdown", "mean"),
              mean_win_loss=("win_loss_ratio", "mean"),
          )
          .sort_values(["mean_sharpe", "mean_max_dd"], ascending=[False, True])
    )

    logger.debug("\n=== Strategy Combo Summary (small universe) ===")
    logger.debug(str(summary))

    return summary


def run_large_universe_top10_backtest(top10_path: str) -> pd.DataFrame:
    """Run backtests for the top-10 large-universe tickers and generate HTML reports.

    Loads the ticker list from ``top10_path``, runs ``MLProbStrategy`` on each
    using tight thresholds (buy > 0.51, sell < 0.49) to ensure enough trades
    for meaningful statistics, then ranks results by:

        1. Sharpe ratio (descending)
        2. Max drawdown (ascending)
        3. Total trades (descending)

    A QuantStats HTML report is generated for every ticker and saved under
    ``output/reports/large/``.

    Args:
        top10_path: Path to the CSV produced by ``build_and_select_top10()``,
                    containing at minimum a ``ticker`` column.

    Returns:
        DataFrame of all 10 tickers sorted by the ranking criteria above,
        also written to ``output/large_universe_top10_ranked.csv``.
    """
    df_top10 = pd.read_csv(top10_path)
    tickers = df_top10["ticker"].tolist()

    # I set tight thresholds to force the strategy to trade more frequently, 
    # ensuring non-zero trade counts for ranking and reporting purposes.
    big_df = run_batch_backtests(
        model="logreg",
        strategy_cls=MLProbStrategy,
        tickers=tickers,
        buy_threshold=0.51,   
        sell_threshold=0.49, 
        universe="large",
    )

    # 1. Calculate total trades for correct ranking
    big_df['total_trades'] = big_df['wins'].fillna(0) + big_df['losses'].fillna(0)
    
    # 2. Rank by three levels
    logger.debug("\n=== Final Ranking (Top10 Stocks, large universe) ===")
    ranked = big_df.sort_values(
        [            
            "sharpe",          # 2. Sharpe ratio (descending)
            "max_drawdown",     # 3. Max Drawdown (ascending)
            "total_trades"   # 1. Total trades (descending)
        ],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    # Save final ranked list
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "large_universe_top10_ranked.csv"
    ranked.to_csv(out_path, index=False)
    logger.debug(f"[SUMMARY] Ranked Top 10 saved to {out_path}")
    
    # ----------------------------------------------------
    # Generate HTML Reports for all 10 Ranked Stocks (Assignment Requirement)
    # ----------------------------------------------------
    logger.debug("\n=== Generating HTML Reports for all 10 Ranked Large Universe Stocks ===")
    strategy_cls = MLProbStrategy
    strategy_name = strategy_cls.__name__

    for _, row in ranked.iterrows():
        ticker = row['ticker']
        model = row['model']
        
        # Rerun single backtest to extract returns series
        returns = get_returns_series_from_single_backtest(
            ticker=ticker, 
            model=model, 
            strategy_cls=strategy_cls, 
            buy_threshold=0.51, 
            sell_threshold=0.49,
            universe="large"
        )
        
        if not returns.empty:
            generate_html_report(ticker, model, strategy_name, returns, universe="large")
            
    return ranked

# ----------------------------------------------------------------------
# HTML Report Generation
# ----------------------------------------------------------------------

def generate_html_report(ticker: str, model: str, strategy: str, returns: pd.Series, universe: str):
    """
    I use QuantStats to generate a detailed HTML report for a specific stock/model
    based on the time series of strategy returns.
    """
    report_output_dir = OUTPUT_DIR / "reports" / universe
    report_output_dir.mkdir(exist_ok=True, parents=True)
    
    report_path = report_output_dir / f"{ticker}_{model}_{strategy}_report.html"

    # QuantStats requires a clean daily frequency index and datetime index
    returns.index = pd.to_datetime(returns.index)
    returns = returns.asfreq('D').fillna(0) # Pad non-trading days with 0 returns

    try:
        qs.reports.html(
            returns, 
            title=f"Trading Strategy Report: {ticker} ({model} - {strategy})",
            output=str(report_path),
            download_data=True 
        )
        logger.debug(f"[REPORT] HTML report saved for {ticker} ({model}) at {report_path}")

    except Exception as e:
        logger.debug(f"[ERROR] Could not generate QuantStats report for {ticker}: {e}")


def generate_small_universe_reports(
    results_path: str = "output/all_strategy_results.csv",
    universe: str = "small",
):
    """
    For the SMALL universe, I generate 4 HTML reports in total:

        - Strategy 1: MLProbStrategy      (Prob Only)
        - Strategy 2: MLProbTrendStrategy (Prob + Trend)

    For each strategy, I:
        1) Read output/all_strategy_results.csv (from run_all_strategies())
        2) Filter rows with that strategy name
        3) Rank (ticker, model) by:
              - Sharpe (DESC, higher is better)
              - max_drawdown (ASC, smaller is better)
        4) Take the top-2 combos
        5) Rerun a backtest for each combo to get the daily returns series
        6) Feed the returns into QuantStats to build one HTML report.

    Final result: 2 strategies × 2 best stocks = 4 HTML reports.
    """
    logger.debug("\n=== Generating HTML Reports for Small Universe (2 strategies × 2 best stocks) ===")

    # 1. Load all small-universe strategy backtest results
    try:
        df = pd.read_csv(results_path)
    except FileNotFoundError:
        logger.debug(f"[ERROR] Strategy results not found at {results_path}. "
            f"Please run run_all_strategies() first.")
        return

    required_cols = {"ticker", "model", "strategy", "sharpe", "max_drawdown"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.debug(f"[ERROR] {results_path} is missing required columns: {missing}")
        return

    # 2. Two strategies: Prob Only / Prob + Trend
    strategy_configs = [
        ("MLProbStrategy",      MLProbStrategy),
        ("MLProbTrendStrategy", MLProbTrendStrategy),
    ]

    for strat_name, strat_cls in strategy_configs:
        logger.debug(f"\n--- Selecting top 2 combos for strategy = {strat_name} ---")

        strat_df = df[df["strategy"] == strat_name]
        if strat_df.empty:
            logger.debug(f"[WARN] No records found for strategy {strat_name}; skipping.")
            continue

        ranked = strat_df.sort_values(
            by=["sharpe", "max_drawdown"],
            ascending=[False, True],
        ).head(2)

        logger.debug(str(ranked[["ticker", "model", "sharpe", "max_drawdown"]]))

        for _, row in ranked.iterrows():
            ticker = row["ticker"]
            model = row["model"]

            logger.debug(f"[REPORT] {ticker} ({model}, {strat_name}) → generating QuantStats report")

            returns = get_returns_series_from_single_backtest(
                ticker=ticker,
                model=model,
                strategy_cls=strat_cls,
                buy_threshold=0.55,
                sell_threshold=0.45,
                universe=universe,
            )

            if returns.empty:
                logger.debug(f"[WARN] Empty returns for {ticker} ({model}, {strat_name}); skipping HTML.")
                continue

            generate_html_report(
                ticker=ticker,
                model=model,
                strategy=strat_name,
                returns=returns,
                universe=universe,
            )


# -------------------------------------------------------
# Main (Optional Manual Entry Point)
# -------------------------------------------------------
#
# This main block is intentionally disabled.
#
# The full pipeline (small + large universe) is executed through:
#     main.py
#
# That file calls:
#     - run_all_strategies()
#     - generate_small_universe_reports()
#     - run_large_universe_top10_backtest()
#
# Keeping a local main() section here allows optional manual debugging 
# or regeneration of small-universe strategy results without affecting 
# the official submission workflow.
#
# To manually run this module, change the flag below to True.
#

if __name__ == "__main__":

    ENABLE_MANUAL_RUN = False   # <-- set to True ONLY for debugging

    if ENABLE_MANUAL_RUN:
        OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

        print("\n[INFO] Running small-universe strategies manually...\n")
        df_all = run_all_strategies()
        print(df_all.head())

        print("\n[INFO] Generating HTML reports for small-universe top combos...\n")
        generate_small_universe_reports()

        print("\n[INFO] Manual execution complete.\n")

    else:
        # Main intentionally disabled for the official pipeline.
        print(
            "[INFO] This module is not intended to be run directly.\n"
            "       Please execute main.py to run the full project pipeline."
        )
