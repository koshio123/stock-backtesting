"""
Batch backtesting: apply a single strategy across many tickers and collect
the results into one summary table.

A failure on one ticker (delisted symbol, missing data, an exception raised
inside the strategy, ...) never aborts the batch — it is recorded as a
"skipped" or "error" row instead, so a run across thousands of tickers
always completes.
"""
from __future__ import annotations

import contextlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import backtesting.backtesting as _bt_module
import pandas as pd
from backtesting import Backtest, Strategy
from tqdm.auto import tqdm

from utils.data import get_stock_data

# (column label in the result table, key in the backtesting.py stats Series)
_RESULT_METRICS: list[tuple[str, str]] = [
    ("Return [%]", "Return [%]"),
    ("Buy & Hold Return [%]", "Buy & Hold Return [%]"),
    ("Return (Ann.) [%]", "Return (Ann.) [%]"),
    ("Sharpe Ratio", "Sharpe Ratio"),
    ("Sortino Ratio", "Sortino Ratio"),
    ("Calmar Ratio", "Calmar Ratio"),
    ("Max. Drawdown [%]", "Max. Drawdown [%]"),
    ("# Trades", "# Trades"),
    ("Win Rate [%]", "Win Rate [%]"),
    ("Profit Factor", "Profit Factor"),
    ("Expectancy [%]", "Expectancy [%]"),
    ("SQN", "SQN"),
]

_RESULT_COLUMNS = (
    ["Ticker", "Status"]
    + [label for label, _ in _RESULT_METRICS]
    + ["Start", "End", "Error"]
)


def strategy_params(strategy: type[Strategy], params: dict[str, Any]) -> dict[str, Any]:
    """Keep only the entries of `params` that `strategy` declares as class attributes.

    Lets a single PARAMS dict be reused across strategies without raising on
    unrelated keys (mirrors the filtering done in main.ipynb).
    """
    valid_keys = {
        k
        for k in vars(strategy)
        if not k.startswith("_") and k not in ("init", "next", "I", "buy", "sell")
    }
    return {k: v for k, v in params.items() if k in valid_keys}


def run_batch_backtest(
    tickers: list[str],
    strategy: type[Strategy],
    params: dict[str, Any] | None = None,
    *,
    start: str,
    end: str,
    cash: float = 10_000,
    commission: float = 0.002,
    min_bars: int = 100,
    max_workers: int = 8,
    cache_dir: str = "data",
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run `strategy` against every ticker and collect the results.

    Args:
        tickers: Ticker symbols to backtest (e.g. from `utils.universe`).
        strategy: A `backtesting.Strategy` subclass.
        params: Strategy parameters; keys not used by `strategy` are ignored.
        start: Backtest start date ("YYYY-MM-DD").
        end: Backtest end date ("YYYY-MM-DD").
        cash: Initial cash per ticker.
        commission: Commission rate (e.g. 0.002 for 0.2%).
        min_bars: Minimum number of price bars required to run a backtest;
            tickers with less history are marked "skipped".
        max_workers: Number of concurrent fetch/backtest threads. Data
            fetching is network I/O-bound, so this can safely exceed the
            CPU count; keep it moderate to avoid Yahoo Finance rate limits.
        cache_dir: Directory used by `get_stock_data` for CSV caching.
        show_progress: Display a tqdm progress bar.

    Returns:
        One row per ticker, sorted by ticker, with a "Status" column
        ("ok" / "skipped" / "error") and, for successful runs, the key
        performance metrics. Failures are captured in "Error" rather than
        raised.
    """
    params = params or {}

    # get_stock_data logs each fetch/cache hit via print(), and backtesting.py
    # renders its own per-run tqdm bar; across thousands of tickers both would
    # drown out the notebook, so silence them for the whole batch (a single
    # swap around the pool, not one per ticker — the underlying globals are
    # process-wide and unsafe to toggle concurrently from worker threads).
    # Progress is reported by the outer tqdm bar instead.
    with contextlib.redirect_stdout(io.StringIO()), _quiet_backtest_progress():
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _run_one,
                    ticker,
                    strategy,
                    params,
                    start=start,
                    end=end,
                    cash=cash,
                    commission=commission,
                    min_bars=min_bars,
                    cache_dir=cache_dir,
                ): ticker
                for ticker in tickers
            }
            completed = as_completed(futures)
            if show_progress:
                completed = tqdm(completed, total=len(futures), desc=strategy.__name__, file=sys.stderr)
            rows = [future.result() for future in completed]

    return (
        pd.DataFrame(rows)
        .reindex(columns=_RESULT_COLUMNS)
        .sort_values("Ticker")
        .reset_index(drop=True)
    )


@contextlib.contextmanager
def _quiet_backtest_progress():
    """Temporarily disable backtesting.py's internal tqdm bars.

    ``Backtest.run()``/``optimize()`` render their own progress bar via a
    module-level ``_tqdm`` reference; one per ticker would otherwise stack
    up beneath the batch's own progress bar.
    """
    original = _bt_module._tqdm
    _bt_module._tqdm = lambda seq, **_: seq
    try:
        yield
    finally:
        _bt_module._tqdm = original


def _run_one(
    ticker: str,
    strategy: type[Strategy],
    params: dict[str, Any],
    *,
    start: str,
    end: str,
    cash: float,
    commission: float,
    min_bars: int,
    cache_dir: str,
) -> dict[str, Any]:
    """Fetch data and run one backtest, returning a result row. Never raises."""
    row: dict[str, Any] = {"Ticker": ticker, "Status": "ok", "Error": ""}
    try:
        data = get_stock_data(ticker, start=start, end=end, cache_dir=cache_dir)
        if len(data) < min_bars:
            row["Status"] = "skipped"
            row["Error"] = f"insufficient data ({len(data)} bars < {min_bars})"
            return row

        bt = Backtest(
            data=data,
            strategy=strategy,
            cash=cash,
            commission=commission,
            finalize_trades=True,
        )
        stats = bt.run(**strategy_params(strategy, params))

        for label, key in _RESULT_METRICS:
            row[label] = stats.get(key)
        row["Start"] = data.index.min().date()
        row["End"] = data.index.max().date()
    except Exception as exc:  # noqa: BLE001 - one bad ticker must not abort the batch
        row["Status"] = "error"
        row["Error"] = f"{type(exc).__name__}: {exc}"
    return row
