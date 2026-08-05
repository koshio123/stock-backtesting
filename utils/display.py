"""
Result display utilities for backtesting output.

Provides human-readable, structured summaries of backtesting.py stats objects.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------

# (label, stats_key, format_string)
_SUMMARY_METRICS: list[tuple[str, str, str]] = [
    # Period
    ("開始日",                  "Start",                      "{}"),
    ("終了日",                  "End",                        "{}"),
    ("保有期間",                "Duration",                   "{}"),
    ("エクスポージャー時間",    "Exposure Time [%]",          "{:.1f}%"),
    # Returns
    ("最終資産",                "Equity Final [$]",           "{:,.0f}"),
    ("最高資産",                "Equity Peak [$]",            "{:,.0f}"),
    ("総リターン",              "Return [%]",                 "{:+.2f}%"),
    ("バイ＆ホールドリターン",  "Buy & Hold Return [%]",      "{:+.2f}%"),
    ("年率リターン",            "Return (Ann.) [%]",          "{:+.2f}%"),
    ("年率ボラティリティ",      "Volatility (Ann.) [%]",      "{:.2f}%"),
    # Risk metrics
    ("シャープレシオ",          "Sharpe Ratio",               "{:.3f}"),
    ("ソルティノレシオ",        "Sortino Ratio",              "{:.3f}"),
    ("カルマーレシオ",          "Calmar Ratio",               "{:.3f}"),
    ("最大ドローダウン",        "Max. Drawdown [%]",          "{:.2f}%"),
    ("平均ドローダウン",        "Avg. Drawdown [%]",          "{:.2f}%"),
    ("最大ドローダウン期間",    "Max. Drawdown Duration",     "{}"),
    # Trade statistics
    ("総トレード数",            "# Trades",                   "{:,}"),
    ("勝率",                    "Win Rate [%]",               "{:.1f}%"),
    ("最良トレード",            "Best Trade [%]",             "{:+.2f}%"),
    ("最悪トレード",            "Worst Trade [%]",            "{:+.2f}%"),
    ("平均トレード損益",        "Avg. Trade [%]",             "{:+.2f}%"),
    ("最長保有期間",            "Max. Trade Duration",        "{}"),
    ("平均保有期間",            "Avg. Trade Duration",        "{}"),
    ("プロフィットファクター",  "Profit Factor",              "{:.3f}"),
    ("期待値",                  "Expectancy [%]",             "{:+.2f}%"),
    ("SQN",                     "SQN",                        "{:.3f}"),
]


def _fmt(value: Any, fmt: str) -> str:
    """Format a single metric value, gracefully handling NaN/None.

    Args:
        value: The raw value from stats.
        fmt: Format string with a single placeholder.

    Returns:
        Formatted string, or "N/A" if value is unavailable.
    """
    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass
    if value is None:
        return "N/A"
    try:
        return fmt.format(value)
    except (ValueError, TypeError):
        return str(value)


def format_stats(stats: pd.Series, strategy_name: str = "") -> pd.DataFrame:
    """Convert backtesting.py stats into a human-readable DataFrame.

    Args:
        stats: The pd.Series returned by ``Backtest.run()``.
        strategy_name: Optional strategy name shown in the header column.

    Returns:
        DataFrame with columns ["指標", "値"] suitable for display.
    """
    rows: list[dict[str, str]] = []
    for label, key, fmt in _SUMMARY_METRICS:
        value = stats.get(key, None)
        rows.append({"指標": label, "値": _fmt(value, fmt)})

    df = pd.DataFrame(rows)
    if strategy_name:
        df.columns = pd.Index(["指標", strategy_name])
    return df


def compare_stats(
    results: dict[str, pd.Series],
) -> pd.DataFrame:
    """Compare backtesting results for multiple strategies side by side.

    Args:
        results: Mapping of strategy name → stats Series.

    Returns:
        DataFrame with one column per strategy and one row per metric.
    """
    frames: list[pd.DataFrame] = []
    for name, stats in results.items():
        df = format_stats(stats, strategy_name=name)
        frames.append(df.set_index("指標"))

    combined = pd.concat(frames, axis=1)
    combined.index.name = "指標"
    return combined


# ---------------------------------------------------------------------------
# Batch-backtest summaries
# ---------------------------------------------------------------------------

def summarize_batch(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a batch backtest result table into a headline overview.

    Args:
        results: Output of ``utils.batch.run_batch_backtest``.

    Returns:
        DataFrame with columns ["指標", "値"].
    """
    ok = results[results["Status"] == "ok"]
    returns = ok["Return [%]"].dropna()
    positive = int((returns > 0).sum())

    rows: list[tuple[str, str]] = [
        ("対象銘柄数", f"{len(results):,}"),
        ("バックテスト成功", f"{len(ok):,}"),
        ("データ不足でスキップ", f"{int((results['Status'] == 'skipped').sum()):,}"),
        ("取得・実行エラー", f"{int((results['Status'] == 'error').sum()):,}"),
    ]
    if len(returns):
        rows += [
            ("プラスリターン銘柄", f"{positive:,} / {len(returns):,} ({positive / len(returns) * 100:.1f}%)"),
            ("平均リターン", f"{returns.mean():+.2f}%"),
            ("中央値リターン", f"{returns.median():+.2f}%"),
            ("最高リターン", f"{returns.max():+.2f}%"),
            ("最低リターン", f"{returns.min():+.2f}%"),
            ("平均シャープレシオ", _fmt(ok["Sharpe Ratio"].mean(), "{:.3f}")),
        ]
    return pd.DataFrame(rows, columns=["指標", "値"])


def top_n(
    results: pd.DataFrame,
    n: int = 20,
    by: str = "Return [%]",
    ascending: bool = False,
) -> pd.DataFrame:
    """Return the top/bottom N successfully-backtested tickers ranked by a metric.

    Args:
        results: Output of ``utils.batch.run_batch_backtest``.
        n: Number of rows to return.
        by: Column to rank by.
        ascending: Sort ascending (bottom-N) instead of descending (top-N).

    Returns:
        The N highest (or lowest) ranked rows, successful runs only.
    """
    ok = results[results["Status"] == "ok"].dropna(subset=[by])
    return ok.sort_values(by, ascending=ascending).head(n).reset_index(drop=True)


def style_batch_table(results: pd.DataFrame):
    """Style a batch-results table for display: colored returns, formatted numbers.

    Args:
        results: A batch results table (e.g. from ``top_n``).

    Returns:
        A pandas Styler ready to display in a notebook.
    """
    pct_cols = [c for c in results.columns if "%" in c]
    ratio_cols = [
        c for c in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Profit Factor", "SQN")
        if c in results.columns
    ]

    fmt = {c: "{:+.2f}" for c in pct_cols}
    fmt.update({c: "{:.3f}" for c in ratio_cols})
    if "# Trades" in results.columns:
        fmt["# Trades"] = "{:,.0f}"

    styled = results.style.hide(axis="index")
    if pct_cols:
        styled = styled.map(_color_pnl, subset=pct_cols)
    return styled.format(fmt, na_rep="N/A")


def _color_pnl(value: Any) -> str:
    """Color positive values green, negative values red (batch table helper)."""
    try:
        if value > 0:
            return "color: green; font-weight: bold"
        if value < 0:
            return "color: red; font-weight: bold"
    except TypeError:
        pass
    return ""


def _use_japanese_font(plt) -> None:
    """Pick the first available Japanese-capable font, if any (else leave default).

    matplotlib's default fonts have no CJK glyphs, which renders Japanese
    axis/legend text as blank boxes. Try common Japanese fonts across
    platforms; harmless no-op if none are installed.
    """
    import matplotlib.font_manager as fm

    installed = {f.name for f in fm.fontManager.ttflist}
    candidates = [
        "Hiragino Sans", "Yu Gothic", "Meiryo",
        "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "TakaoGothic",
    ]
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            return


def plot_return_distribution(results: pd.DataFrame, bins: int = 50):
    """Plot a histogram of per-ticker total returns from a batch backtest.

    Args:
        results: Output of ``utils.batch.run_batch_backtest``.
        bins: Number of histogram bins.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    _use_japanese_font(plt)
    returns = results.loc[results["Status"] == "ok", "Return [%]"].dropna()

    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.hist(returns, bins=bins, color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.5)
    ax.axvline(0, color="#898781", linewidth=1, linestyle="--")
    ax.axvline(
        returns.median(),
        color="#eb6834",
        linewidth=1.5,
        label=f"中央値 {returns.median():+.2f}%",
    )

    ax.set_xlabel("総リターン [%]", color="#0b0b0b")
    ax.set_ylabel("銘柄数", color="#0b0b0b")
    ax.set_title("銘柄別リターン分布", color="#0b0b0b")
    ax.tick_params(colors="#52514e")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor="#0b0b0b")
    fig.tight_layout()
    return fig


def print_stats(stats: pd.Series, strategy_name: str = "") -> None:
    """Print a clean summary table to stdout.

    Args:
        stats: The pd.Series returned by ``Backtest.run()``.
        strategy_name: Optional label for the value column header.
    """
    df = format_stats(stats, strategy_name=strategy_name or "値")
    # Determine column widths
    w0 = max(df.iloc[:, 0].str.len().max(), len("指標")) + 2
    w1 = max(df.iloc[:, 1].str.len().max(), len(df.columns[1])) + 2
    sep = "+" + "-" * w0 + "+" + "-" * w1 + "+"
    header = f"| {'指標':<{w0-1}}| {df.columns[1]:<{w1-1}}|"
    print(sep)
    print(header)
    print(sep)
    for _, row in df.iterrows():
        print(f"| {row.iloc[0]:<{w0-1}}| {row.iloc[1]:<{w1-1}}|")
    print(sep)
