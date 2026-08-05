"""
Ticker universe utilities: build the full list of tradable stock tickers
for the US market (NASDAQ / NYSE / AMEX) and the Japanese market (TSE),
suitable for batch backtesting.

Sources:
- US:  NASDAQ Trader symbol directory (nasdaqlisted.txt / otherlisted.txt)
       https://www.nasdaqtrader.com/trader.aspx?id=symboldirdefs
- JP:  JPX-listed issues list (data_j.xls)
       https://www.jpx.co.jp/markets/statistics-equities/misc/01.html
"""
import os

import pandas as pd

_US_NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
_US_OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
_JP_LISTED_URL = (
    "https://www.jpx.co.jp/markets/statistics-equities/misc/"
    "tvdivq0000001vg2-att/data_j.xls"
)

# JPX market categories that represent regular domestic common stocks
# (excludes ETF/ETN, REIT, PRO Market, and foreign-stock listings).
_JP_DOMESTIC_MARKETS = {"プライム（内国株式）", "スタンダード（内国株式）", "グロース（内国株式）"}

# NASDAQ Trader security names for SPAC warrants/units/rights, not common stock.
_US_NON_COMMON_STOCK_RE = r"(?i)\b(?:warrants?|units?|rights?)\b"


def get_us_tickers(
    *, include_etfs: bool = False, cache_dir: str = "data", force_refresh: bool = False
) -> list[str]:
    """Fetch all NASDAQ/NYSE/AMEX-listed ticker symbols.

    Args:
        include_etfs: If True, keep ETFs in addition to common stocks.
        cache_dir: Directory used to cache the raw symbol directory.
        force_refresh: Bypass the cache and re-download.

    Returns:
        Sorted list of ticker symbols usable with yfinance (e.g. "AAPL").
    """
    cache_file = os.path.join(cache_dir, "universe_us.csv")
    df = _load_or_fetch_csv(
        cache_file,
        force_refresh,
        lambda: pd.concat(
            [_read_nasdaq_listed(), _read_other_listed()], ignore_index=True
        ),
    )

    df = df[df["test_issue"] == "N"]
    if not include_etfs:
        df = df[df["etf"] == "N"]

    # Drop non-common-stock listings (SPAC warrants/units/rights) — identifiable
    # only by name, since their symbols look like ordinary tickers.
    df = df[~df["name"].str.contains(_US_NON_COMMON_STOCK_RE, regex=True, na=False)]

    # Keep plain alphabetic symbols; anything else yfinance can't resolve.
    tickers = df["symbol"].astype(str).str.strip()
    tickers = tickers[tickers.str.fullmatch(r"[A-Z]+")]

    return sorted(tickers.unique().tolist())


def get_jp_tickers(
    *, cache_dir: str = "data", force_refresh: bool = False
) -> list[str]:
    """Fetch all TSE-listed domestic common-stock ticker symbols.

    Args:
        cache_dir: Directory used to cache the raw listed-issues file.
        force_refresh: Bypass the cache and re-download.

    Returns:
        Sorted list of ticker symbols usable with yfinance (e.g. "7203.T").
    """
    cache_file = os.path.join(cache_dir, "universe_jp.csv")
    df = _load_or_fetch_csv(cache_file, force_refresh, _read_jpx_listed)

    df = df[df["market"].isin(_JP_DOMESTIC_MARKETS)]
    codes = df["code"].astype(str).str.strip()

    return sorted((codes + ".T").unique().tolist())


def get_all_tickers(
    *,
    include_us: bool = True,
    include_jp: bool = True,
    include_etfs: bool = False,
    cache_dir: str = "data",
    force_refresh: bool = False,
) -> list[str]:
    """Fetch the combined US + JP ticker universe.

    Args:
        include_us: Include NASDAQ/NYSE/AMEX tickers.
        include_jp: Include TSE tickers.
        include_etfs: Include ETFs in the US universe.
        cache_dir: Directory used to cache the raw source files.
        force_refresh: Bypass the cache and re-download.

    Returns:
        Sorted list of ticker symbols (US tickers first, then JP).
    """
    tickers: list[str] = []
    if include_us:
        tickers += get_us_tickers(
            include_etfs=include_etfs, cache_dir=cache_dir, force_refresh=force_refresh
        )
    if include_jp:
        tickers += get_jp_tickers(cache_dir=cache_dir, force_refresh=force_refresh)
    return tickers


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_or_fetch_csv(
    cache_file: str, force_refresh: bool, fetch_fn
) -> pd.DataFrame:
    """Return a cached CSV as a DataFrame, fetching and saving it if needed."""
    if not force_refresh and os.path.exists(cache_file):
        return pd.read_csv(cache_file, dtype=str, keep_default_na=False)

    df = fetch_fn()
    os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
    df.to_csv(cache_file, index=False)
    return df


def _read_nasdaq_listed() -> pd.DataFrame:
    """Download and normalize the NASDAQ-listed symbol directory."""
    raw = pd.read_csv(_US_NASDAQ_URL, sep="|")
    raw = raw[raw["Symbol"].notna()][:-1]  # drop the "File Creation Time" footer row
    return pd.DataFrame(
        {
            "symbol": raw["Symbol"],
            "name": raw["Security Name"],
            "etf": raw["ETF"],
            "test_issue": raw["Test Issue"],
        }
    )


def _read_other_listed() -> pd.DataFrame:
    """Download and normalize the NYSE/AMEX-listed symbol directory."""
    raw = pd.read_csv(_US_OTHER_URL, sep="|")
    raw = raw[raw["ACT Symbol"].notna()][:-1]  # drop the "File Creation Time" footer row
    return pd.DataFrame(
        {
            "symbol": raw["ACT Symbol"],
            "name": raw["Security Name"],
            "etf": raw["ETF"],
            "test_issue": raw["Test Issue"],
        }
    )


def _read_jpx_listed() -> pd.DataFrame:
    """Download and normalize the JPX-listed issues spreadsheet."""
    raw = pd.read_excel(_JP_LISTED_URL)
    return pd.DataFrame(
        {
            "code": raw["コード"].astype(str),
            "name": raw["銘柄名"],
            "market": raw["市場・商品区分"],
        }
    )
