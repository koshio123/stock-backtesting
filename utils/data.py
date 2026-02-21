"""
Data fetching and caching utilities for stock data.
"""
import os
import pandas as pd
import yfinance as yf
from pandas import DatetimeIndex


def get_stock_data(ticker: str, start: str, end: str, cache_dir: str = "data", force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch or load cached stock data from CSV.
    Only fetches missing date ranges if cache is incomplete.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'GOOG', '7203.T')
        start (str): Start date in 'YYYY-MM-DD' format
        end (str): End date in 'YYYY-MM-DD' format
        cache_dir (str): Directory to store cached CSV files
        force_refresh (bool): Force fetch from yfinance, bypassing cache
    
    Returns:
        pd.DataFrame: OHLCV data with DatetimeIndex
    """
    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)
    
    # Create cache file path (replace dots with underscores for filename)
    cache_file = os.path.join(cache_dir, f"{ticker.replace('.', '_')}.csv")
    
    # Convert date strings to datetime for comparison
    start_date = pd.to_datetime(start)
    end_date = pd.to_datetime(end)
    
    # Check if valid cache exists with full date range
    if not force_refresh and os.path.exists(cache_file):
        cached_data = pd.read_csv(cache_file, index_col='Date', parse_dates=True)
        # Normalize timezone-aware index (e.g. +09:00 for JP stocks) to tz-naive UTC dates
        cached_data.index = _strip_timezone(cached_data.index)
        cached_start = cached_data.index.min()
        cached_end = cached_data.index.max()
        
        # If cache covers the requested date range, use it
        if cached_start <= start_date and cached_end >= end_date - pd.Timedelta(days=1):
            print(f"Loading {ticker} from cache: {cache_file}")
            return cached_data.loc[start_date:end_date]
        
        # Cache is incomplete - fetch only missing dates
        print(f"Cache incomplete for {ticker} (cached: {cached_start.date()} to {cached_end.date()}, "
              f"requested: {start_date.date()} to {end_date.date()}). Fetching missing dates...")
        
        all_data = cached_data.copy()
        
        # Fetch missing data before cache start
        if start_date < cached_start:
            print(f"  Fetching {ticker} from {start} to {cached_start.date()}...")
            ticker_obj = yf.Ticker(ticker)
            before_data = ticker_obj.history(interval='1d', start=start, end=cached_start)
            if not before_data.empty:
                before_data.index = _strip_timezone(before_data.index)
                all_data = pd.concat([before_data, all_data]).drop_duplicates()
            else:
                print(f"  No data returned for {ticker} before {cached_start.date()}.")
        
        # Fetch missing data after cache end
        if  cached_end < end_date - pd.Timedelta(days=1):
            print(f"  Fetching {ticker} from {cached_end.date()} to {end}...")
            ticker_obj = yf.Ticker(ticker)
            after_data = ticker_obj.history(interval='1d', start=cached_end, end=end)
            if not after_data.empty:
                after_data.index = _strip_timezone(after_data.index)
                all_data = pd.concat([all_data, after_data]).drop_duplicates()
            else:
                print(f"  No data returned for {ticker} after {cached_end.date()}.")
        
        # Save updated cache
        all_data.to_csv(cache_file)
        print(f"Updated cache for {ticker}: {cache_file}")
        
        return all_data.loc[start_date:end_date]
    
    # Fetch full range if not cached
    print(f"Fetching {ticker} from yfinance (start={start}, end={end})...")
    ticker_obj = yf.Ticker(ticker)
    data = ticker_obj.history(interval='1d', start=start, end=end)
    
    if data.empty:
        raise ValueError(f"No data found for {ticker} between {start} and {end}")
    
    # Normalize timezone-aware index to tz-naive UTC dates
    data.index = _strip_timezone(data.index)
    
    # Save to cache
    data.to_csv(cache_file)
    print(f"Saved {ticker} to cache: {cache_file}")
    
    return data


def get_multiple_stocks(tickers: list[str], start: str, end: str, cache_dir: str = "data", force_refresh: bool = False) -> dict[str, pd.DataFrame]:
    """
    Fetch or load cached data for multiple stocks.
    
    Args:
        tickers (list): List of stock ticker symbols
        start (str): Start date in 'YYYY-MM-DD' format
        end (str): End date in 'YYYY-MM-DD' format
        cache_dir (str): Directory to store cached CSV files
        force_refresh (bool): Force fetch from yfinance, bypassing cache
    
    Returns:
        dict: Dictionary with ticker as key and DataFrame as value
    """
    return {ticker: get_stock_data(ticker, start, end, cache_dir, force_refresh) for ticker in tickers}


def clear_cache(ticker: str | None = None, cache_dir: str = "data") -> None:
    """
    Clear cached CSV files.
    
    Args:
        ticker (str, optional): Specific ticker to clear. If None, clears all cache.
        cache_dir (str): Directory containing cached files
    """
    if ticker:
        cache_file = os.path.join(cache_dir, f"{ticker.replace('.', '_')}.csv")
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"Cleared cache for {ticker}")
    else:
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            print(f"Cleared all cache in {cache_dir}")


def _strip_timezone(index: DatetimeIndex) -> DatetimeIndex:
    """Strip timezone info from a DatetimeIndex, normalizing to midnight."""
    if index.tz is not None:
        return index.tz_localize(None).normalize()
    return index
