"""
Strategy implementations for backtesting using the backtesting.py library.

Available strategies:
- SmaCross: SMАクロス法 (Short/Long SMA crossover)
- DCA: 積立投資 (Dollar-Cost Averaging)
- NewHighBreakout: 新高値ブレイク法 (N-period high breakout)
- RsiStrategy: RSI逆張り法 (RSI mean reversion)
- BollingerBandBreakout: ボリンジャーバンドブレイクアウト法
- MacdCrossover: MACDクロス法

References:
- https://kernc.github.io/backtesting.py/doc/examples/Quick%20Start%20User%20Guide.html
"""
import math

from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd


# ---------------------------------------------------------------------------
# Indicator helper functions
# ---------------------------------------------------------------------------

def SMA(values: pd.Series, n: int) -> pd.Series:
    """Calculate the Simple Moving Average (SMA) of a series.

    Args:
        values: Price series.
        n: Window size.

    Returns:
        Rolling mean series of length equal to `values`.
    """
    return pd.Series(values).rolling(window=n).mean()


def EMA(values: pd.Series, n: int) -> pd.Series:
    """Calculate the Exponential Moving Average (EMA) of a series.

    Args:
        values: Price series.
        n: Span for the EMA.

    Returns:
        EMA series of length equal to `values`.
    """
    return pd.Series(values).ewm(span=n, adjust=False).mean()


def RSI(values: pd.Series, period: int = 14) -> pd.Series:
    """Calculate the Relative Strength Index (RSI).

    Args:
        values: Price series.
        period: Look-back period (default 14).

    Returns:
        RSI series in the range [0, 100].
    """
    series = pd.Series(values)
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def BollingerBands(
    values: pd.Series, n: int = 20, k: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands (middle, upper, lower).

    Args:
        values: Price series.
        n: Window size for the middle SMA.
        k: Number of standard deviations for the bands.

    Returns:
        Tuple of (middle, upper, lower) band series.
    """
    s = pd.Series(values)
    mid = s.rolling(n).mean()
    std = s.rolling(n).std()
    return mid, mid + k * std, mid - k * std


def MACD(
    values: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate MACD line, signal line, and histogram.

    Args:
        values: Price series.
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal line EMA period.

    Returns:
        Tuple of (macd_line, signal_line, histogram) series.
    """
    s = pd.Series(values)
    macd_line = EMA(s, fast) - EMA(s, slow)
    signal_line = EMA(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ---------------------------------------------------------------------------
# Strategy classes
# ---------------------------------------------------------------------------

class SmaCross(Strategy):
    """SMАクロス法: 短期SMAが長期SMAを上抜けで買い、下抜けで売り。

    Parameters:
        n1: 短期SMAの期間 (デフォルト: 10日)
        n2: 長期SMAの期間 (デフォルト: 30日)
    """

    # Strategy parameters — change these to tune the strategy
    n1: int = 10  # Short-term SMA period
    n2: int = 30  # Long-term SMA period

    def init(self):
        """Initialize SMA indicators."""
        # Short-term and long-term SMAs computed once for efficiency
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        """Generate buy/sell signals on each bar."""
        # Golden cross: short SMA crosses above long SMA → buy
        if crossover(self.sma1, self.sma2):  # type: ignore
            self.position.close()
            self.buy()
        # Dead cross: long SMA crosses above short SMA → sell
        elif crossover(self.sma2, self.sma1):  # type: ignore
            self.position.close()
            self.sell()


class DCA(Strategy):
    """積立投資 (Dollar-Cost Averaging): 毎週月曜日に固定額を買い付ける。

    Parameters:
        dca_amount: 1回の買付金額 (デフォルト: 10)
    """

    dca_amount: int = 10  # Fixed investment amount per trade

    def init(self):
        """Precompute day-of-week indicator."""
        self.day_of_week = self.I(
            lambda x: x, self.data.index.dayofweek, plot=False
        )
        self.data_length = len(self.data)

    def next(self):
        """Buy every Monday; close position at end of period."""
        if self.day_of_week[-1] == 1:  # Monday
            size = math.floor(self.dca_amount / self.data.Close[-1])  # type: ignore
            if size >= 1:
                self.buy(size=size)

        # Liquidate all holdings on the final bar
        if len(self.data.index) == self.data_length - 1:
            self.position.close()


class NewHighBreakout(Strategy):
    """新高値ブレイク法: 過去N日間の高値を更新したときにエントリー。

    エントリー条件:
        終値が過去 n_high 日間の最高値（前日時点）を上回ったとき買い。
    エグジット条件:
        ① 損切りライン（エントリー価格から stop_loss_pct% 下落）
        ② 利確ライン（エントリー価格から take_profit_pct% 上昇、0で無効）

    Parameters:
        n_high: 高値ブレイクを判定する期間・日数 (デフォルト: 52)
        stop_loss_pct: 損切り幅 [%] (デフォルト: 7)
        take_profit_pct: 利確幅 [%]、0で無効 (デフォルト: 20)
    """

    n_high: int = 52         # Look-back window for high detection
    stop_loss_pct: float = 7   # Stop-loss threshold in percent
    take_profit_pct: float = 20  # Take-profit threshold (0 = disabled)

    def init(self):
        """Compute rolling N-period high (shifted by 1 to avoid look-ahead)."""
        # shift(1) ensures today's close is not included in the reference high
        self.prev_high = self.I(
            lambda x: pd.Series(x).shift(1).rolling(self.n_high).max(),
            self.data.Close,
            name=f"High({self.n_high})",
        )

    def next(self):
        """Buy on breakout above the N-period high; manage stops."""
        price = self.data.Close[-1]
        ref_high = self.prev_high[-1]

        if not self.position:
            # Entry: today's close breaks above the reference high
            if ref_high and not pd.isna(ref_high) and price > ref_high:
                sl = price * (1 - self.stop_loss_pct / 100)
                tp = (
                    price * (1 + self.take_profit_pct / 100)
                    if self.take_profit_pct > 0
                    else None
                )
                self.buy(sl=sl, tp=tp)


class RsiStrategy(Strategy):
    """RSI逆張り法: RSIが売られ過ぎ水準で買い、買われ過ぎ水準で売り。

    エントリー条件:
        RSIが oversold_level を下回ったとき買い。
    エグジット条件:
        RSIが overbought_level を上回ったとき売り。

    Parameters:
        rsi_period: RSIの算出期間 (デフォルト: 14)
        oversold_level: 買いシグナルのRSI閾値 (デフォルト: 30)
        overbought_level: 売りシグナルのRSI閾値 (デフォルト: 70)
    """

    rsi_period: int = 14
    oversold_level: float = 30.0
    overbought_level: float = 70.0

    def init(self):
        """Compute RSI indicator."""
        self.rsi = self.I(
            RSI, self.data.Close, self.rsi_period, name="RSI"
        )

    def next(self):
        """Buy when RSI is oversold; sell when overbought."""
        rsi_val = self.rsi[-1]

        if not self.position:
            if rsi_val < self.oversold_level:
                self.buy()
        else:
            if rsi_val > self.overbought_level:
                self.position.close()


class BollingerBandBreakout(Strategy):
    """ボリンジャーバンドブレイクアウト法: 上バンドを上抜けで買い、下バンドを下抜けで売り。

    エントリー条件:
        終値が上バンドを上回ったとき買い（順張り）。
    エグジット条件:
        終値が中央線（SMA）を下回ったとき決済。

    Parameters:
        bb_period: ボリンジャーバンドのSMA期間 (デフォルト: 20)
        bb_std: バンド幅の標準偏差倍率 (デフォルト: 2.0)
    """

    bb_period: int = 20
    bb_std: float = 2.0

    def init(self):
        """Compute Bollinger Band indicators."""
        def _mid(close: pd.Series, period: int) -> pd.Series:
            return pd.Series(close).rolling(period).mean()

        def _upper(close: pd.Series, period: int, k: float) -> pd.Series:
            s = pd.Series(close)
            return s.rolling(period).mean() + k * s.rolling(period).std()

        def _lower(close: pd.Series, period: int, k: float) -> pd.Series:
            s = pd.Series(close)
            return s.rolling(period).mean() - k * s.rolling(period).std()

        self.bb_mid = self.I(_mid, self.data.Close, self.bb_period, name="BB_Mid")
        self.bb_upper = self.I(
            _upper, self.data.Close, self.bb_period, self.bb_std, name="BB_Upper"
        )
        self.bb_lower = self.I(
            _lower, self.data.Close, self.bb_period, self.bb_std, name="BB_Lower"
        )

    def next(self):
        """Buy on upper-band breakout; exit when price drops below midline."""
        price = self.data.Close[-1]

        if not self.position:
            # Breakout above the upper band → buy (momentum entry)
            if price > self.bb_upper[-1]:
                self.buy()
        else:
            # Exit when price falls back below the midline
            if price < self.bb_mid[-1]:
                self.position.close()


class MacdCrossover(Strategy):
    """MACDクロス法: MACDラインがシグナルラインを上抜けで買い、下抜けで売り。

    Parameters:
        macd_fast: MACDの短期EMA期間 (デフォルト: 12)
        macd_slow: MACDの長期EMA期間 (デフォルト: 26)
        macd_signal: シグナルラインのEMA期間 (デフォルト: 9)
    """

    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    def init(self):
        """Compute MACD line and signal line."""
        def _macd(
            close: pd.Series, fast: int, slow: int
        ) -> pd.Series:
            s = pd.Series(close)
            return (
                s.ewm(span=fast, adjust=False).mean()
                - s.ewm(span=slow, adjust=False).mean()
            )

        def _signal(
            close: pd.Series, fast: int, slow: int, signal_period: int
        ) -> pd.Series:
            s = pd.Series(close)
            macd = (
                s.ewm(span=fast, adjust=False).mean()
                - s.ewm(span=slow, adjust=False).mean()
            )
            return macd.ewm(span=signal_period, adjust=False).mean()

        self.macd = self.I(
            _macd, self.data.Close, self.macd_fast, self.macd_slow, name="MACD"
        )
        self.signal = self.I(
            _signal,
            self.data.Close,
            self.macd_fast,
            self.macd_slow,
            self.macd_signal,
            name="Signal",
        )

    def next(self):
        """Buy on MACD golden cross; sell on dead cross."""
        # MACD crosses above signal line → buy
        if crossover(self.macd, self.signal):  # type: ignore
            self.position.close()
            self.buy()
        # MACD crosses below signal line → sell
        elif crossover(self.signal, self.macd):  # type: ignore
            self.position.close()
            self.sell()