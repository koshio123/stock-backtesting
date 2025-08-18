"""
Strategy implementations for backtesting using the backtesting.py library.
References:
- https://kernc.github.io/backtesting.py/doc/examples/Quick%20Start%20User%20Guide.html
"""
import math

from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd


def SMA(values, n):
    """Calculate the Simple Moving Average (SMA) of a series."""
    return pd.Series(values).rolling(window=n).mean()


class SmaCross(Strategy):
    """Strategy that uses two Simple Moving Averages (SMA) to generate buy/sell signals."""
    
    def init(self):
        # Initialize two SMAs with different periods
        self.sma1 = self.I(SMA, self.data.Close, 10)  # Short-term SMA
        self.sma2 = self.I(SMA, self.data.Close, 30)  # Long-term SMA

    def next(self):
        # If sma1 crosses above sma2, close any existing
        # short trades, and buy the asset
        if crossover(self.sma1, self.sma2):  # type: ignore
            self.position.close()
            self.buy()

        # Else, if sma1 crosses below sma2, close any existing
        # long trades, and sell the asset
        elif crossover(self.sma2, self.sma1):  # type: ignore
            self.position.close()
            self.sell()


class DCA(Strategy):
    """Dollar-Cost Averaging (DCA) strategy."""
    
    def init(self):
        self.dca_amount = 10  # Amount to invest each time
        self.day_of_week = self.I(lambda x: x, self.data.index.dayofweek, plot=False)
        self.data_length = len(self.data)

    def next(self):
        # Buy a fixed amount of the asset at each step
        if self.day_of_week[-1] == 1:  # Assuming DCA on Mondays
            self.buy(size=math.floor(self.dca_amount / self.data.Close[-1]))  # type: ignore

        # Sell at the end of the period
        if len(self.data.index) == self.data_length - 1:
            print(f"Final sell at end of period: {self.data.Close[-1]}, size: {self.position.size}")
            self.sell(size=self.position.size)