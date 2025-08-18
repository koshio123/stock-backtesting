# Stock Backtesting

A Python-based stock trading strategy backtesting environment that allows you to test and analyze trading strategies using historical market data.

## Features

- Historical data analysis and visualization
- Performance metrics calculation
- Support for custom indicators and signals

## Installation

1. Clone the repository:
```bash
git clone https://github.com/koshio123/stock-backtesting.git
cd stock-backtesting
```

2. Install dependencies using uv:
```bash
uv sync
```

## Usage

The main entry point is `main.ipynb`, a Jupyter notebook that contains the backtesting implementation and examples. To run the notebook:

```bash
jupyter notebook main.ipynb
```

Or open the notebook directly in VS Code using the Jupyter extension.

## Data Sources

The project primarily uses [yfinance](https://github.com/ranaroussi/yfinance) to fetch historical market data from Yahoo Finance. This provides access to:
- Stock price data
- Company information
- Market indicators
- Real-time and historical quotes