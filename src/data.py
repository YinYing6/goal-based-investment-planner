"""
Loading price data and turning it into monthly returns.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, START_DATE, UNIVERSE


def download_prices(tickers=None, start=START_DATE, end=None, refresh=False) -> pd.DataFrame:
    """
    Daily adjusted close prices (dividends included) from Yahoo Finance.
    Cached to data/prices.csv so we don't re-download every time.
    """
    tickers = list(tickers or UNIVERSE.keys())
    cache = Path(DATA_DIR) / "prices.csv"

    fresh = cache.exists() and (time.time() - cache.stat().st_mtime) < 24 * 3600   # re-download once a day
    if fresh and not refresh:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers).issubset(prices.columns):
            return prices[tickers].loc[start:end]

    try:
        import yfinance as yf  # imported here so the rest of the project works without it
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        prices = prices[tickers].dropna(how="all")
        if prices.empty:
            raise ValueError("Yahoo Finance returned no data")
    except Exception:
        if cache.exists():                                   # offline or blocked: use the last saved prices
            old = pd.read_csv(cache, index_col=0, parse_dates=True)
            if set(tickers).issubset(old.columns):
                return old[tickers].loc[start:end]
        raise

    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices


def to_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Month-end prices -> monthly returns, indexed by period (e.g. 2008-10)."""
    monthly = prices.resample("ME").last()
    rets = monthly.pct_change().dropna(how="all")
    rets.index = rets.index.to_period("M")
    return rets.dropna()  # keep only months where every asset has data


def demo_returns(n_years=15, seed=42) -> pd.DataFrame:
    """
    Fake monthly returns with realistic-ish parameters, for testing offline.
    Same column names as the real universe.
    """
    rng = np.random.default_rng(seed)
    params = {  # annual (mean, vol)
        "SPY": (0.09, 0.15), "IWM": (0.09, 0.20), "EFA": (0.06, 0.16), "EEM": (0.06, 0.22),
        "AGG": (0.03, 0.04), "TLT": (0.04, 0.13), "GLD": (0.06, 0.16), "VNQ": (0.07, 0.21),
    }
    n = n_years * 12
    idx = pd.period_range("2010-01", periods=n, freq="M")
    market = rng.normal(0, 1, n)  # common shock -> equities are correlated
    data = {}
    for t, (mu, vol) in params.items():
        beta = 0.7 if UNIVERSE[t][1] in ("Equity", "Real Estate") else 0.0
        z = beta * market + np.sqrt(1 - beta**2) * rng.normal(0, 1, n)
        data[t] = (1 + mu) ** (1 / 12) - 1 + vol / np.sqrt(12) * z
    return pd.DataFrame(data, index=idx)
