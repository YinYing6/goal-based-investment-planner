"""
Risk and return measures (cleaned-up version of the course's edhec_risk_kit).
Every function works on a Series (one asset) or a DataFrame (one column per asset).
Notes-section numbers refer to the course notes doc.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------- Returns & volatility (sections 3-5) ----------
def annualize_rets(r, periods_per_year=12):
    """Geometric average return, annualized: [prod(1+r)]^(k/n) - 1"""
    n = r.shape[0]
    return (1 + r).prod() ** (periods_per_year / n) - 1


def annualize_vol(r, periods_per_year=12):
    """Sample standard deviation x sqrt(k)"""
    return r.std() * np.sqrt(periods_per_year)


def sharpe_ratio(r, riskfree_rate=0.03, periods_per_year=12):
    """Annualized excess return / annualized vol (risk-free converted per period, section 11)"""
    rf_per_period = (1 + riskfree_rate) ** (1 / periods_per_year) - 1
    excess = r - rf_per_period
    return annualize_rets(excess, periods_per_year) / annualize_vol(r, periods_per_year)


# ---------- Drawdown (section 8) ----------
def drawdown(r: pd.Series, start=1000) -> pd.DataFrame:
    """Wealth index, previous peak, and % drawdown for ONE return series."""
    wealth = start * (1 + r).cumprod()
    peaks = wealth.cummax()
    return pd.DataFrame({"Wealth": wealth, "Previous Peak": peaks,
                         "Drawdown": (wealth - peaks) / peaks})


def max_drawdown(r):
    if isinstance(r, pd.DataFrame):
        return r.aggregate(max_drawdown)
    return drawdown(r)["Drawdown"].min()


# ---------- Shape of the distribution (section 9) ----------
def skewness(r):
    dm = r - r.mean()
    return (dm**3).mean() / r.std(ddof=0) ** 3


def kurtosis(r):
    dm = r - r.mean()
    return (dm**4).mean() / r.std(ddof=0) ** 4


# ---------- Downside risk (section 10) ----------
def semideviation(r):
    """Std of the negative returns only."""
    if isinstance(r, pd.DataFrame):
        return r.aggregate(semideviation)
    return r[r < 0].std(ddof=0)


def var_historic(r, level=5):
    """Loss at the `level` percentile, reported as a positive number."""
    if isinstance(r, pd.DataFrame):
        return r.aggregate(var_historic, level=level)
    return -np.percentile(r, level)


def cvar_historic(r, level=5):
    """Average loss in the months worse than VaR (positive number)."""
    if isinstance(r, pd.DataFrame):
        return r.aggregate(cvar_historic, level=level)
    beyond = r <= -var_historic(r, level)
    return -r[beyond].mean()


def var_gaussian(r, level=5, modified=False):
    """Parametric VaR; modified=True applies the Cornish-Fisher adjustment."""
    z = norm.ppf(level / 100)
    if modified:
        s, k = skewness(r), kurtosis(r)
        z = (z + (z**2 - 1) * s / 6
               + (z**3 - 3 * z) * (k - 3) / 24
               - (2 * z**3 - 5 * z) * s**2 / 36)
    return -(r.mean() + z * r.std(ddof=0))


# ---------- One table with everything ----------
def summary_stats(r: pd.DataFrame, riskfree_rate=0.03, periods_per_year=12) -> pd.DataFrame:
    """One row per asset; return/vol/Sharpe annualized, VaR/CVaR are monthly."""
    return pd.DataFrame({
        "Ann. Return": annualize_rets(r, periods_per_year),
        "Ann. Vol": annualize_vol(r, periods_per_year),
        "Sharpe": sharpe_ratio(r, riskfree_rate, periods_per_year),
        "Max Drawdown": max_drawdown(r),
        "Skewness": skewness(r),
        "Kurtosis": kurtosis(r),
        "CF VaR 5% (monthly)": var_gaussian(r, 5, modified=True),
        "Hist CVaR 5% (monthly)": cvar_historic(r, 5),
    })
