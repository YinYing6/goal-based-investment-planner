"""
Scenario generators: thousands of possible futures for stocks and interest rates.
Notes-section numbers refer to the course notes doc.
"""
import numpy as np
import pandas as pd


# ---------- Stocks: Geometric Brownian Motion (section 18) ----------
def gbm_returns(n_years=10, n_scenarios=5000, mu=0.07, sigma=0.15, steps_per_year=12, seed=None) -> pd.DataFrame:
    """
    Monthly returns for n_scenarios possible futures (rows = months 1..T, columns = scenarios).
    Uses the UNBIASED per-step drift (1+mu)^dt - 1 so the average path compounds at exactly mu (section 18).
    """
    rng = np.random.default_rng(seed)
    dt = 1 / steps_per_year
    n_steps = int(round(n_years * steps_per_year))
    drift = (1 + mu) ** dt - 1
    rets = drift + sigma * np.sqrt(dt) * rng.standard_normal((n_steps, n_scenarios))
    return pd.DataFrame(rets, index=range(1, n_steps + 1))


# ---------- Interest rates: CIR model (section 21) ----------
def ann_to_inst(r):
    """Annual rate -> continuously compounded (instantaneous) rate: ln(1 + r)."""
    return np.log1p(r)


def inst_to_ann(r):
    """Instantaneous rate -> annual rate: e^r - 1."""
    return np.expm1(r)


def cir_zc_price(ttm, r_inst, a, b_inst, sigma):
    """
    CIR closed-form price of a zero-coupon bond paying $1 in `ttm` years, given today's short rate:
        P = A * exp(-B * r),  h = sqrt(a^2 + 2 sigma^2)
    """
    ttm = np.asarray(ttm, dtype=float)
    h = np.sqrt(a**2 + 2 * sigma**2)
    e = np.exp(h * ttm)
    denom = 2 * h + (a + h) * (e - 1)
    A = (2 * h * np.exp((a + h) * ttm / 2) / denom) ** (2 * a * b_inst / sigma**2)
    B = 2 * (e - 1) / denom
    return A * np.exp(-B * r_inst)


def cir(n_years=10, n_scenarios=5000, a=0.05, b=0.03, sigma=0.05, r0=None,
        steps_per_year=12, seed=None):
    """
    Simulate short rates with CIR:  dr = a (b - r) dt + sigma sqrt(r) dW
    b and r0 are ANNUAL rates (converted internally to instantaneous).

    Returns (rates, zc_prices), each (T+1) x n_scenarios, rows = months 0..T:
      rates     : annual short rate at the start of each month
      zc_prices : price of a zero-coupon bond paying $1 at the END of the horizon (month T)
    """
    rng = np.random.default_rng(seed)
    dt = 1 / steps_per_year
    n_steps = int(round(n_years * steps_per_year))
    b_i = ann_to_inst(b)
    r = np.empty((n_steps + 1, n_scenarios))
    r[0] = ann_to_inst(b if r0 is None else r0)
    shocks = rng.standard_normal((n_steps, n_scenarios)) * np.sqrt(dt)
    for t in range(1, n_steps + 1):
        prev = r[t - 1]
        r[t] = np.abs(prev + a * (b_i - prev) * dt + sigma * np.sqrt(prev) * shocks[t - 1])
    ttm = (n_steps - np.arange(n_steps + 1)) * dt                     # years left to the horizon
    zc = cir_zc_price(ttm[:, None], r, a, b_i, sigma)
    idx = range(n_steps + 1)
    return pd.DataFrame(inst_to_ann(r), index=idx), pd.DataFrame(zc, index=idx)


def cash_returns(rates: pd.DataFrame, steps_per_year=12) -> pd.DataFrame:
    """Monthly return of cash earning the annual rate at the START of each month: (1+r)^(1/12) - 1."""
    out = (1 + rates.iloc[:-1]) ** (1 / steps_per_year) - 1
    out.index = range(1, len(rates))
    return out


def price_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Prices for months 0..T -> returns for months 1..T."""
    return prices.pct_change().iloc[1:]


# ---------- Historical bootstrap: real crashes and fat tails ----------
def rescale_to_mean(returns: pd.Series, target_annual: float, steps_per_year=12) -> pd.Series:
    """
    Shift a return series so its average monthly return matches `target_annual`, keeping its SHAPE
    (volatility, skewness, fat tails, crash months) exactly:
        r'_t = r_t - mean(r) + [(1 + target)^(1/12) - 1]
    Same drift definition as gbm_returns, so the two methods are directly comparable.
    """
    return returns - returns.mean() + ((1 + target_annual) ** (1 / steps_per_year) - 1)


def block_bootstrap(returns: pd.Series, n_years=10, n_scenarios=5000, block=12,
                    steps_per_year=12, seed=None) -> pd.DataFrame:
    """
    Simulate futures by re-shuffling REAL history in blocks of `block` consecutive months.
    Each scenario = random blocks of actual months glued together (wrapping around the end of the data).
    Blocks keep short-term patterns such as a crash followed by a rebound, or volatility clustering.
    Returns months 1..T x n_scenarios, like gbm_returns.
    """
    rng = np.random.default_rng(seed)
    r = np.asarray(returns, dtype=float)
    n_hist = len(r)
    n_steps = int(round(n_years * steps_per_year))
    n_blocks = -(-n_steps // block)                                   # ceiling division
    starts = rng.integers(0, n_hist, size=(n_blocks, n_scenarios))
    idx = (starts[:, None, :] + np.arange(block)[None, :, None]) % n_hist   # blocks x block x scenarios
    paths = r[idx.reshape(n_blocks * block, n_scenarios)][:n_steps]
    return pd.DataFrame(paths, index=range(1, n_steps + 1))
