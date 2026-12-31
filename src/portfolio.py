"""
Building the growth portfolio (PSP): weighting schemes + walk-forward backtest.
Notes-section numbers refer to the course notes doc.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.risk import annualize_rets


# ---------- Portfolio return & volatility (section 12) ----------
def portfolio_return(weights, er):
    """w^T R : weighted average of the assets' returns."""
    return np.asarray(weights) @ np.asarray(er)


def portfolio_vol(weights, cov):
    """sqrt(w^T Sigma w)"""
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


# ---------- Weighting schemes (sections 14-15) ----------
# Each takes a window of past monthly returns (T x N DataFrame) and returns a weight Series.

def ew_weights(rets_window: pd.DataFrame, **_) -> pd.Series:
    """Equal weight: 1/N each. Needs no estimates."""
    n = rets_window.shape[1]
    return pd.Series(1 / n, index=rets_window.columns)


def _optimize(objective, n, max_weight=1.0):
    """Long-only, fully invested optimisation with SLSQP."""
    res = minimize(objective, np.repeat(1 / n, n), method="SLSQP",
                   bounds=((0.0, max_weight),) * n,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def gmv_weights(rets_window: pd.DataFrame, max_weight=1.0, **_) -> pd.Series:
    """Global Minimum Volatility: min sqrt(w^T Sigma w). Needs only the covariance matrix."""
    cov = rets_window.cov() * 12                       # annualized
    w = _optimize(lambda w: portfolio_vol(w, cov), rets_window.shape[1], max_weight)
    return pd.Series(w, index=rets_window.columns)


def msr_weights(rets_window: pd.DataFrame, riskfree_rate=0.03, max_weight=1.0, **_) -> pd.Series:
    """Max Sharpe Ratio: max (w^T R - Rf) / sqrt(w^T Sigma w). Needs expected returns AND covariances."""
    er = annualize_rets(rets_window, 12)              # annualized expected returns
    cov = rets_window.cov() * 12                       # annualized covariance (same units as er!)
    neg_sharpe = lambda w: -(portfolio_return(w, er) - riskfree_rate) / portfolio_vol(w, cov)
    w = _optimize(neg_sharpe, rets_window.shape[1], max_weight)
    return pd.Series(w, index=rets_window.columns)


def inverse_vol_weights(rets_window: pd.DataFrame, **_) -> pd.Series:
    """Inverse volatility: w_i proportional to 1/sigma_i. Ignores correlations."""
    inv = 1 / rets_window.std()
    return inv / inv.sum()


def risk_contributions(weights, cov) -> np.ndarray:
    """Share of total portfolio variance coming from each asset: w_i (Sigma w)_i / (w^T Sigma w). Sums to 1."""
    w, cov = np.asarray(weights), np.asarray(cov)
    return w * (cov @ w) / (w @ cov @ w)


def risk_parity_weights(rets_window: pd.DataFrame, **_) -> pd.Series:
    """
    Risk parity (equal risk contribution): every asset contributes 1/N of the total risk.
    Solved via the convex problem  min 0.5 w^T Sigma w - (1/N) sum(ln w_i),  then rescaled to sum to 1.
    (No max-weight cap: the equal-risk condition already decides the weights.)
    """
    cov = rets_window.cov().values * 12
    n = cov.shape[0]
    obj = lambda w: 0.5 * w @ cov @ w - np.log(w).sum() / n
    grad = lambda w: cov @ w - 1 / (n * w)
    res = minimize(obj, np.repeat(1 / n, n), jac=grad, method="L-BFGS-B",
                   bounds=((1e-8, None),) * n, options={"ftol": 1e-14, "gtol": 1e-10})
    return pd.Series(res.x / res.x.sum(), index=rets_window.columns)


def max_div_weights(rets_window: pd.DataFrame, max_weight=1.0, **_) -> pd.Series:
    """Max diversification: max (w^T sigma) / sqrt(w^T Sigma w), i.e. weighted-average vol / portfolio vol."""
    cov = rets_window.cov() * 12
    vols = np.sqrt(np.diag(cov))
    w = _optimize(lambda w: -(w @ vols) / portfolio_vol(w, cov), rets_window.shape[1], max_weight)
    return pd.Series(w, index=rets_window.columns)


def min_cvar_weights(rets_window: pd.DataFrame, level=5, max_weight=1.0, **_) -> pd.Series:
    """
    Minimum historic CVaR: the weights whose average loss in the worst `level`% of past months is smallest.
    Solved exactly as a linear programme (Rockafellar-Uryasev):
        min  a + 1/(q T) * sum(u_t)    s.t.  u_t >= -r_t.w - a,  u_t >= 0,  sum(w) = 1,  0 <= w <= max_weight
    """
    from scipy.optimize import linprog
    R = rets_window.values
    T, n = R.shape
    q = level / 100
    # variables: [w (n), a (1), u (T)]
    c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1 / (q * T))])
    A_ub = np.hstack([-R, -np.ones((T, 1)), -np.eye(T)])          # -r_t.w - a - u_t <= 0
    b_ub = np.zeros(T)
    A_eq = np.concatenate([np.ones(n), [0.0], np.zeros(T)])[None, :]
    bounds = [(0, max_weight)] * n + [(None, None)] + [(0, None)] * T
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    w = np.clip(res.x[:n], 0, None)
    return pd.Series(w / w.sum(), index=rets_window.columns)


def fixed_weights(weights: dict):
    """Make a weighting function that always returns the same weights (e.g. 100% SPY benchmark)."""
    def fn(rets_window, **_):
        w = pd.Series(weights, dtype=float).reindex(rets_window.columns).fillna(0.0)
        return w / w.sum()
    return fn


# ---------- Walk-forward backtest ----------
def walk_forward(rets: pd.DataFrame, weight_fn, lookback=36, rebalance_every=12,
                 cost=0.001, **weight_kwargs) -> dict:
    """
    Out-of-sample backtest:
      at each rebalance date, estimate weights from the PAST `lookback` months only,
      then hold for the next `rebalance_every` months (weights drift with prices),
      paying `cost` x turnover when trading back to the target weights.

    Returns dict with:
      returns  : monthly portfolio returns (after costs)
      weights  : target weights at each rebalance date
      turnover : one-way turnover at each rebalance date
    """
    T = len(rets)
    if T <= lookback:
        raise ValueError("Not enough data for the lookback window")

    port_rets, targets, turnovers = {}, {}, {}
    w_current = pd.Series(0.0, index=rets.columns)       # start in cash -> first trade buys everything

    for start in range(lookback, T, rebalance_every):
        date = rets.index[start]
        w_target = weight_fn(rets.iloc[start - lookback:start], **weight_kwargs)
        turnover = (w_target - w_current).abs().sum() / 2 if w_current.sum() > 0 else 1.0
        targets[date], turnovers[date] = w_target, turnover

        w = w_target.copy()
        for t in range(start, min(start + rebalance_every, T)):
            r = rets.iloc[t]
            rp = float(w @ r)
            if t == start:
                rp -= cost * turnover * 2               # cost on everything bought + sold
            port_rets[rets.index[t]] = rp
            w = w * (1 + r) / (1 + float(w @ r))        # drift: winners grow, losers shrink
        w_current = w

    return {
        "returns": pd.Series(port_rets, name=getattr(weight_fn, "__name__", "strategy")),
        "weights": pd.DataFrame(targets).T,
        "turnover": pd.Series(turnovers),
    }


# ---------- All weighting schemes in one place (used by the notebook and the app) ----------
# name -> (function, needs return forecasts?, what it estimates)
STRATEGIES = {
    "Equal Weight":        (ew_weights,          False, "nothing"),
    "Inverse Vol":         (inverse_vol_weights, False, "volatilities"),
    "Risk Parity":         (risk_parity_weights, False, "covariances"),
    "Global Min Vol":      (gmv_weights,         False, "covariances"),
    "Max Diversification": (max_div_weights,     False, "covariances"),
    "Min CVaR":            (min_cvar_weights,    False, "past return scenarios (tail)"),
    "Max Sharpe":          (msr_weights,         True,  "returns + covariances"),
}


def walk_forward_returns(rets: pd.DataFrame, names, lookback=60, rebalance_every=12, cost=0.001,
                         riskfree_rate=0.03, include_spy=True) -> pd.DataFrame:
    """Out-of-sample monthly returns of several strategies side by side (one column per strategy)."""
    fns = {}
    if include_spy and "SPY" in rets.columns:
        fns["SPY only"] = fixed_weights({"SPY": 1.0})
    fns |= {n: STRATEGIES[n][0] for n in names}
    return pd.DataFrame({n: walk_forward(rets, f, lookback=lookback, rebalance_every=rebalance_every,
                                         cost=cost, riskfree_rate=riskfree_rate)["returns"]
                         for n, f in fns.items()})
