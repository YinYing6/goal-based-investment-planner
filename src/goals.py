"""
Goal-based allocation: split money between the growth portfolio (PSP) and the goal-hedging portfolio (GHP),
then judge each strategy by its chance of reaching the goal and of falling below the minimum.
Notes-section numbers refer to the course notes doc (sections 26-27).
"""
import numpy as np
import pandas as pd


# ---------- Mixing two sets of returns ----------
def bt_mix(r_psp: pd.DataFrame, r_ghp: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """R_mix = w * R_psp + (1 - w) * R_ghp, month by month, scenario by scenario."""
    return weights * r_psp + (1 - weights) * r_ghp


def wealth_paths(rets: pd.DataFrame, start=1.0) -> pd.DataFrame:
    """Value of `start` over time (row 0 = start) for each scenario."""
    w = start * (1 + rets).cumprod()
    return pd.concat([pd.DataFrame(start, index=[0], columns=rets.columns), w])


# ---------- Allocators: each returns PSP weights, same shape as the returns ----------
def fixedmix_weights(r_psp, w_psp=0.6, **_):
    """Fixed mix: the same PSP weight every month."""
    return pd.DataFrame(w_psp, index=r_psp.index, columns=r_psp.columns)


def glidepath_weights(r_psp, start=0.8, end=0.2, **_):
    """Glide path ('risk = time'): PSP weight moves in a straight line from `start` to `end`."""
    path = np.linspace(start, end, len(r_psp))
    return pd.DataFrame(np.repeat(path[:, None], r_psp.shape[1], axis=1),
                        index=r_psp.index, columns=r_psp.columns)


def floor_weights(r_psp, r_ghp, floor, zc_prices, m=3, **_):
    """
    Floor allocator (CPPI with the floor's PRESENT value, section 27).
      floor      : minimum final value as a fraction of starting wealth (e.g. 0.75)
      zc_prices  : (T+1) x N prices of a zero-coupon bond maturing at the goal date
    Each month:  F_t = floor x ZC_t,  cushion = (A - F_t)/A,  w = clip(m x cushion, 0, 1)
    """
    n_steps, n = r_psp.shape
    A = np.ones(n)
    W = np.empty((n_steps, n))
    for t in range(n_steps):
        F = floor * zc_prices.values[t]
        w = np.clip(m * (A - F) / A, 0, 1)
        W[t] = w
        A = A * (w * (1 + r_psp.values[t]) + (1 - w) * (1 + r_ghp.values[t]))
    return pd.DataFrame(W, index=r_psp.index, columns=r_psp.columns)


def drawdown_weights(r_psp, r_ghp, max_dd=0.25, m=3, **_):
    """
    Drawdown allocator (section 27): floor = (1 - max_dd) x previous peak; w = clip(m x cushion, 0, 1).
    Use cash as the GHP: the floor moves with the peak, not with interest rates.
    """
    n_steps, n = r_psp.shape
    A, peak = np.ones(n), np.ones(n)
    W = np.empty((n_steps, n))
    for t in range(n_steps):
        F = (1 - max_dd) * peak
        w = np.clip(m * (A - F) / A, 0, 1)
        W[t] = w
        A = A * (w * (1 + r_psp.values[t]) + (1 - w) * (1 + r_ghp.values[t]))
        peak = np.maximum(peak, A)
    return pd.DataFrame(W, index=r_psp.index, columns=r_psp.columns)


# ---------- Judging strategies ----------
def terminal_wealth(rets: pd.DataFrame, start=1.0) -> pd.Series:
    """W_T = start x prod(1 + R_t) for each scenario."""
    return start * (1 + rets).prod()


def goal_stats(tw: pd.Series, goal, floor) -> pd.Series:
    """
    Summary of final wealth across scenarios (same units as goal and floor):
      P(reach goal), P(below floor), expected shortfall below floor, median, 5th percentile, mean.
    """
    below = tw < floor
    return pd.Series({
        "P(reach goal)": (tw >= goal).mean(),
        "P(below floor)": below.mean(),
        "Avg shortfall when below": (floor - tw[below]).mean() if below.any() else 0.0,
        "Median": tw.median(),
        "Worst 5%": tw.quantile(0.05),
        "Mean": tw.mean(),
    })


def recommend(stats: pd.DataFrame, max_p_below=0.05, tie=0.01) -> str | None:
    """
    Pick a strategy for the user:
      1. keep strategies whose chance of ending below the floor is within the tolerance
      2. among those, treat any chance of reaching the goal within `tie` (1 percentage point) of the best as a tie
      3. from the tied ones, choose the SAFEST: lowest P(below floor), then highest worst-5% outcome
    Returns None if no strategy qualifies.
    """
    ok = stats[stats["P(below floor)"] <= max_p_below]
    if ok.empty:
        return None
    near_best = ok[ok["P(reach goal)"] >= ok["P(reach goal)"].max() - tie]
    return near_best.sort_values(["P(below floor)", "Worst 5%"], ascending=[True, False]).index[0]


def run_strategies(r_psp, r_zc, r_cash, zc_prices, floor_frac, m=3, max_dd=0.25,
                   fixed_w=0.6, glide=(0.8, 0.2)) -> dict:
    """Monthly returns of every strategy, keyed by name. GHP = zero-coupon bond maturing at the goal date
    (cash for the drawdown allocator)."""
    psp_zc = lambda w: bt_mix(r_psp, r_zc, w)
    return {
        "100% Growth (PSP)": r_psp,
        "100% Goal-hedging bond": r_zc,
        f"Fixed mix {fixed_w:.0%}/{1 - fixed_w:.0%}": psp_zc(fixedmix_weights(r_psp, fixed_w)),
        f"Glide path {glide[0]:.0%}→{glide[1]:.0%}": psp_zc(glidepath_weights(r_psp, *glide)),
        f"Floor protection (m={m:g})": psp_zc(floor_weights(r_psp, r_zc, floor_frac, zc_prices, m)),
        f"Drawdown limit {max_dd:.0%} (m={m:g})":
            bt_mix(r_psp, r_cash, drawdown_weights(r_psp, r_cash, max_dd, m)),
    }
