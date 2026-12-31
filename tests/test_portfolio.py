"""
Checks for the portfolio module. Run with:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import portfolio as pf
from src.data import demo_returns


def test_portfolio_vol_worked_example():
    # notes section 12: 60/40, vols 10% & 20%, corr 0.2 -> 10.9%
    cov = np.array([[0.01, 0.2 * 0.1 * 0.2], [0.2 * 0.1 * 0.2, 0.04]])
    assert pf.portfolio_vol([0.6, 0.4], cov) == pytest.approx(0.1092, abs=1e-4)


@pytest.mark.parametrize("fn", [pf.ew_weights, pf.gmv_weights, pf.msr_weights])
def test_weights_valid(fn):
    w = fn(demo_returns())
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-9).all() and (w <= 1 + 1e-9).all()


def test_gmv_two_uncorrelated_assets():
    # closed form for uncorrelated assets: w1 = s2^2 / (s1^2 + s2^2)
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(5000), rng.standard_normal(5000)
    a = (a - a.mean()) / a.std() * 0.02
    b = (b - b.mean()) / b.std() * 0.04
    b = b - a * (np.dot(a, b) / np.dot(a, a))            # force zero sample correlation
    rets = pd.DataFrame({"A": a, "B": b})
    s1, s2 = rets.std()
    assert pf.gmv_weights(rets)["A"] == pytest.approx(s2**2 / (s1**2 + s2**2), abs=1e-3)


def test_gmv_has_lowest_vol():
    rets = demo_returns()
    cov = rets.cov()
    vol_gmv = pf.portfolio_vol(pf.gmv_weights(rets), cov)
    for w in (pf.ew_weights(rets), pf.msr_weights(rets)):
        assert vol_gmv <= pf.portfolio_vol(w, cov) + 1e-9


def test_walk_forward_shapes_and_costs():
    rets = demo_returns()
    free = pf.walk_forward(rets, pf.ew_weights, lookback=36, rebalance_every=12, cost=0.0)
    paid = pf.walk_forward(rets, pf.ew_weights, lookback=36, rebalance_every=12, cost=0.01)
    assert len(free["returns"]) == len(rets) - 36
    assert len(free["weights"]) == int(np.ceil((len(rets) - 36) / 12))
    assert (paid["returns"] <= free["returns"] + 1e-12).all()       # costs only ever hurt
    assert (paid["returns"] < free["returns"]).sum() == len(free["weights"])  # charged once per rebalance


def test_walk_forward_no_lookahead():
    """Changing FUTURE returns must not change the weights chosen today."""
    rets = demo_returns()
    w1 = pf.walk_forward(rets, pf.msr_weights, cost=0)["weights"]
    shocked = rets.copy()
    shocked.iloc[-12:] = 0.5                                         # absurd future
    w2 = pf.walk_forward(shocked, pf.msr_weights, cost=0)["weights"]
    pd.testing.assert_frame_equal(w1.iloc[:-1], w2.iloc[:-1])


# ---------- New strategies ----------
@pytest.mark.parametrize("name", list(pf.STRATEGIES))
def test_all_strategies_valid(name):
    w = pf.STRATEGIES[name][0](demo_returns())
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-9).all()


def test_inverse_vol_formula():
    rets = demo_returns()
    w = pf.inverse_vol_weights(rets)
    expected = (1 / rets.std()) / (1 / rets.std()).sum()
    pd.testing.assert_series_equal(w, expected, check_names=False)


def test_risk_parity_equal_contributions():
    rets = demo_returns()
    w = pf.risk_parity_weights(rets)
    rc = pf.risk_contributions(w, rets.cov())
    assert rc == pytest.approx(np.repeat(1 / rets.shape[1], rets.shape[1]), abs=1e-4)


def test_risk_parity_equals_inverse_vol_when_uncorrelated():
    rng = np.random.default_rng(7)
    Z = rng.standard_normal((20000, 3))
    Z = np.linalg.qr(Z - Z.mean(0))[0] * np.sqrt(20000)       # exactly uncorrelated columns
    rets = pd.DataFrame(Z * [0.02, 0.04, 0.08], columns=list("ABC"))
    assert pf.risk_parity_weights(rets).values == pytest.approx(pf.inverse_vol_weights(rets).values, abs=1e-4)


def test_min_cvar_beats_others_in_sample():
    from src import risk
    rets = demo_returns()
    w_cvar = pf.min_cvar_weights(rets)
    cvar = lambda w: risk.cvar_historic(rets @ w, 5)
    # the LP uses the exact (interpolation-free) tail, so allow a small tolerance vs numpy's percentile
    for name, (fn, _, _) in pf.STRATEGIES.items():
        assert cvar(w_cvar) <= cvar(fn(rets)) + 2e-3, name


def test_max_div_ratio_is_highest():
    rets = demo_returns()
    cov = rets.cov(); vols = np.sqrt(np.diag(cov))
    dr = lambda w: (np.asarray(w) @ vols) / pf.portfolio_vol(w, cov)
    w_md = pf.max_div_weights(rets)
    for name, (fn, _, _) in pf.STRATEGIES.items():
        assert dr(w_md) >= dr(fn(rets)) - 1e-6, name
