"""
Checks for the simulation and goal modules. Run with:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import goals, simulate as sim


# ---------- simulate ----------
def test_gbm_average_compounds_at_mu():
    r = sim.gbm_returns(n_years=10, n_scenarios=40000, mu=0.07, sigma=0.15, seed=1)
    assert (1 + r).prod().mean() == pytest.approx(1.07**10, rel=0.01)   # section 18: unbiased drift


def test_gbm_monthly_vol():
    r = sim.gbm_returns(n_years=5, n_scenarios=20000, sigma=0.15, seed=2)
    assert r.values.std() == pytest.approx(0.15 / np.sqrt(12), rel=0.01)


def test_rate_conversion():
    assert sim.ann_to_inst(0.03) == pytest.approx(0.029559, abs=1e-6)   # section 21
    assert sim.inst_to_ann(sim.ann_to_inst(0.05)) == pytest.approx(0.05)


def test_cir_rates_positive_and_zc_ends_at_one():
    rates, zc = sim.cir(10, 2000, seed=3)
    assert (rates.values >= 0).all()
    assert np.allclose(zc.iloc[-1], 1.0)


def test_cir_zc_price_low_vol_matches_discounting():
    # with almost no rate volatility, ZC price = 1/(1+b)^T  (section 20)
    _, zc = sim.cir(10, 10, a=0.5, b=0.03, sigma=1e-4, r0=0.03, seed=4)
    assert zc.iloc[0, 0] == pytest.approx(1 / 1.03**10, rel=1e-3)


def test_zero_coupon_held_to_maturity_is_certain():
    _, zc = sim.cir(10, 3000, seed=5)
    tw = goals.terminal_wealth(sim.price_returns(zc))
    assert np.allclose(tw, 1 / zc.iloc[0, 0])


# ---------- allocators ----------
@pytest.fixture
def scen():
    rates, zc = sim.cir(10, 3000, seed=6)
    return dict(r_psp=sim.gbm_returns(10, 3000, 0.07, 0.15, seed=7),
                r_zc=sim.price_returns(zc), r_cash=sim.cash_returns(rates), zc=zc)


def test_glidepath_endpoints(scen):
    w = goals.glidepath_weights(scen["r_psp"], 0.8, 0.2)
    assert w.iloc[0, 0] == pytest.approx(0.8) and w.iloc[-1, 0] == pytest.approx(0.2)


def test_floor_m1_never_breaches(scen):
    """With m=1 the risky amount equals the cushion, which can't fall below zero -> floor always held."""
    w = goals.floor_weights(scen["r_psp"], scen["r_zc"], 0.75, scen["zc"], m=1)
    tw = goals.terminal_wealth(goals.bt_mix(scen["r_psp"], scen["r_zc"], w))
    assert (tw >= 0.75 - 1e-9).all()


def test_floor_first_weight_matches_hand_calc(scen):
    w = goals.floor_weights(scen["r_psp"], scen["r_zc"], 0.75, scen["zc"], m=1)
    cushion = 1 - 0.75 * scen["zc"].iloc[0, 0]                          # section 27 worked example
    assert w.iloc[0, 0] == pytest.approx(cushion)


def test_drawdown_m1_respects_limit(scen):
    w = goals.drawdown_weights(scen["r_psp"], scen["r_cash"], max_dd=0.25, m=1)
    paths = goals.wealth_paths(goals.bt_mix(scen["r_psp"], scen["r_cash"], w))
    dd = paths / paths.cummax() - 1
    assert dd.values.min() >= -0.25 - 1e-9


def test_goal_stats_small_example():
    tw = pd.Series([150, 120, 95, 78, 70])                              # section 19 worked example
    s = goals.goal_stats(tw, goal=100, floor=80)
    assert s["P(reach goal)"] == pytest.approx(0.4)
    assert s["P(below floor)"] == pytest.approx(0.4)
    assert s["Avg shortfall when below"] == pytest.approx(6.0)
    assert s["Median"] == 95


def test_recommend_rule():
    stats = pd.DataFrame({"P(reach goal)": [0.9, 0.8, 0.8], "P(below floor)": [0.10, 0.0, 0.02],
                          "Worst 5%": [50, 90, 85]}, index=["risky", "safe", "mid"])
    assert goals.recommend(stats, 0.05) == "safe"       # risky excluded; tie broken by better worst-5%
    assert goals.recommend(stats, 0.0) == "safe"
    assert goals.recommend(stats.loc[["risky"]], 0.05) is None


def test_recommend_prefers_safety_when_nearly_tied():
    stats = pd.DataFrame({"P(reach goal)": [0.400, 0.395], "P(below floor)": [0.011, 0.0],
                          "Worst 5%": [96_000, 93_000]}, index=["all growth", "floor"])
    assert goals.recommend(stats, 0.05) == "floor"      # 0.5pp less likely to hit goal, but never below floor


def test_run_strategies_shapes(scen):
    out = goals.run_strategies(scen["r_psp"], scen["r_zc"], scen["r_cash"], scen["zc"], floor_frac=0.75)
    assert len(out) == 6
    assert all(r.shape == scen["r_psp"].shape for r in out.values())


# ---------- Bootstrap ----------
def test_rescale_keeps_shape_and_hits_target():
    from src import risk
    rng = np.random.default_rng(8)
    r = pd.Series(rng.standard_t(4, 300) * 0.03 + 0.01)              # fat-tailed
    r2 = sim.rescale_to_mean(r, 0.07)
    assert r2.mean() == pytest.approx(1.07 ** (1 / 12) - 1)
    assert r2.std() == pytest.approx(r.std())
    assert risk.kurtosis(r2) == pytest.approx(risk.kurtosis(r))
    assert risk.skewness(r2) == pytest.approx(risk.skewness(r))


def test_block_bootstrap_uses_real_consecutive_months():
    hist = pd.Series(np.arange(100) / 1000)                          # month i has return i/1000
    paths = sim.block_bootstrap(hist, n_years=3, n_scenarios=50, block=12, seed=9)
    assert paths.shape == (36, 50)
    assert set(np.round(paths.values.ravel() * 1000).astype(int)) <= set(range(100))
    # inside each 12-month block, months are consecutive (with wrap-around)
    col = np.round(paths[0].values * 1000).astype(int)
    for b in range(3):
        blk = col[b * 12:(b + 1) * 12]
        assert all((blk[i + 1] - blk[i]) % 100 == 1 for i in range(11))


def test_bootstrap_matches_history_on_average():
    rng = np.random.default_rng(10)
    hist = pd.Series(rng.standard_t(4, 180) * 0.03 + 0.006)
    paths = sim.block_bootstrap(hist, n_years=10, n_scenarios=20000, seed=11)
    assert paths.values.mean() == pytest.approx(hist.mean(), abs=3e-4)
    assert paths.values.std() == pytest.approx(hist.std(ddof=0), rel=0.03)


def test_walk_forward_returns_columns():
    from src import portfolio as pf
    from src.data import demo_returns
    out = pf.walk_forward_returns(demo_returns(), ["Global Min Vol", "Max Sharpe"], lookback=36)
    assert list(out.columns) == ["SPY only", "Global Min Vol", "Max Sharpe"]
    assert out.notna().all().all()
