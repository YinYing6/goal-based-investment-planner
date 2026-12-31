"""
Checks the risk functions against the worked examples in the course notes.
Run with:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import risk


def test_annualize_rets_1pct_monthly():
    r = pd.Series([0.01] * 12)
    assert risk.annualize_rets(r, 12) == pytest.approx(0.126825, abs=1e-6)  # notes section 3


def test_drawdown_worked_example():
    r = pd.Series([0.10, -0.20, 0.05, 0.30])           # notes section 8
    dd = risk.drawdown(r)
    assert dd["Wealth"].iloc[-1] == pytest.approx(1201.2)
    assert risk.max_drawdown(r) == pytest.approx(-0.20)


def test_skew_kurt_worked_example():
    r = pd.Series([-0.10, 0.01, 0.02, 0.03, 0.04])      # notes section 9
    assert risk.skewness(r) == pytest.approx(-1.36, abs=0.01)
    assert risk.kurtosis(r) == pytest.approx(3.06, abs=0.01)


def test_semideviation_worked_example():
    r = pd.Series([0.03, -0.02, 0.05, -0.04, 0.01, -0.06])  # notes section 10
    assert risk.semideviation(r) == pytest.approx(0.0163, abs=1e-4)


def test_gaussian_var_worked_example():
    # mean 1%, vol 4% -> 5% VaR = 5.58% (notes section 10)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(100_000)
    r = pd.Series(0.01 + 0.04 * (z - z.mean()) / z.std())
    assert risk.var_gaussian(r, 5) == pytest.approx(0.0558, abs=1e-4)


def test_cvar_worse_than_var():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.005, 0.05, 1000))
    assert risk.cvar_historic(r) > risk.var_historic(r) > 0


def test_summary_stats_shape():
    from src.data import demo_returns
    stats = risk.summary_stats(demo_returns())
    assert stats.shape == (8, 8)
    assert stats.notna().all().all()
