"""
Project settings. Change the asset universe here.
"""

# Ticker -> (display name, asset class)
# US-listed ETFs: long history, free daily data from Yahoo Finance.
UNIVERSE = {
    "SPY": ("US Large Cap Equity", "Equity"),
    "QQQ": ("US Tech (Nasdaq-100)", "Equity"),
    "IWM": ("US Small Cap Equity", "Equity"),
    "EFA": ("Developed ex-US Equity", "Equity"),
    "EEM": ("Emerging Markets Equity", "Equity"),
    "AGG": ("US Aggregate Bonds", "Bond"),
    "TLT": ("US Long Treasuries (20y+)", "Bond"),
    "GLD": ("Gold", "Commodity"),
    "VNQ": ("US Real Estate (REITs)", "Real Estate"),
}

START_DATE = "2007-01-01"      # most of these ETFs exist from ~2005; covers the 2008 crash
PERIODS_PER_YEAR = 12          # we work with monthly returns
RISK_FREE_RATE = 0.03          # annual, used for Sharpe ratios
DATA_DIR = "data"              # downloaded prices are cached here

# ---------- Goal simulation defaults (Week 3) ----------
GOAL_DEFAULTS = {
    "start_wealth": 100_000,   # RM today
    "goal": 180_000,           # RM wanted at the horizon
    "floor": 75_000,           # RM minimum acceptable at the horizon
    "years": 10,
}
# Growth portfolio (PSP) assumptions. Vol ~ the GMV portfolio's realised vol in notebook 02 (~12%).
# Return deliberately conservative: 2010-2026 was an unusually strong US market, so we don't use its ~12%.
PSP_MU, PSP_SIGMA = 0.07, 0.12
# CIR interest-rate model: long-run rate b, mean-reversion speed a, rate vol sigma, starting rate r0
CIR_PARAMS = {"a": 0.05, "b": 0.03, "sigma": 0.05, "r0": 0.03}
N_SCENARIOS = 5000