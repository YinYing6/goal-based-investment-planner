"""
Page 2: Building the growth portfolio (PSP) - walk-forward comparison of EW / GMV / MSR.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import portfolio as pf
from src import risk
from src.config import RISK_FREE_RATE, START_DATE, UNIVERSE
from src.data import demo_returns, download_prices, to_monthly_returns

st.title("Step 2 · Building the growth portfolio")
st.caption("Which way of combining risky assets works best on data it has NOT seen?")


@st.cache_data(ttl="1d", show_spinner="Loading prices...")
def load_returns(use_demo: bool) -> pd.DataFrame:
    return demo_returns() if use_demo else to_monthly_returns(download_prices(start=START_DATE))


@st.cache_data(show_spinner="Running walk-forward backtests...")
def run_backtests(rets, names, lookback, rebal, cost, rf, max_w):
    strategies = {"SPY only": pf.fixed_weights({"SPY": 1.0} if "SPY" in rets else {rets.columns[0]: 1.0})}
    strategies |= {n: pf.STRATEGIES[n][0] for n in names}
    return {n: pf.walk_forward(rets, f, lookback=lookback, rebalance_every=rebal, cost=cost,
                               riskfree_rate=rf, max_weight=max_w)
            for n, f in strategies.items()}


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    use_demo = st.toggle("Use demo data (offline)", value=False)
    try:
        rets_all = load_returns(use_demo)
    except Exception as e:
        st.warning(f"Couldn't download prices ({e}). Showing demo data instead.")
        rets_all = load_returns(True)

    risky = [t for t in rets_all.columns if UNIVERSE.get(t, ("", ""))[1] != "Bond"]
    tickers = st.multiselect("Risky assets in the growth portfolio", rets_all.columns.tolist(), default=risky,
                             format_func=lambda t: f"{t} - {UNIVERSE.get(t, (t,))[0]}")
    chosen = st.multiselect("Strategies to compare", list(pf.STRATEGIES),
                            default=["Equal Weight", "Risk Parity", "Global Min Vol", "Max Sharpe"])
    lookback = st.slider("Lookback (months used to estimate)", 12, 120, 36, step=12)
    rebal = st.select_slider("Rebalance every (months)", options=[1, 3, 6, 12], value=12)
    cost = st.slider("Transaction cost (% per $ traded)", 0.0, 1.0, 0.1, step=0.05) / 100
    max_w = st.slider("Max weight per asset", 0.2, 1.0, 1.0, step=0.1)
    rf = st.number_input("Risk-free rate (annual)", value=RISK_FREE_RATE, step=0.005, format="%.3f")

if not chosen:
    st.info("Pick at least one strategy.")
    st.stop()
if len(tickers) < 2:
    st.info("Pick at least two assets.")
    st.stop()
if max_w * len(tickers) < 1:
    st.error(f"Max weight {max_w:.0%} x {len(tickers)} assets < 100%. Raise the cap or add assets.")
    st.stop()

rets = rets_all[tickers]

# ---------- Test period ----------
# The first rebalance needs `lookback` months of history before it, so the earliest start is data start + lookback.
months = rets.index
earliest, latest = lookback, len(months) - 12          # keep at least 12 months of test
if earliest >= latest:
    st.error("Not enough data for this lookback. Shorten the lookback.")
    st.stop()
options = [str(m) for m in months[earliest:latest + 1]]
test_start, test_end = st.select_slider(
    "Test period (out-of-sample)", options=options + [str(months[-1])] if options[-1] != str(months[-1]) else options,
    value=(options[0], str(months[-1])),
    help=f"Weights are first chosen at the start date using the previous {lookback} months, then re-chosen "
         f"every {rebal} months. Move the start to see how sensitive the results are to timing.")
i0 = months.get_loc(pd.Period(test_start, freq="M"))
rets_bt = rets.loc[str(months[i0 - lookback]):test_end]   # history for the first estimate + the test period

bt = run_backtests(rets_bt, tuple(chosen), lookback, rebal, cost, rf, max_w)
oos = pd.DataFrame({n: r["returns"] for n, r in bt.items()})
st.write(f"Out-of-sample: **{oos.index[0]} to {oos.index[-1]}** ({len(oos)} months). "
         f"Weights are re-estimated every {rebal} months from the previous {lookback} months only.")

# ---------- Results ----------
stats = risk.summary_stats(oos, riskfree_rate=rf)[["Ann. Return", "Ann. Vol", "Sharpe", "Max Drawdown",
                                                   "Hist CVaR 5% (monthly)"]]
stats["Avg turnover"] = pd.Series({n: r["turnover"].iloc[1:].mean() for n, r in bt.items()})
best = stats["Sharpe"].idxmax()
c1, c2, c3 = st.columns(3)
c1.metric("Best out-of-sample Sharpe", best, f"{stats.loc[best, 'Sharpe']:.2f}")
c2.metric("Smallest max drawdown", stats["Max Drawdown"].idxmax(), f"{stats['Max Drawdown'].max():.1%}")
c3.metric("Lowest volatility", stats["Ann. Vol"].idxmin(), f"{stats['Ann. Vol'].min():.1%}")

st.dataframe(stats.style.format({"Ann. Return": "{:.1%}", "Ann. Vol": "{:.1%}", "Sharpe": "{:.2f}",
                                 "Max Drawdown": "{:.1%}", "Hist CVaR 5% (monthly)": "{:.1%}",
                                 "Avg turnover": "{:.0%}"}), width="stretch")

growth = 1000 * (1 + oos).cumprod()
growth.index = growth.index.to_timestamp()
fig = px.line(growth, log_y=True, labels={"value": "Value ($, log scale)", "index": "", "variable": "Strategy"},
              title=f"Growth of $1,000 invested in {oos.index[0]} (after costs)")
st.plotly_chart(fig, width="stretch")
st.caption("Backtest, not a forecast: $1,000 invested in each strategy at the start of the test period. "
           "Weights are re-chosen at each rebalance using past data only (see the weights chart below), "
           "and trading costs are deducted.")

dd = pd.DataFrame({n: risk.drawdown(oos[n])["Drawdown"] for n in oos})
dd.index = dd.index.to_timestamp()
fig_dd = px.line(dd, title="Drawdowns", labels={"value": "Drawdown", "index": "", "variable": "Strategy"})
fig_dd.update_yaxes(tickformat=".0%")
st.plotly_chart(fig_dd, width="stretch")

# ---------- Weights over time ----------
st.subheader("How each strategy's weights changed")
pick = st.radio("Strategy", chosen, horizontal=True)
w = bt[pick]["weights"].copy()
w.index = w.index.to_timestamp()
fig_w = px.area(w, labels={"value": "Weight", "index": "Rebalance date", "variable": "Asset"})
fig_w.update_yaxes(tickformat=".0%")
st.plotly_chart(fig_w, width="stretch")

with st.expander("How does this work?"):
    st.markdown(f"""
- **Equal Weight:** 1/N in each asset. Needs no estimates.
- **Inverse Vol:** w ∝ 1/σ. Less money in jumpy assets; ignores correlations.
- **Risk Parity:** each asset contributes the same share of total risk.
- **Global Min Vol:** minimises sqrt(wᵀΣw). Needs only the covariance matrix.
- **Max Diversification:** maximises (wᵀσ) / sqrt(wᵀΣw), the benefit from low correlations.
- **Min CVaR:** minimises the average loss in the worst 5% of past months (only a handful of months with short lookbacks).
- **Max Sharpe:** maximises (wᵀR − Rf) / sqrt(wᵀΣw). Needs expected returns, which are the hardest thing to estimate.
- *Risk Parity and Inverse Vol ignore the max-weight cap: their rule already fixes the weights.*
- **Walk-forward:** at each rebalance, only the previous {lookback} months are used, so every result
  shown is **out-of-sample**. Weights drift with prices between rebalances, and each trade costs {cost:.2%}.
- If Max Sharpe's weights jump around and it underperforms, that's **estimation error** in action.
""")
