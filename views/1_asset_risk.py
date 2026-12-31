"""
Goal-Based Investment Planner - Streamlit app
Step 1: Asset risk dashboard (opened from app.py)
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from src import risk
from src.config import PERIODS_PER_YEAR, RISK_FREE_RATE, START_DATE, UNIVERSE
from src.data import demo_returns, download_prices, to_monthly_returns

st.title("Step 1 · Asset risk")
st.caption("How risky is each building block? Returns, drawdowns, fat tails and correlations for each ETF.")


# ---------- Data ----------
@st.cache_data(ttl="1d", show_spinner="Loading prices...")
def load_returns(use_demo: bool) -> pd.DataFrame:
    if use_demo:
        return demo_returns()
    return to_monthly_returns(download_prices(start=START_DATE))


with st.sidebar:
    st.header("Settings")
    use_demo = st.toggle("Use demo data (offline)", value=False)
    try:
        rets_all = load_returns(use_demo)
    except Exception as e:  # no internet / yfinance problem
        st.warning(f"Couldn't download prices ({e}). Showing demo data instead.")
        rets_all = load_returns(True)

    tickers = st.multiselect(
        "Assets", options=list(rets_all.columns), default=list(rets_all.columns),
        format_func=lambda t: f"{t} - {UNIVERSE[t][0]}",
    )
    first, last = rets_all.index[0].to_timestamp(), rets_all.index[-1].to_timestamp()
    period = st.slider("Period", min_value=first.date(), max_value=last.date(),
                       value=(first.date(), last.date()), format="MMM YYYY")
    rf = st.number_input("Risk-free rate (annual)", value=RISK_FREE_RATE, step=0.005, format="%.3f")

if not tickers:
    st.info("Pick at least one asset in the sidebar.")
    st.stop()

rets = rets_all.loc[str(period[0])[:7]:str(period[1])[:7], tickers]
st.write(f"**{len(rets)} months** of data: {rets.index[0]} to {rets.index[-1]}")


# ---------- 1. Summary table ----------
st.subheader("Risk & return per asset")
stats = risk.summary_stats(rets, riskfree_rate=rf, periods_per_year=PERIODS_PER_YEAR)
stats.insert(0, "Asset class", [UNIVERSE[t][1] for t in stats.index])
pct_cols = ["Ann. Return", "Ann. Vol", "Max Drawdown", "CF VaR 5% (monthly)", "Hist CVaR 5% (monthly)"]
st.dataframe(
    stats.style.format({**{c: "{:.1%}" for c in pct_cols},
                        "Sharpe": "{:.2f}", "Skewness": "{:.2f}", "Kurtosis": "{:.1f}"}),
    width="stretch",
)
with st.expander("What do these mean?"):
    st.markdown("""
- **Ann. Return / Vol** - average yearly growth and how bumpy it was.
- **Sharpe** - return above the risk-free rate per unit of volatility. Higher = better reward for risk.
- **Max Drawdown** - worst fall from a previous high.
- **Skewness < 0 / Kurtosis > 3** - crashes are more likely than a bell curve suggests.
- **CF VaR 5%** - a bad month (1 in 20) loses at least this much, adjusted for skew and fat tails.
- **CVaR 5%** - the *average* loss in those worst 1-in-20 months.
""")


# ---------- 2. Growth of $1000 ----------
st.subheader("Growth of $1,000")
wealth = 1000 * (1 + rets).cumprod()
wealth.index = wealth.index.to_timestamp()
st.plotly_chart(px.line(wealth, labels={"value": "Value ($)", "index": "", "variable": "Asset"}),
                width="stretch")


# ---------- 3. Drawdowns ----------
st.subheader("Drawdowns")
dd = pd.DataFrame({t: risk.drawdown(rets[t])["Drawdown"] for t in tickers})
dd.index = dd.index.to_timestamp()
fig_dd = px.line(dd, labels={"value": "Drawdown", "index": "", "variable": "Asset"})
fig_dd.update_yaxes(tickformat=".0%")
st.plotly_chart(fig_dd, width="stretch")


# ---------- 4. Risk vs return + correlations ----------
c1, c2 = st.columns(2)
with c1:
    st.subheader("Risk vs return")
    fig_rr = px.scatter(stats.reset_index(names="Ticker"), x="Ann. Vol", y="Ann. Return",
                        text="Ticker", color="Asset class")
    fig_rr.update_traces(textposition="top center", marker_size=12)
    fig_rr.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig_rr, width="stretch")
with c2:
    st.subheader("Correlations")
    st.plotly_chart(px.imshow(rets.corr(), text_auto=".2f", zmin=-1, zmax=1,
                              color_continuous_scale="RdBu_r"),
                    width="stretch")
    st.caption("Low or negative correlation = better diversification (notes section 12).")
