"""
Home page: what the planner does, how it was built, and the key findings.
"""
import streamlit as st

st.title("🎯 Goal-Based Investment Planner")
st.markdown(
    "**Will I reach my goal, and what's the safest way to get there?** "
    "Enter a savings goal (e.g. RM100k → RM180k in 10 years, never below RM75k). The planner simulates "
    "5,000 possible futures for markets and interest rates, compares six investment strategies, and recommends "
    "the one with the best chance of reaching your goal without breaking your minimum."
)
st.page_link("views/3_goal_planner.py", label="Open the goal planner", icon="➡️")

st.divider()

# ---------- How it was built ----------
st.subheader("How it was built")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("#### 1 · Asset risk")
        st.markdown("Risk and return of 9 ETFs (stocks, bonds, gold, REITs) since 2007: volatility, drawdowns, "
                    "fat tails, VaR/CVaR, and how assets behaved in the 2008, 2020 and 2022 crises.")
        st.page_link("views/1_asset_risk.py", label="Explore", icon="📊")
with c2:
    with st.container(border=True):
        st.markdown("#### 2 · Growth portfolio")
        st.markdown("Seven ways to combine risky assets (equal weight → max Sharpe), tested **out-of-sample** "
                    "with a walk-forward backtest and trading costs, then checked for robustness.")
        st.page_link("views/2_portfolio_construction.py", label="Explore", icon="📈")
with c3:
    with st.container(border=True):
        st.markdown("#### 3 · Goal simulation")
        st.markdown("Growth portfolio (bootstrapped real history) + a goal-hedging bond (CIR interest-rate model), "
                    "combined by six strategies, from fixed 60/40 to dynamic floor protection.")
        st.page_link("views/3_goal_planner.py", label="Open", icon="🎯")

# ---------- Key findings ----------
st.subheader("Key findings")
f1, f2 = st.columns(2)
with f1:
    st.markdown("""
**Fancier isn't better out-of-sample.** Max Sharpe looked best with hindsight (Sharpe 0.90) but kept only
78% of that in real use, because it depends on return forecasts. Minimum volatility kept 99%.

**A good-looking result can be luck.** Min CVaR first "won" (Sharpe 0.97); with a longer lookback the edge
disappeared (0.68). The robustness check is why the planner uses minimum volatility instead.
""")
with f2:
    st.markdown("""
**Floor protection is almost free.** It matched all-in growth's chance of the goal (~51%) but never ended
below the minimum, even if returns were only 4% a year (all-in growth: 5.9% of the time).

**The growth portfolio choice matters most in bad times.** At the same 7% average return, a max-Sharpe
growth portfolio ended below the minimum 26× more often than minimum volatility (5.2% vs 0.2%).
""")

st.info("**Why a conservative 7% return?** Using 2012–2026 returns would have told a client the goal was "
        "88–98% certain. A conservative assumption gives about a coin flip, a 36–49 point difference. "
        "The planner shows the range instead of overpromising.")

st.caption("Built on methods from EDHEC Business School's *Investment Management with Python and Machine "
           "Learning* specialization (Coursera). Educational simulation, not financial advice.")
