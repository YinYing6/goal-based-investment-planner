"""
Page 3: The goal planner - "Will I reach my goal, and what's the safest way to get there?"
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import goals, risk
from src import portfolio as pf
from src import simulate as sim
from src.config import CIR_PARAMS, GOAL_DEFAULTS, PSP_MU, PSP_SIGMA, START_DATE, UNIVERSE
from src.data import demo_returns, download_prices, to_monthly_returns

st.title("Step 3 · Goal planner")
st.caption("Simulates thousands of possible futures for stocks and interest rates, "
           "then compares strategies by their chance of reaching your goal without breaking your minimum.")
SEED = 42
CANDIDATES = ["Global Min Vol", "Max Diversification", "Risk Parity", "Equal Weight", "Max Sharpe"]


@st.cache_data(ttl="1d", show_spinner="Building growth portfolios from Step 2...")
def load_candidates(use_demo: bool) -> pd.DataFrame:
    """Out-of-sample returns of the Step 2 strategies (60-month lookback, yearly rebalance, after costs)."""
    rets = demo_returns() if use_demo else to_monthly_returns(download_prices(start=START_DATE))
    risky = [t for t in rets.columns if UNIVERSE.get(t, ("", ""))[1] != "Bond"]
    return pf.walk_forward_returns(rets[risky], CANDIDATES, lookback=60, rebalance_every=12, cost=0.001)

# ---------- Inputs ----------
with st.sidebar:
    st.header("Your goal")
    W0 = st.number_input("Savings today (RM)", 1_000, 10_000_000, GOAL_DEFAULTS["start_wealth"], step=5_000)
    G = st.number_input("Goal (RM)", 1_000, 50_000_000, GOAL_DEFAULTS["goal"], step=5_000)
    F = st.number_input("Minimum acceptable at the end (RM)", 0, 50_000_000, GOAL_DEFAULTS["floor"], step=5_000)
    T = st.slider("Years until the goal", 3, 30, GOAL_DEFAULTS["years"])
    tol = st.slider("Max acceptable chance of ending below the minimum", 0.0, 0.20, 0.05, step=0.01,
                    format="%.2f", help="0.05 = 5%: the planner won't recommend a strategy riskier than this.")

    st.header("Growth portfolio")
    use_demo = st.toggle("Use demo data (offline)", value=False)
    try:
        cands = load_candidates(use_demo)
    except Exception as e:
        st.warning(f"Couldn't download prices ({e}). Using demo data.")
        cands = load_candidates(True)
    psp_name = st.selectbox("Growth portfolio (from Step 2)", list(cands.columns),
                            index=list(cands.columns).index("Global Min Vol"))
    method = st.radio("How to simulate it", ["Real history (bootstrap)", "Bell curve (GBM)"],
                      help="Bootstrap re-shuffles real 12-month blocks of this portfolio's history, keeping its "
                           "real crashes and fat tails. GBM uses a smooth bell curve.")
    mu = st.slider("Expected return (all methods)", 0.02, 0.12, PSP_MU, step=0.005, format="%.3f",
                   help="History's own return is shifted to this level, keeping its volatility and crash pattern.")
    real_vol = float(risk.annualize_vol(cands[psp_name]))
    if method.startswith("Bell"):
        sigma = st.slider("Volatility (GBM only)", 0.05, 0.25, round(real_vol, 2), step=0.01, format="%.2f")
    else:
        sigma = real_vol
        st.caption(f"Using {psp_name}'s real volatility: {real_vol:.1%}, max drawdown "
                   f"{float(risk.max_drawdown(cands[psp_name])):.0%}.")

    with st.expander("Assumptions"):
        b = st.slider("Long-run interest rate", 0.005, 0.07, CIR_PARAMS["b"], step=0.005, format="%.3f")
        r0 = st.slider("Interest rate today", 0.005, 0.07, CIR_PARAMS["r0"], step=0.005, format="%.3f")
        m = st.slider("Floor/drawdown strategies: multiplier m", 1.0, 6.0, 3.0, step=0.5)
        max_dd = st.slider("Drawdown limit", 0.10, 0.40, 0.25, step=0.05, format="%.2f")
        fixed_w = st.slider("Fixed mix: % in growth", 0.1, 0.9, 0.6, step=0.1, format="%.1f")
        n_scen = st.select_slider("Scenarios", [1000, 2000, 5000], value=2000)

if F >= G:
    st.error("The minimum must be below the goal.")
    st.stop()


# ---------- Simulation (cached) ----------
@st.cache_data(show_spinner="Simulating interest rates...")
def simulate_rates(T, n, b, r0):
    params = {**CIR_PARAMS, "b": b, "r0": r0}
    return sim.cir(T, n, **params, seed=SEED)


def simulate_psp(psp_hist, method, T, n, mu, sigma):
    """Growth-portfolio returns for n futures: bootstrap of rescaled real history, or GBM."""
    if method.startswith("Real"):
        return sim.block_bootstrap(sim.rescale_to_mean(psp_hist, mu), T, n, block=12, seed=SEED + 1)
    return sim.gbm_returns(T, n, mu=mu, sigma=sigma, seed=SEED + 1)


@st.cache_data(show_spinner="Simulating markets and running strategies...")
def simulate_strategies(psp_hist, method, T, n, mu, sigma, b, r0, floor_frac, m, max_dd, fixed_w):
    rates, zc = simulate_rates(T, n, b, r0)
    r_psp = simulate_psp(psp_hist, method, T, n, mu, sigma)
    return goals.run_strategies(r_psp, sim.price_returns(zc), sim.cash_returns(rates), zc,
                                floor_frac=floor_frac, m=m, max_dd=max_dd, fixed_w=fixed_w)


@st.cache_data(show_spinner="Comparing growth portfolios...")
def compare_psps(cands, method, T, n, mu, b, r0, floor_frac, m, W0, G, F):
    rates, zc = simulate_rates(T, n, b, r0)
    rows = {}
    for name in cands.columns:
        r_psp = simulate_psp(cands[name], method, T, n, mu, float(risk.annualize_vol(cands[name])))
        out = goals.run_strategies(r_psp, sim.price_returns(zc), sim.cash_returns(rates), zc,
                                   floor_frac=floor_frac, m=m)
        floor_key = [k for k in out if k.startswith("Floor")][0]
        g = goals.goal_stats(goals.terminal_wealth(out["100% Growth (PSP)"], W0), G, F)
        f = goals.goal_stats(goals.terminal_wealth(out[floor_key], W0), G, F)
        rows[name] = {"Real vol": float(risk.annualize_vol(cands[name])),
                      "Real max drawdown": float(risk.max_drawdown(cands[name])),
                      "Floor strategy: P(reach goal)": f["P(reach goal)"],
                      "Floor strategy: P(below min)": f["P(below floor)"],
                      "100% growth: P(reach goal)": g["P(reach goal)"],
                      "100% growth: P(below min)": g["P(below floor)"]}
    return pd.DataFrame(rows).T.sort_values("Floor strategy: P(reach goal)", ascending=False)


rates, zc = simulate_rates(T, n_scen, b, r0)
zc0 = float(zc.iloc[0, 0])

# ---------- 1. How hard is the goal? ----------
r_req = (G / W0) ** (1 / T) - 1
c1, c2, c3 = st.columns(3)
c1.metric("Return needed each year", f"{r_req:.1%}", help="(Goal / Savings)^(1/years) - 1")
c2.metric("Cost to GUARANTEE the goal today", f"RM{G * zc0:,.0f}",
          help="Price of a zero-coupon bond paying the goal amount on the goal date.")
c3.metric("Cushion you can take risk with", f"RM{max(W0 - F * zc0, 0):,.0f}",
          help="Savings minus today's value of the minimum (minimum x bond price).")

if F * zc0 >= W0:
    st.error(f"Even putting everything in bonds can't guarantee RM{F:,.0f}: that would cost RM{F * zc0:,.0f} today. "
             "Lower the minimum, add savings, or extend the time.")
    st.stop()
if W0 >= G * zc0:
    st.success(f"Good news: you can lock in the goal with bonds alone (costs RM{G * zc0:,.0f}). "
               "Any risk you take is only for extra upside.")

# ---------- 2. Strategies ----------
strats = simulate_strategies(cands[psp_name], method, T, n_scen, mu, sigma, b, r0, F / W0, m, max_dd, fixed_w)
tw = {name: goals.terminal_wealth(r, W0) for name, r in strats.items()}
stats = pd.DataFrame({name: goals.goal_stats(t, G, F) for name, t in tw.items()}).T \
          .sort_values("P(reach goal)", ascending=False)
pick = goals.recommend(stats, max_p_below=tol)

st.subheader("Recommendation")
if pick is None:
    st.warning("No strategy keeps the risk of ending below your minimum within your tolerance. "
               "Try a lower minimum, a higher tolerance, more years or more savings.")
elif stats.loc[pick, "P(reach goal)"] < 0.05:
    st.warning(f"Your goal looks out of reach: no strategy has even a 5% chance of reaching RM{G:,.0f} in {T} years "
               f"(you'd need {r_req:.1%} a year). Consider a lower goal, more years or more savings. "
               f"Meanwhile the safest choice is **{pick}**.")
else:
    st.success(f"**{pick}**: the highest chance of reaching RM{G:,.0f} while keeping the risk of ending "
               f"below RM{F:,.0f} at or under {tol:.0%}.")
if pick is not None:
    s = stats.loc[pick]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Chance of reaching the goal", f"{s['P(reach goal)']:.0%}")
    k2.metric("Chance of ending below minimum", f"{s['P(below floor)']:.1%}")
    k3.metric("Typical outcome (median)", f"RM{s['Median']:,.0f}")
    k4.metric("Bad case (worst 5%)", f"RM{s['Worst 5%']:,.0f}")

st.dataframe(stats.style.format({"P(reach goal)": "{:.1%}", "P(below floor)": "{:.1%}",
                                 "Avg shortfall when below": "RM{:,.0f}", "Median": "RM{:,.0f}",
                                 "Worst 5%": "RM{:,.0f}", "Mean": "RM{:,.0f}"}), width="stretch")

c1, c2 = st.columns(2)
with c1:
    fig = px.scatter(stats.reset_index(names="Strategy"), x="P(below floor)", y="P(reach goal)", text="Strategy",
                     title="Reward vs risk (best = top-left)")
    fig.update_traces(textposition="top center", marker_size=12)
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
with c2:
    show = list(dict.fromkeys([pick or stats.index[0], "100% Growth (PSP)", f"Fixed mix {fixed_w:.0%}/{1 - fixed_w:.0%}"]))
    hist = pd.DataFrame({n: tw[n] for n in show}).melt(var_name="Strategy", value_name="Final wealth (RM)")
    cap = np.percentile(tw["100% Growth (PSP)"], 99)
    fig = px.histogram(hist[hist["Final wealth (RM)"] <= cap], x="Final wealth (RM)", color="Strategy",
                       barmode="overlay", nbins=80, opacity=0.5, title="Final wealth across all futures")
    fig.add_vline(G, line_dash="dash", line_color="green", annotation_text="Goal")
    fig.add_vline(F, line_dash="dash", line_color="red", annotation_text="Minimum")
    st.plotly_chart(fig, width="stretch")

# ---------- 3. Path over time ----------
st.subheader("How your wealth could evolve")
chosen = st.radio("Strategy", list(stats.index), index=list(stats.index).index(pick) if pick else 0, horizontal=True)
paths = goals.wealth_paths(strats[chosen], W0)
q = paths.quantile([0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T
x = q.index / 12
fan = go.Figure()
fan.add_trace(go.Scatter(x=x, y=q[0.95], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fan.add_trace(go.Scatter(x=x, y=q[0.05], fill="tonexty", line=dict(width=0), name="5–95% of futures",
                         fillcolor="rgba(70,130,180,0.2)"))
fan.add_trace(go.Scatter(x=x, y=q[0.75], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fan.add_trace(go.Scatter(x=x, y=q[0.25], fill="tonexty", line=dict(width=0), name="25–75% of futures",
                         fillcolor="rgba(70,130,180,0.4)"))
fan.add_trace(go.Scatter(x=x, y=q[0.5], line=dict(color="steelblue", width=2), name="Median"))
fan.add_hline(G, line_dash="dash", line_color="green", annotation_text="Goal")
fan.add_hline(F, line_dash="dash", line_color="red", annotation_text="Minimum")
fan.update_layout(xaxis_title="Years from today", yaxis_title="Wealth (RM)", yaxis_tickformat=",.0f",
                  title=f"{chosen}: range of outcomes over time")
st.plotly_chart(fan, width="stretch")

# ---------- 4. Does the growth portfolio choice matter? ----------
st.subheader("Does the growth portfolio choice matter?")
st.caption(f"Every Step 2 portfolio gets the same {mu:.1%} expected return, so differences come only from "
           f"its real volatility, drawdowns and crash pattern ({method.lower()}).")
cmp = compare_psps(cands, method, T, n_scen, mu, b, r0, F / W0, m, W0, G, F)
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(cmp.style.format({c: "{:.1%}" for c in cmp.columns})
                 .background_gradient(subset=["Floor strategy: P(reach goal)"], cmap="Greens"), width="stretch")
with c2:
    fig = px.scatter(cmp.reset_index(names="Growth portfolio"), x="Real vol", y="Floor strategy: P(reach goal)",
                     text="Growth portfolio", title="Lower volatility → better odds (same average return)")
    fig.update_traces(textposition="top center", marker_size=11)
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
best = cmp.index[0]
spread = cmp["Floor strategy: P(reach goal)"].max() - cmp["Floor strategy: P(reach goal)"].min()
st.info(f"**{best}** gives the best chance of reaching the goal with floor protection, "
        f"{spread:.0%} points ahead of the worst choice. Bigger swings eat into compounded growth "
        "(volatility drag), so a smoother growth portfolio helps even at the same average return.")

with st.expander("How does this work?"):
    st.markdown(f"""
- **Growth portfolio:** {psp_name} from Step 2 (out-of-sample returns, 60-month lookback). With **bootstrap**, each
  future is built from random 12-month blocks of its real history, shifted to a {mu:.1%} average return so its real
  volatility and crashes are kept but past luck isn't. With **GBM**, returns follow a bell curve with {sigma:.0%} volatility.
- **Goal-hedging bond:** a zero-coupon bond maturing on your goal date, priced with the CIR interest-rate model.
  Its price moves with rates, but held to the goal date it pays a known amount.
- **Floor protection:** each month invests m × cushion in growth, where cushion = savings minus today's value of your minimum.
- **Drawdown limit:** never lets wealth fall more than {max_dd:.0%} below its highest point (safe asset = cash).
- **Recommendation:** among strategies within your risk tolerance, the highest chance of the goal; near-ties
  (within 1 percentage point) go to the safer strategy.
""")
st.caption("Educational simulation, not financial advice. Results depend on the assumptions above; returns are "
           "simulated in RM and ignore currency risk, taxes and fees beyond the model.")
