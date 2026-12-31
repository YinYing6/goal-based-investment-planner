# 🎯 Goal-Based Investment Planner

**Will I reach my goal, and what's the safest way to get there?**

An interactive planner that takes a savings goal (e.g. *RM100k today → RM180k in 10 years, never below RM75k*),
simulates **5,000 possible futures** for markets and interest rates, and recommends the investment strategy with
the best chance of reaching the goal **without breaking the minimum**.

**🔗 Live demo: [https://yying-goal-based-investment-planner.streamlit.app/goal_planner](https://yying-goal-based-investment-planner.streamlit.app/goal_planner)**

![Goal planner](images/planner-1.png)
![Goal planner](images/planner-2.png)
---

## Key findings

| | Finding |
|---|---|
| 🧪 **Fancier isn't better out-of-sample** | Max Sharpe looked best with hindsight (Sharpe 0.90) but kept only **78%** of it out-of-sample, because it depends on return forecasts. Minimum volatility kept **99%**. |
| 🎲 **A great result can be luck** | Min CVaR first "won" (Sharpe 0.97). Re-tested with a longer lookback, the edge disappeared (0.68). This robustness check is why the planner uses minimum volatility. |
| 🛡️ **Floor protection is almost free** | Dynamic floor protection matched all-in growth's chance of the goal (~51%) but **never** ended below the minimum, even with only 4% returns (all-in growth: 5.9% of the time). |
| 📉 **The growth portfolio matters most in bad times** | At the same 7% average return, a max-Sharpe growth portfolio ended below the minimum **26× more often** than minimum volatility (5.2% vs 0.2%), with a bad-case outcome RM20k lower. |
| ⚠️ **History overpromises** | Planning with 2012–2026 returns would have called the goal **88–98% certain**. A conservative assumption gives about a coin flip, so the planner shows ranges, not one optimistic number. |
| 🔄 **Diversification depends on *why* markets fall** | In 2008, Treasuries rose (+27%) while stocks crashed; in 2022's rate shock, long Treasuries fell more than stocks (−31% vs −18%). Gold was the only asset that held up in both. |

---

## How it works

The project builds up in three steps, each with an analysis notebook and an app page.

### 1 · Asset risk ([notebook](notebooks/01_asset_risk_analysis.ipynb))
Monthly returns of 9 ETFs since 2007 (US / international / emerging stocks, Treasuries, gold, REITs):
annualized return and volatility, Sharpe ratio, max drawdown, skewness and kurtosis (Jarque-Bera normality test),
semideviation, historic / Gaussian / Cornish-Fisher VaR, CVaR, correlations, and a three-crisis comparison.

### 2 · Growth portfolio ([notebook](notebooks/02_portfolio_construction.ipynb))
Seven weighting schemes, from *estimates nothing* to *forecasts returns*: equal weight, inverse volatility,
risk parity, global minimum volatility, max diversification, minimum CVaR (solved as a linear programme)
and max Sharpe. They're tested with a **walk-forward backtest** (weights chosen from past data only, yearly
rebalancing, weight drift, 0.1% trading costs), a **fair hindsight test** on the same period, and a
**robustness check** across lookback windows.

![Growth portfolio comparison](images/portfolio.png)

### 3 · Goal simulation ([notebook 03](notebooks/03_goal_simulation.ipynb), [notebook 04](notebooks/04_growth_portfolio_and_goal.ipynb))
- **Growth portfolio (PSP):** block bootstrap of the chosen strategy's real out-of-sample returns (keeps real crashes
  and fat tails), rescaled to a conservative 7% average return. A GBM (bell-curve) alternative is also included.
- **Goal-hedging portfolio (GHP):** a zero-coupon bond maturing on the goal date, priced under the **CIR**
  interest-rate model. Volatile along the way, but a known amount at the goal date.
- **Six strategies:** 100% growth, 100% bond, fixed 60/40, glide path 80→20, **floor protection** (CPPI on the floor's
  present value) and a **drawdown limit**.
- **Recommendation:** the highest chance of reaching the goal among strategies within the user's risk tolerance;
  near-ties go to the safer one.

---

## Tech stack
Python · pandas · NumPy · SciPy (SLSQP optimisation, HiGHS linear programming) · Streamlit · Plotly · Matplotlib ·
yfinance · pytest (45 unit tests, including a no-look-ahead check for the backtest)

## Run it locally
```bash
pip install -r requirements-dev.txt   # app + notebooks + tests
pytest -q                             # 45 tests
streamlit run app.py
```
Prices come from Yahoo Finance and are cached in `data/` (refreshed daily). Toggle **Use demo data** in the sidebar to run offline.

## Project structure
```
app.py                  entry point (navigation)
views/                  app pages: home, asset risk, growth portfolio, goal planner
src/
  config.py             asset universe and planning assumptions
  data.py               price download, monthly returns, demo data
  risk.py               return and risk measures
  portfolio.py          7 weighting schemes + walk-forward backtest
  simulate.py           GBM, CIR interest rates, zero-coupon bonds, block bootstrap
  goals.py              goal strategies (fixed mix, glide path, floor, drawdown) and statistics
notebooks/              01-04 analysis notebooks with formulas, hand checks and findings
tests/                  unit tests checked against hand-worked examples
```

## Limitations
- ETF returns are in USD and treated as RM, so **currency risk is ignored**.
- Stocks and interest rates are simulated **independently**.
- The bootstrap history starts in 2012, so it **excludes 2008**, and bootstrap can't create crashes worse than history.
- No monthly contributions yet; a fixed 3% risk-free rate for Sharpe ratios.

## Acknowledgements
Methods are based on EDHEC Business School's *Investment Management with Python and Machine Learning* specialization
(Coursera). Project scaffolding was built with AI assistance; the analysis, experiments and findings are my own.

*Educational project, not financial advice.*
