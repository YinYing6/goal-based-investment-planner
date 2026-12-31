"""
Goal-Based Investment Planner - entry point.

Run locally:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Goal-Based Investment Planner", page_icon="🎯", layout="wide")

pages = st.navigation({
    "": [st.Page("views/home.py", title="Home", icon="🏠", default=True)],
    "The planner": [st.Page("views/3_goal_planner.py", title="Goal planner", icon="🎯")],
    "How it was built": [
        st.Page("views/1_asset_risk.py", title="1 · Asset risk", icon="📊"),
        st.Page("views/2_portfolio_construction.py", title="2 · Growth portfolio", icon="📈"),
    ],
})
pages.run()
