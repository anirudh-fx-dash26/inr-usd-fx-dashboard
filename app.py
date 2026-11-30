import pandas as pd, numpy as np, streamlit as st, plotly.graph_objects as go
st.set_page_config(page_title="INR/USD FX Dashboard", layout="wide")
@st.cache_data
def load():
    d = pd.read_csv("fred_inr_usd_dataset.csv", parse_dates=["date"]).set_index("date")
    d.columns = ["S", "cpi_in", "cpi_us", "i_in", "i_us"]
    return d
d = load()
st.title("INR per USD: PPP, Interest Rate Parity and Fisher Effect Dashboard")
st.caption("Data: FRED (DEXINUS, INDCPIALLMINMEI, CPIAUCNS, IRSTCI01INM156N, FEDFUNDS). Monthly, Jan 1999 to Mar 2025. S = INR per 1 USD.")
base = st.sidebar.selectbox("PPP base year (rate assumed at equilibrium)", list(range(1999, 2025)), index=1)
thr = st.sidebar.slider("Fair-value band (+/- %)", 0, 20, 5)
b = d[d.index.year == base]
S0, ci0, cu0 = b.S.mean(), b.cpi_in.mean(), b.cpi_us.mean()
d["S_ppp"] = S0 * (d.cpi_in / ci0) / (d.cpi_us / cu0)
d["mis"] = (d.S / d.S_ppp - 1) * 100
d["infl_in"] = d.cpi_in.pct_change(12) * 100
d["infl_us"] = d.cpi_us.pct_change(12) * 100
d["infl_diff"] = d.infl_in - d.infl_us
d["i_diff"] = d.i_in - d.i_us
d["dS12"] = d.S.pct_change(12) * 100
d["dS1"] = d.S.pct_change() * 100
d["carry_m"] = d.i_diff / 12 - d.dS1
d["carry_idx"] = 100 * (1 + d.carry_m.fillna(0) / 100).cumprod()
d["carry_12"] = d.i_diff - d.dS12
t1, t2, t3 = st.tabs(["PPP & Currency Misalignment", "Interest Rate Parity & Carry Trade Tracker", "International Fisher Effect Diagnostic"])
with t1:
    last = d.iloc[-1]
    m = last.mis
    if m > thr: lab, col = "INR UNDERVALUED vs PPP (USD overvalued)", "#c0392b"
    elif m < -thr: lab, col = "INR OVERVALUED vs PPP (USD undervalued)", "#1e8449"
    else: lab, col = "INR roughly FAIRLY VALUED vs PPP", "#b7950b"
    st.markdown(f"<div style='background:{col};color:white;padding:14px;border-radius:8px;font-size:22px'><b>{lab}</b><br><span style='font-size:15px'>{d.index[-1]:%b %Y}: spot {last.S:.2f} vs PPP-implied {last.S_ppp:.2f} INR/USD, gap {m:+.1f}% (base {base}, band +/-{thr}%)</span></div>", unsafe_allow_html=True)
    f = go.Figure()
    f.add_scatter(x=d.index, y=d.S, name="Actual spot (INR/USD)")
    f.add_scatter(x=d.index, y=d.S_ppp, name="PPP-implied spot", line=dict(dash="dash"))
    f.update_layout(title="Actual Spot vs PPP-Implied Spot Rate", yaxis_title="INR per USD", hovermode="x unified")
    st.plotly_chart(f, width="stretch")
    f = go.Figure(go.Scatter(x=d.index, y=d.mis, fill="tozeroy", name="Misalignment %"))
    f.add_hline(y=thr, line_dash="dot"); f.add_hline(y=-thr, line_dash="dot")
    f.update_layout(title="Misalignment: (Spot / PPP - 1) x 100  (positive = INR undervalued)", yaxis_title="%")
    st.plotly_chart(f, width="stretch")
    st.info("Relative PPP: S_ppp(t) = S_base x (CPI_India(t)/CPI_India,base) / (CPI_US(t)/CPI_US,base). Change the base year in the sidebar.")
with t2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest yield differential (IN - US)", f"{d.i_diff.iloc[-1]:.2f} pp")
    c2.metric("Latest 12m spot change", f"{d.dS12.iloc[-1]:+.2f}%")
    c3.metric("Latest 12m carry return", f"{d.carry_12.iloc[-1]:+.2f}%")
    f = go.Figure()
    f.add_scatter(x=d.index, y=d.i_diff, name="Yield differential (India - US, pp)")
    f.add_bar(x=d.index, y=d.dS12, name="Annual spot change % (+ = INR depreciation)", opacity=.5)
    f.update_layout(title="Yield Differential vs Annual Spot Appreciation/Depreciation", yaxis_title="% / pp", hovermode="x unified")
    st.plotly_chart(f, width="stretch")
    f = go.Figure(go.Scatter(x=d.index, y=d.carry_idx, name="Carry index"))
    f.update_layout(title="Uncovered Carry Trade Profitability Index (borrow USD, hold INR; start = 100)")
    st.plotly_chart(f, width="stretch")
    v = d.dropna()
    hit = (v.carry_12 > 0).mean() * 100
    uip = np.corrcoef(v.i_diff, v.dS12)[0, 1]
    st.markdown(f"**Carry index end value:** {d.carry_idx.iloc[-1]:.1f} | **Months with positive 12m carry:** {hit:.0f}% | **Corr(yield diff, realised depreciation):** {uip:.2f}")
    st.info("UIP holds if depreciation = yield differential, so carry return ~ 0 on average. Mean 12m carry here: "
            f"{v.carry_12.mean():+.2f}%, i.e. UIP {'is rejected: carry was profitable' if v.carry_12.mean() > 1 else 'roughly holds' if abs(v.carry_12.mean()) <= 1 else 'is rejected: carry lost money'}. "
            "Covered parity (CIP) needs forward rates, which FRED does not provide; CIP is assumed to hold so forward premium = yield differential.")
with t3:
    v = d.dropna(subset=["infl_diff", "i_diff"])
    x, y = v.infl_diff.values, v.i_diff.values
    beta, a = np.polyfit(x, y, 1); r2 = np.corrcoef(x, y)[0, 1] ** 2
    f = go.Figure(go.Scatter(x=x, y=y, mode="markers", text=v.index.strftime("%b %Y"), name="Months", marker=dict(color=np.arange(len(x)), colorscale="Viridis")))
    xs = np.array([x.min(), x.max()]); f.add_scatter(x=xs, y=a + beta * xs, name="OLS fit")
    f.add_scatter(x=xs, y=xs, name="Exact Fisher (slope 1, intercept 0)", line=dict(dash="dash"))
    f.update_layout(title="Inflation Differential vs Interest Rate Differential", xaxis_title="Inflation diff (IN - US, pp, YoY CPI)", yaxis_title="Nominal interest diff (IN - US, pp)")
    st.plotly_chart(f, width="stretch")
    f = go.Figure()
    f.add_scatter(x=v.index, y=v.infl_diff, name="Inflation differential")
    f.add_scatter(x=v.index, y=v.i_diff, name="Interest differential", yaxis="y2")
    f.update_layout(title="Dual-axis view over time", yaxis=dict(title="Inflation diff pp"), yaxis2=dict(title="Interest diff pp", overlaying="y", side="right"), hovermode="x unified")
    st.plotly_chart(f, width="stretch")
    verdict = "SUPPORTED: rate gaps track inflation gaps" if (r2 > .3 and .5 <= beta <= 1.5) else "WEAK / NOT SUPPORTED: rate gaps do not move one-for-one with inflation gaps"
    st.markdown(f"**Regression:** i_diff = {a:.2f} + {beta:.2f} x infl_diff, R² = {r2:.2f}, n = {len(x)}  \n**Diagnostic:** {verdict}")
    st.info("International Fisher Effect: (i_IN - i_US) ~ expected inflation differential (using realised YoY inflation as proxy). Test: slope near 1 and decent R².")
with st.expander("View dataset"):
    st.dataframe(d)
