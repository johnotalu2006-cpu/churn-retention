"""Customer Retention Intelligence dashboard. Run: streamlit run dashboard.py"""
import os

import numpy as np
import pandas as pd
import streamlit as st

if not os.path.exists("churn_model_calibrated.joblib"):
    import train  # noqa: F401  (builds the model files on first run)

from app import COLUMNS, cal, ranked_actions, risk_level, top_reasons

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

st.set_page_config(page_title="Retention Intelligence", layout="wide")


@st.cache_data
def load():
    df = pd.read_csv(URL)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    out = df[["customerID"] + COLUMNS].copy()
    p = cal.predict_proba(out[COLUMNS])[:, 1]
    out["churn_prob"] = p
    out["risk_level"] = [risk_level(v) for v in p]
    out["rev_at_risk"] = p * out["MonthlyCharges"]
    return out


data = load()
st.title("Customer Retention Intelligence")
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "At-risk customers", "What-if simulator", "Score your own data"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(data):,}")
    c2.metric("Average churn risk", f"{data.churn_prob.mean():.1%}")
    c3.metric("Monthly revenue at risk", f"${data.rev_at_risk.sum():,.0f}")
    c4.metric("Annual revenue at risk", f"${data.rev_at_risk.sum() * 12:,.0f}")
    left, right = st.columns(2)
    left.subheader("Revenue at risk by contract")
    left.bar_chart(data.groupby("Contract").rev_at_risk.sum())
    right.subheader("Customers by risk level")
    right.bar_chart(data.risk_level.value_counts().reindex(["Low", "Medium", "High"]))

with tab2:
    f1, f2 = st.columns(2)
    levels = f1.multiselect("Risk level", ["High", "Medium", "Low"], default=["High"])
    all_contracts = sorted(data.Contract.unique())
    contracts = f2.multiselect("Contract", all_contracts, default=all_contracts)
    view = data[data.risk_level.isin(levels) & data.Contract.isin(contracts)]
    view = view.sort_values("rev_at_risk", ascending=False)
    st.caption(f"{len(view):,} customers | ${view.rev_at_risk.sum():,.0f} per month at risk")
    cols = ["customerID", "Contract", "tenure", "MonthlyCharges", "churn_prob", "risk_level", "rev_at_risk"]
    st.dataframe(view[cols].head(200), use_container_width=True, hide_index=True)

    if len(view):
        cid = st.selectbox("Inspect a customer", view.customerID.head(200))
        row = data[data.customerID == cid]
        x1 = row[COLUMNS].reset_index(drop=True)
        p = float(row.churn_prob.iloc[0])
        st.markdown(f"**Churn risk:** {p:.1%} ({risk_level(p)})")
        reasons = top_reasons(x1)[0]
        st.markdown("**Main drivers:** " + (", ".join(reasons) if reasons else "none flagged"))
        acts = ranked_actions(x1, np.array([p]))[0]
        if acts:
            st.markdown("**Recommended actions (model-estimated impact):**")
            for a in acts:
                st.write(f"- {a['action']}: about {a['estimated_risk_reduction_pts']} points lower risk")
        else:
            st.markdown("**Recommended actions:** Monitor only")

with tab3:
    ranked = data.sort_values("rev_at_risk", ascending=False).customerID.head(200)
    cid = st.selectbox("Customer", ranked, key="sim")
    base = data[data.customerID == cid][COLUMNS].iloc[0].to_dict()

    def opts(col):
        o = sorted(data[col].unique())
        return o, o.index(base[col])

    a, b = st.columns(2)
    charges = a.slider("Monthly charges", 15.0, 125.0, float(base["MonthlyCharges"]))
    o, i = opts("Contract")
    contract = a.selectbox("Contract", o, index=i)
    o, i = opts("PaymentMethod")
    pay = a.selectbox("Payment method", o, index=i)
    o, i = opts("TechSupport")
    tech = b.selectbox("Tech support", o, index=i)
    o, i = opts("OnlineSecurity")
    sec = b.selectbox("Online security", o, index=i)

    new = {**base, "MonthlyCharges": charges, "Contract": contract,
           "PaymentMethod": pay, "TechSupport": tech, "OnlineSecurity": sec}
    p0 = float(cal.predict_proba(pd.DataFrame([base])[COLUMNS])[0, 1])
    p1 = float(cal.predict_proba(pd.DataFrame([new])[COLUMNS])[0, 1])
    m1, m2 = st.columns(2)
    m1.metric("Current risk", f"{p0:.1%}")
    m2.metric("Simulated risk", f"{p1:.1%}", f"{(p1 - p0) * 100:+.1f} pts", delta_color="inverse")
    st.caption("Estimated impact from the model, not a guaranteed outcome.")

with tab4:
    st.warning("Public demo. Upload sample or anonymised data only, not real customer records.")
    st.write("Upload a CSV with these columns (customerID is optional): " + ", ".join(COLUMNS))
    st.download_button("Download CSV template", ",".join(["customerID"] + COLUMNS) + "\n",
                       "template.csv", "text/csv")
    up = st.file_uploader("Customer CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing = [c for c in COLUMNS if c not in raw.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            for c in ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]:
                raw[c] = pd.to_numeric(raw[c], errors="coerce")
            n_before = len(raw)
            raw = raw.dropna(subset=["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]).reset_index(drop=True)
            if n_before - len(raw):
                st.warning(f"{n_before - len(raw)} rows with missing or invalid numbers were skipped.")
            scored = raw.copy()
            scored["churn_prob"] = cal.predict_proba(raw[COLUMNS])[:, 1]
            scored["risk_level"] = [risk_level(v) for v in scored.churn_prob]
            scored["rev_at_risk"] = scored.churn_prob * scored.MonthlyCharges
            scored = scored.sort_values("rev_at_risk", ascending=False)
            m1, m2, m3 = st.columns(3)
            m1.metric("Customers scored", f"{len(scored):,}")
            m2.metric("High risk", f"{(scored.risk_level == 'High').sum():,}")
            m3.metric("Monthly revenue at risk", f"${scored.rev_at_risk.sum():,.0f}")
            show = [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges"] if c in scored.columns]
            st.dataframe(scored[show + ["churn_prob", "risk_level", "rev_at_risk"]].head(200),
                         use_container_width=True, hide_index=True)
            st.download_button("Download scored CSV", scored.to_csv(index=False),
                               "scored_customers.csv", "text/csv")
            st.caption("The model was trained on the public IBM Telco dataset. Validate it on your own "
                       "history before using these scores for business decisions.")
