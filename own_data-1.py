"""Bring-your-own-data mode: upload any customer CSV, train a churn model on its own columns, explore results."""
import numpy as np
import pandas as pd
import streamlit as st

import train_any as ta

MAX_ROWS = 10000
NONE = "(none)"
GUESS = ("churn", "attrit", "cancel", "exited", "left", "status")
SAMPLE_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def _read(up):
    try:
        return pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read that file as a CSV: {e}")
        return None


def render():
    st.title("Customer Retention Intelligence")
    st.warning("Public demo. Use anonymised data only: remove names, phone numbers and emails before uploading. "
               "The file is held in memory for your session and is not intentionally saved.")
    st.markdown("Upload your customer history, one row per customer, with a column showing who left. "
                "The app builds a churn model on **your own columns**, then shows who is at risk, why, "
                "and what it could cost you.")

    up = st.file_uploader("Customer history CSV", type="csv", key="hist")
    df, name = None, None
    if up is not None:
        df, name = _read(up), f"{up.name}-{up.size}"
    elif st.button("No data handy? Use the public IBM Telco sample"):
        st.session_state["sample"] = True
    if df is None and up is None and st.session_state.get("sample"):
        df, name = pd.read_csv(SAMPLE_URL), "sample"
    if df is None:
        return
    if st.session_state.get("src") != name:
        st.session_state["src"] = name
        st.session_state.pop("own", None)

    st.caption(f"{len(df):,} rows and {df.shape[1]} columns")
    st.dataframe(df.head(5), use_container_width=True, hide_index=True)

    cols = list(df.columns)
    two_valued = [c for c in cols if df[c].nunique(dropna=True) == 2]
    guess = next((c for c in cols if any(k in c.lower() for k in GUESS) and c in two_valued), None)
    guess = guess or (two_valued[0] if two_valued else cols[0])
    c1, c2 = st.columns(2)
    target = c1.selectbox("Churn column (shows who left)", cols, index=cols.index(guess))
    vals = sorted(df[target].dropna().astype(str).str.strip().unique())
    if len(vals) != 2:
        st.error(f"'{target}' has {len(vals)} different values, so it can't be the churn column. "
                 "Pick the column that shows who left (exactly two values, for example Yes/No or 1/0).")
        if two_valued:
            st.info("Columns in your file with exactly two values: " + ", ".join(two_valued))
        else:
            st.info("None of your columns has exactly two values, so there is no churn label yet. "
                    "Add a column such as churned = 1 (left) or 0 (stayed), then upload again.")
        return
    default_pos = next((i for i, v in enumerate(vals) if v.lower() in ta.POSITIVE_WORDS), len(vals) - 1)
    positive = c2.selectbox("Which value means the customer left?", vals, index=default_pos)
    id_col = c1.selectbox("Customer ID column (optional)", [NONE] + cols)
    rev = c2.selectbox("Revenue per customer per period, e.g. monthly fee (optional)", [NONE] + cols)
    ignore = st.multiselect("Columns to ignore (names, notes, or anything that reveals the outcome)",
                            [c for c in cols if c != target])
    cur_up = st.file_uploader("Optional: a separate file of current customers to score (same columns, "
                              "no churn column needed)", type="csv", key="cur")

    if st.button("Train model on my data", type="primary"):
        d = df
        if len(d) > MAX_ROWS:
            d = d.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
            st.info(f"Large file: a random sample of {MAX_ROWS:,} rows is used to keep this demo responsive.")
        id_c, rev_c = (None if id_col == NONE else id_col), (None if rev == NONE else rev)
        with st.spinner("Training on your data. This takes 1 to 3 minutes..."):
            try:
                res = ta.fit_churn_model(d, target, id_c, rev_c, positive, ignore, search_iter=5,
                                         n_jobs=1, cv_folds=3, score_training=False)
                if cur_up is not None:
                    cur = _read(cur_up)
                    adf = None if cur is None else cur.reset_index(drop=True)
                else:
                    adf = None
                if adf is None:
                    adf = res["df"][res["y"] == 0]
                active, _, _ = ta.score_frame(res["bundle"], adf, id_c, rev_c, max_reasons=2000)
                st.session_state["own"] = {"res": res, "active": active, "adf": adf,
                                           "id": id_c, "rev": rev_c, "own_current": cur_up is not None}
            except ValueError as e:
                st.error(str(e))
                st.session_state.pop("own", None)
    if "own" in st.session_state:
        _results(st.session_state["own"])


def _results(own):
    res, active, adf = own["res"], own["active"], own["adf"]
    info, m = res["info"], res["metrics"]
    has_rev = "revenue_at_risk" in active.columns
    for w in res["warnings"]:
        st.warning(w)
    t_over, t_risk, t_sim, t_rep = st.tabs(["Overview", "At-risk customers", "What-if simulator", "Report"])

    with t_over:
        a, b, c, d = st.columns(4)
        a.metric("Customers in history", f"{info['n']:,}")
        b.metric("Churn rate", f"{info['churn_rate']:.1%}")
        c.metric("Model ROC-AUC (test)", f"{m['auc']:.3f}")
        if has_rev:
            d.metric("Revenue at risk per period", f"{active['revenue_at_risk'].sum():,.0f}")
        else:
            d.metric("High-risk customers", f"{(active.risk_level == 'High').sum():,}")
        left, right = st.columns(2)
        left.subheader("Customers by risk level")
        left.bar_chart(active.risk_level.value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
        right.subheader("Top churn drivers")
        right.bar_chart(res["drivers"].head(10).set_index("feature")["importance"])
        who = "your current-customer file" if own["own_current"] else "customers in your history who have not left"
        st.caption(f"Risk levels and revenue are for {who}. Scores for customers the model trained on look slightly "
                   f"more confident than they would for new customers. Drivers: {res['drivers_method']}.")

    with t_risk:
        levels = st.multiselect("Risk level", ["High", "Medium", "Low"], default=["High"], key="lv")
        view = active[active.risk_level.isin(levels)]
        st.caption(f"{len(view):,} customers" + (f" | {view.revenue_at_risk.sum():,.0f} revenue at risk" if has_rev else ""))
        show = [c for c in ["customer", "churn_prob", "risk_level", "revenue_at_risk", "top_reasons"] if c in view.columns]
        st.dataframe(view[show].head(200), use_container_width=True, hide_index=True)
        st.download_button("Download scored list (CSV)", active.to_csv(index=False), "at_risk_customers.csv", "text/csv")
        if len(view):
            pick = st.selectbox("Inspect a customer", list(view.head(200).index),
                                format_func=lambda i: str(view.loc[i, "customer"]), key="pick")
            st.markdown(f"**Churn risk:** {view.loc[pick, 'churn_prob']:.1%} ({view.loc[pick, 'risk_level']})")
            st.markdown("**Main drivers:** " + (view.loc[pick, "top_reasons"] or "not available"))
            feats = res["bundle"]["meta"]["features"]
            st.dataframe(adf.loc[[pick], feats].T.astype(str).rename(columns={pick: "value"}), use_container_width=True)

    with t_sim:
        _simulator(own)

    with t_rep:
        report = ta.build_report(res, chart=False)
        st.markdown(report)
        st.download_button("Download report (Markdown)", report, "churn_report.md", "text/markdown")


def _simulator(own):
    res, active, adf = own["res"], own["active"], own["adf"]
    prep, model, hist = res["bundle"]["prep"], res["bundle"]["model"], res["df"]
    editable = [c for c in prep.num_cols + prep.cat_cols if c not in prep.date_cols]
    if not editable:
        st.info("No editable features for the simulator.")
        return
    cand = list(active.head(200).index)
    pick = st.selectbox("Customer", cand, format_func=lambda i: str(active.loc[i, "customer"]), key="pick2")
    base = adf.loc[pick, prep.num_cols + prep.cat_cols].to_dict()
    defaults = [f for f in res["drivers"]["feature"] if f in editable][:3]
    chosen = st.multiselect("Features to change", editable, default=defaults, key="chg")

    def num_value(v):
        x = ta._to_num(pd.Series([v])).iloc[0]
        return 0.0 if pd.isna(x) else float(x)

    new = dict(base)
    for f in chosen:
        if f in prep.cat_cols:
            opts = sorted(hist[f].dropna().astype(str).str.strip().unique())
            cur = str(base[f]).strip()
            new[f] = st.selectbox(f, opts, index=opts.index(cur) if cur in opts else 0, key=f"w_{f}")
        else:
            new[f] = st.number_input(f, value=num_value(base[f]), key=f"w_{f}")

    def risk(rows):
        return model.predict_proba(prep.transform(pd.DataFrame(rows)))[:, 1]

    p0, p1 = float(risk([base])[0]), float(risk([new])[0])
    m1, m2 = st.columns(2)
    m1.metric("Current risk", f"{p0:.1%}")
    m2.metric("Simulated risk", f"{p1:.1%}", f"{(p1 - p0) * 100:+.1f} pts", delta_color="inverse")

    st.markdown("**Try every option for one feature**")
    feat = st.selectbox("Feature", editable, key="try")
    if feat in prep.cat_cols:
        variants = sorted(hist[feat].dropna().astype(str).str.strip().unique())
    else:
        cur = num_value(base[feat])
        variants = [round(cur * k, 4) for k in (0.8, 0.9, 1.0, 1.1, 1.2)]
    probs = risk([{**base, feat: v} for v in variants])
    table = pd.DataFrame({"option": [str(v) for v in variants], "risk": [f"{p:.1%}" for p in probs],
                          "change (pts)": [round((p - p0) * 100, 1) for p in probs]})
    st.dataframe(table.sort_values("change (pts)"), use_container_width=True, hide_index=True)
    st.caption("Estimated impact from the model, not a guaranteed outcome. The model learned associations, "
               "so test any change with a real experiment before relying on it.")
