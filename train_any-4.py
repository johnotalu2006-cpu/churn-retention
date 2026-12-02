"""Generic churn trainer: train a churn model on ANY customer CSV.

Train:
    python train_any.py customers.csv --target Churn --id CustomerID --revenue MonthlyFee
Train and score a file of current customers (no churn column needed):
    python train_any.py history.csv --target Churn --id CustomerID --revenue MonthlyFee --score current.csv
Score again later with a saved model:
    python train_any.py --load churn_output/model_bundle.joblib --score current.csv

Options:
    --positive VALUE     the target value that means "churned" (needed if it is not obvious)
    --exclude COL ...    columns to ignore (for example a "Churn Reason" column that leaks the answer)
    --out FOLDER         output folder (default churn_output)
Outputs: report.md, scored_customers.csv, drivers.png, model_bundle.joblib, meta.json
"""
import argparse
import importlib
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:  # still works, with a different boosting model and no SHAP reasons
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_XGB = False

warnings.filterwarnings("ignore")

POSITIVE_WORDS = {"yes", "y", "true", "1", "churn", "churned", "left", "exited", "cancelled",
                  "canceled", "lost", "inactive", "attrited", "attrited customer"}
NEGATIVE_WORDS = {"no", "n", "false", "0", "retained", "stayed", "active", "existing", "existing customer"}


# ---------------------------------------------------------------- data preparation
def _to_num(s):
    t = s.astype(str).str.strip().str.replace(r"[,$€£₦%]", "", regex=True)
    return pd.to_numeric(t, errors="coerce").astype("float64")


def _blank(s):
    return s.isna() | (s.astype(str).str.strip() == "")


class Prep:
    """Learns how to turn a raw customer table into model-ready columns, and reuses that on new data."""

    def __init__(self, drop_cols):
        self.drop_cols = list(drop_cols)

    def fit(self, df):
        self.num_cols, self.cat_cols = [], []
        self.numeric_from_text, self.date_cols, self.dropped = [], {}, {}
        n = len(df)
        for c in df.columns:
            if c in self.drop_cols:
                continue
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                self.num_cols.append(c)
                continue
            if pd.api.types.is_numeric_dtype(s):
                nun = s.nunique(dropna=True)
                if nun <= 1:
                    self.dropped[c] = "constant or empty"
                elif "id" in c.lower().replace("_", " ").split()[-1:] and nun / max(n, 1) > 0.95:
                    self.dropped[c] = "looks like an ID"
                else:
                    self.num_cols.append(c)
                continue
            nn = ~_blank(s)
            if nn.sum() == 0:
                self.dropped[c] = "empty"
                continue
            if _to_num(s)[nn].notna().mean() >= 0.9:
                self.numeric_from_text.append(c)
                self.num_cols.append(c)
                continue
            dt = pd.to_datetime(s.astype(str).str.strip(), errors="coerce")
            if dt[nn].notna().mean() >= 0.9:
                self.date_cols[c] = dt.max()
                self.num_cols.append(c)
                continue
            nun = s.astype(str).str.strip()[nn].nunique()
            if nun <= 1:
                self.dropped[c] = "constant"
            elif nun > 50 and nun / nn.sum() > 0.5:
                self.dropped[c] = "looks like a name, ID or free text"
            else:
                self.cat_cols.append(c)
        return self

    def transform(self, df):
        missing = [c for c in self.num_cols + self.cat_cols if c not in df.columns]
        if missing:
            raise ValueError("These columns are missing from the data: " + ", ".join(missing))
        out = pd.DataFrame(index=df.index)
        for c in self.num_cols:
            if c in self.date_cols:
                dt = pd.to_datetime(df[c].astype(str).str.strip(), errors="coerce")
                out[c] = (self.date_cols[c] - dt).dt.days.astype("float64")
            elif c in self.numeric_from_text:
                out[c] = _to_num(df[c])
            else:
                out[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        for c in self.cat_cols:
            t = df[c].astype(str).str.strip()
            out[c] = t.where(~_blank(df[c]), "missing").astype(str)
        return out


def make_target(s, positive):
    """Returns a 0/1 Series (NaN where the label is missing) and a note on what 1 means."""
    if positive is not None:
        key = str(positive).strip().lower()
        y = (s.astype(str).str.strip().str.lower() == key).astype(float)
        return y.where(s.notna()), f"'{positive}' means churned"
    vals = sorted(s.dropna().astype(str).str.strip().str.lower().unique())
    if len(vals) != 2:
        raise ValueError(f"The churn column has {len(vals)} different values ({vals[:6]}). It needs exactly 2 "
                         "(or name the value that means churned).")
    pos = [v for v in vals if v in POSITIVE_WORDS]
    neg = [v for v in vals if v in NEGATIVE_WORDS]
    if len(pos) == 1 and len(neg) == 1:
        return make_target(s, pos[0])
    raise ValueError(f"I can't tell which value means churned (found {vals}). Name it with --positive VALUE.")


def build_pre(prep):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)
    return ColumnTransformer([("num", num, prep.num_cols), ("cat", cat, prep.cat_cols)], sparse_threshold=0)


def make_estimator(spw):
    if HAVE_XGB:
        clf = XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=42)
        space = {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [2, 3, 4, 5],
                 "clf__learning_rate": [0.01, 0.03, 0.05, 0.1], "clf__subsample": [0.7, 0.8, 1.0],
                 "clf__colsample_bytree": [0.7, 0.8, 1.0], "clf__min_child_weight": [1, 3, 5]}
    else:
        clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
        space = {"clf__max_depth": [2, 3, 4, None], "clf__learning_rate": [0.03, 0.05, 0.1],
                 "clf__max_iter": [100, 200, 300], "clf__min_samples_leaf": [10, 20, 40]}
    return clf, space


# ---------------------------------------------------------------- explanations
def _fmt(v):
    return f"{v:.4g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)


def _orig_names(pre_f, cat_cols):
    out = []
    for n in pre_f.get_feature_names_out():
        if n.startswith("num__"):
            out.append(n[5:])
        else:
            rest = n[5:]
            cands = [c for c in cat_cols if rest.startswith(c + "_")]
            out.append(max(cands, key=len) if cands else rest)
    return out


def shap_aggregated(bundle, X):
    """SHAP values summed back to the original columns."""
    import shap
    raw = bundle["raw"]
    pre_f, clf = raw.named_steps["pre"], raw.named_steps["clf"]
    xt = np.asarray(pre_f.transform(X))
    sv = shap.TreeExplainer(clf).shap_values(xt)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    orig = _orig_names(pre_f, bundle["prep"].cat_cols)
    uniq = list(dict.fromkeys(orig))
    pos = {u: [i for i, o in enumerate(orig) if o == u] for u in uniq}
    agg = np.column_stack([sv[:, pos[u]].sum(axis=1) for u in uniq])
    return agg, uniq


def top_reasons(bundle, X, k=3):
    agg, uniq = shap_aggregated(bundle, X)
    res = []
    for i in range(len(X)):
        order = np.argsort(-agg[i])[:k]
        res.append("; ".join(f"{uniq[j]}={_fmt(X.iloc[i][uniq[j]])}" for j in order if agg[i, j] > 0))
    return res


def score_frame(bundle, df, id_col=None, revenue_col=None, reasons=True, max_reasons=20000):
    prep, cal, meta = bundle["prep"], bundle["model"], bundle["meta"]
    X = prep.transform(df)
    p = cal.predict_proba(X)[:, 1]
    thr = meta["threshold"]
    out = pd.DataFrame(index=df.index)
    out["customer"] = df[id_col].values if id_col and id_col in df.columns else np.arange(1, len(df) + 1)
    out["churn_prob"] = p.round(4)
    out["risk_level"] = np.where(p >= thr, "High", np.where(p >= thr / 2, "Medium", "Low"))
    if revenue_col and revenue_col in df.columns:
        out["revenue_at_risk"] = (p * _to_num(df[revenue_col])).round(2)
    out["top_reasons"] = ""
    if reasons and HAVE_XGB:
        try:
            idx = np.where(out["risk_level"].values != "Low")[0]
            if len(idx) > max_reasons:
                idx = idx[np.argsort(-p[idx])[:max_reasons]]
            if len(idx):
                out.iloc[idx, out.columns.get_loc("top_reasons")] = top_reasons(bundle, X.iloc[idx])
        except Exception as e:
            print("Note: per-customer reasons were skipped:", e)
    sort_col = "revenue_at_risk" if "revenue_at_risk" in out else "churn_prob"
    return out.sort_values(sort_col, ascending=False), X, p


def global_drivers(bundle, X_te, y_te):
    """Returns (method, DataFrame of feature, importance)."""
    try:
        if not HAVE_XGB:
            raise RuntimeError("shap needs xgboost here")
        sample = X_te.sample(min(len(X_te), 3000), random_state=42)
        agg, uniq = shap_aggregated(bundle, sample)
        imp = np.abs(agg).mean(axis=0)
        method = "mean absolute SHAP value"
    except Exception:
        r = permutation_importance(bundle["raw"], X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=42)
        uniq, imp = list(X_te.columns), r.importances_mean
        method = "permutation importance (drop in AUC)"
    d = pd.DataFrame({"feature": uniq, "importance": np.asarray(imp, dtype="float64")}).sort_values("importance", ascending=False)
    return method, d.reset_index(drop=True)


# ---------------------------------------------------------------- reporting
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def save_drivers_chart(drivers, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = drivers.head(10).iloc[::-1]
    plt.figure(figsize=(7, 4))
    plt.barh(top["feature"], top["importance"])
    plt.title("Top churn drivers")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---------------------------------------------------------------- training
def fit_churn_model(df, target, id_col=None, revenue_col=None, positive=None, exclude=(),
                    search_iter=15, n_jobs=-1, cv_folds=5, score_training=True):
    """Train, calibrate and evaluate a churn model on any customer table. Raises ValueError on bad input."""
    for label, col in [("churn", target), ("ID", id_col), ("revenue", revenue_col)]:
        if col and col not in df.columns:
            raise ValueError(f"The {label} column '{col}' is not in the file. Columns found: {list(df.columns)}")
    y_all, target_note = make_target(df[target], positive)
    keep = y_all.notna().values
    df, y = df[keep].reset_index(drop=True), y_all[keep].astype(int).reset_index(drop=True)
    n, pos = len(df), int(y.sum())
    if pos < 20 or n - pos < 20:
        raise ValueError(f"Not enough examples: {pos} churned and {n - pos} retained. At least 20 of each are needed.")
    warnings_list = []
    if n < 1000:
        warnings_list.append(f"Only {n} customers. Results will be unstable; treat them as indicative.")
    if pos < 200:
        warnings_list.append(f"Only {pos} churned customers. Fewer than about 200 makes the model unreliable.")

    prep = Prep([target] + ([id_col] if id_col else []) + list(exclude)).fit(df)
    X = prep.transform(df)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns were found.")
    for c, why in prep.dropped.items():
        warnings_list.append(f"Column '{c}' was ignored ({why}).")
    for c in prep.num_cols:  # a single column that almost perfectly predicts churn usually leaks the answer
        col = X[c].fillna(X[c].median())
        if col.nunique() > 1:
            auc_c = roc_auc_score(y, col)
            if auc_c > 0.90 or auc_c < 0.10:
                warnings_list.append(f"Column '{c}' predicts churn almost perfectly on its own (AUC {max(auc_c, 1 - auc_c):.2f}). "
                                     "It may leak the answer; consider ignoring it.")

    tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()

    base = Pipeline([("pre", build_pre(prep)), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])
    base.fit(X_tr, y_tr)
    base_auc = roc_auc_score(y_te, base.predict_proba(X_te)[:, 1])

    est, space = make_estimator(spw)
    search = RandomizedSearchCV(Pipeline([("pre", build_pre(prep)), ("clf", est)]), space,
                                n_iter=min(search_iter, 30), scoring="roc_auc",
                                cv=StratifiedKFold(cv_folds, shuffle=True, random_state=42),
                                random_state=42, n_jobs=n_jobs)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_
    cal = CalibratedClassifierCV(best, method="sigmoid", cv=cv_folds).fit(X_tr, y_tr)

    # choose the cutoff on out-of-fold training predictions, not on the test set
    oof = cross_val_predict(CalibratedClassifierCV(best, method="sigmoid", cv=3), X_tr, y_tr,
                            cv=StratifiedKFold(cv_folds, shuffle=True, random_state=1), method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    thr = float(grid[int(np.argmax([f1_score(y_tr, oof >= t, zero_division=0) for t in grid]))])

    proba_te = cal.predict_proba(X_te)[:, 1]
    auc, ap = roc_auc_score(y_te, proba_te), average_precision_score(y_te, proba_te)
    if auc > 0.97:
        warnings_list.append(f"Test AUC of {auc:.3f} is unusually high for churn data. Check for columns that "
                             "reveal the outcome (for example an account status or cancellation field) and ignore them.")
    rows = []
    for t in sorted(set(list(np.round(np.arange(0.10, 0.71, 0.10), 2)) + [thr])):
        rows.append({"threshold": f"{t:.2f}" + (" (chosen)" if t == thr else ""),
                     "precision": round(precision_score(y_te, proba_te >= t, zero_division=0), 3),
                     "recall": round(recall_score(y_te, proba_te >= t, zero_division=0), 3),
                     "f1": round(f1_score(y_te, proba_te >= t, zero_division=0), 3),
                     "flagged %": round(float((proba_te >= t).mean() * 100), 1)})

    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"), "target": target,
            "target_note": target_note, "id_col": id_col, "revenue_col": revenue_col,
            "threshold": thr, "rows": n, "churn_rate": round(pos / n, 4),
            "features": prep.num_cols + prep.cat_cols, "dropped": prep.dropped,
            "test_auc": round(auc, 4), "baseline_logistic_auc": round(base_auc, 4),
            "cv_auc": round(float(search.best_score_), 4), "uses_xgboost": HAVE_XGB}
    bundle = {"prep": prep, "model": cal, "raw": best, "meta": meta}
    method, drivers = global_drivers(bundle, X_te, y_te)

    scored = None
    if score_training:
        scored, _, _ = score_frame(bundle, df, id_col, revenue_col)
        scored["used_in_training"] = np.isin(scored.index, tr)

    revenue_check = None
    if revenue_col:
        rev_te = _to_num(df[revenue_col]).iloc[te].fillna(0).values
        pred_rev, act_rev = float((proba_te * rev_te).sum()), float(rev_te[y_te.values == 1].sum())
        revenue_check = {"predicted": pred_rev, "actual": act_rev, "ratio": pred_rev / act_rev if act_rev else float("nan")}

    return {"bundle": bundle, "df": df, "y": y, "scored": scored, "drivers": drivers, "drivers_method": method,
            "thr_table": pd.DataFrame(rows), "warnings": warnings_list, "revenue_check": revenue_check,
            "info": {"n": n, "pos": pos, "churn_rate": pos / n, "n_num": len(prep.num_cols), "n_cat": len(prep.cat_cols),
                     "test_n": len(te), "target": target, "target_note": target_note,
                     "model_name": "XGBoost" if HAVE_XGB else "HistGradientBoosting (xgboost not installed)"},
            "metrics": {"auc": auc, "ap": ap, "base_auc": base_auc, "cv_auc": float(search.best_score_), "thr": thr,
                        "mean_pred": float(proba_te.mean()), "mean_actual": float(y_te.mean())}}


def build_report(res, chart=True, extra_files=""):
    i, m, thr = res["info"], res["metrics"], res["metrics"]["thr"]
    gain = m["auc"] - m["base_auc"]
    verdict = (f"The tuned model beats a simple logistic regression by {gain:.3f} AUC." if gain >= 0.01 else
               "The tuned model is not clearly better than a simple logistic regression; "
               "the simpler model may be a better choice for this data.")
    rev = ""
    if res["revenue_check"]:
        r = res["revenue_check"]
        rev = (f"\n## Revenue check (test customers only)\n- Predicted revenue at risk: {r['predicted']:,.2f}\n"
               f"- Revenue of customers who actually churned: {r['actual']:,.2f}\n"
               f"- Ratio predicted / actual: {r['ratio']:.2f} (close to 1.0 means the estimate is well calibrated)\n"
               "- Revenue figures are per the period of the revenue column (for example per month).\n")
    warn = ("\n## Warnings\n" + "\n".join(f"- {w}" for w in res["warnings"]) + "\n") if res["warnings"] else ""
    img = "\n![drivers](drivers.png)\n" if chart else ""
    return f"""# Churn model report

## Data
- Customers: {i['n']:,} ({i['pos']:,} churned, {i['churn_rate']:.1%})
- Target: `{i['target']}` ({i['target_note']})
- Columns used: {i['n_num'] + i['n_cat']} ({i['n_num']} numeric, {i['n_cat']} categorical)
- Model: {i['model_name']}, tuned with cross-validation, probabilities calibrated
- Split: random 80/20, stratified. Test customers: {i['test_n']:,}
{warn}
## Performance on held-out test customers
- ROC-AUC: **{m['auc']:.3f}** (cross-validated on training data: {m['cv_auc']:.3f})
- Average precision: {m['ap']:.3f} (a random model scores about {i['churn_rate']:.3f})
- Simple logistic regression baseline AUC: {m['base_auc']:.3f}. {verdict}
- Chosen cutoff: **{thr:.2f}**, picked on training data only (not on the test set). Customers at or above it are High risk, from {thr / 2:.2f} Medium.
- Calibration check: average predicted churn {m['mean_pred']:.1%} vs actual {m['mean_actual']:.1%}

{md_table(res['thr_table'])}

Lower cutoffs catch more churners but flag more customers who would have stayed. The right cutoff depends on what a retention offer costs compared with a lost customer.
{rev}
## Top churn drivers ({res['drivers_method']})
{md_table(res['drivers'].head(10).round(4))}
{img}
## Limitations
- Drivers show what the model associates with leaving, not what causes it. Test any intervention with a controlled experiment.
- The split is random. If the data spans a long period, also check performance on the most recent months.
- Scores for customers the model trained on look more confident than scores for new customers.
- Results reflect this one business's data and may not hold if its customers or pricing change. Retrain regularly.
{extra_files}"""


# ---------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description="Train a churn model on any customer CSV.")
    ap.add_argument("csv", nargs="?", help="history file with a churn column")
    ap.add_argument("--target", help="name of the churn column")
    ap.add_argument("--id", dest="id_col", help="customer ID column (optional)")
    ap.add_argument("--revenue", help="revenue per period column (optional, for revenue at risk)")
    ap.add_argument("--positive", help="value in the target column that means churned")
    ap.add_argument("--exclude", nargs="*", default=[], help="columns to ignore")
    ap.add_argument("--score", help="CSV of current customers to score")
    ap.add_argument("--load", help="use a saved model_bundle.joblib instead of training")
    ap.add_argument("--out", default="churn_output")
    ap.add_argument("--search-iter", type=int, default=15, help="tuning trials (lower is faster)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    if a.load:
        bundle = joblib.load(a.load)
        if not a.score:
            sys.exit("Use --score FILE together with --load.")
        m = bundle["meta"]
        res, _, _ = score_frame(bundle, pd.read_csv(a.score), a.id_col or m.get("id_col"), a.revenue or m.get("revenue_col"))
        res.to_csv(out / "scored_new_customers.csv", index=False)
        print(f"Scored {len(res)} customers -> {out / 'scored_new_customers.csv'}")
        return

    if not a.csv or not a.target:
        sys.exit("Usage: python train_any.py customers.csv --target Churn [--id ID] [--revenue COL]")
    df = pd.read_csv(a.csv)
    try:
        res = fit_churn_model(df, a.target, a.id_col, a.revenue, a.positive, a.exclude, a.search_iter)
    except ValueError as e:
        sys.exit(str(e))
    bundle = res["bundle"]
    i = res["info"]
    print(f"{i['n']} customers, {i['churn_rate']:.1%} churned, {i['n_num'] + i['n_cat']} usable columns.")
    joblib.dump(bundle, out / "model_bundle.joblib")
    (out / "meta.json").write_text(json.dumps(bundle["meta"], indent=2, default=str))
    save_drivers_chart(res["drivers"], out / "drivers.png")
    res["scored"].to_csv(out / "scored_customers.csv", index=False)
    files = "\n## Files\n`scored_customers.csv` (marks customers used in training), `drivers.png`, `model_bundle.joblib` (the trained model), `meta.json`"
    if a.score:
        new_scored, _, _ = score_frame(bundle, pd.read_csv(a.score), a.id_col, a.revenue)
        new_scored.to_csv(out / "scored_new_customers.csv", index=False)
        files += ", `scored_new_customers.csv`"
    (out / "report.md").write_text(build_report(res, True, files + "\n"))
    m = res["metrics"]
    print(f"\nTest ROC-AUC {m['auc']:.3f} (logistic baseline {m['base_auc']:.3f}). Chosen cutoff {m['thr']:.2f}.")
    for w in res["warnings"]:
        print("WARNING:", w)
    print(f"All files are in the folder '{out}'. Start with report.md.")


if __name__ == "__main__":
    # run through the imported module so saved models can be loaded later
    importlib.import_module(os.path.splitext(os.path.basename(__file__))[0]).main()
