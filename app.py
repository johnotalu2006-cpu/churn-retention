"""Customer Retention Intelligence API.

Run locally:  uvicorn app:app --reload
Docs page:    http://127.0.0.1:8000/docs

Environment variables:
  API_KEY             single shared key (client name: "default")
  API_KEYS            optional per-client keys, e.g. "acme:key1,globex:key2"
  RATE_LIMIT_PER_MIN  requests per minute per client (default 60)
"""
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from typing import Dict, List, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, ValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("retention-api")

# ---------- Load models ----------
cal = joblib.load("churn_model_calibrated.joblib")  # calibrated: probabilities, revenue
best = joblib.load("churn_model.joblib")            # raw XGBoost pipeline: SHAP reasons
pre = best.named_steps["pre"]
explainer = shap.TreeExplainer(best.named_steps["clf"])
NAMES = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

app = FastAPI(title="Customer Retention Intelligence API", version="1.1")

# ---------- Authentication and rate limiting ----------


def load_keys() -> Dict[str, str]:
    keys = {}
    single = (os.environ.get("API_KEY") or "").strip()
    if single:
        keys["default"] = single
    for item in (os.environ.get("API_KEYS") or "").split(","):
        if ":" in item:
            name, key = item.split(":", 1)
            if name.strip() and key.strip():
                keys[name.strip()] = key.strip()
    return keys


KEYS = load_keys()
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
MAX_BATCH = 5000
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_hits: Dict[str, deque] = defaultdict(deque)


def check_rate(client: str):
    now = time.time()
    q = _hits[client]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        wait = int(60 - (now - q[0])) + 1
        raise HTTPException(status_code=429, detail="Rate limit exceeded",
                            headers={"Retry-After": str(wait)})
    q.append(now)


def require_key(request: Request, key: str = Depends(api_key_header)):
    client = None
    if key:
        for name, stored in KEYS.items():
            if secrets.compare_digest(key.encode(), stored.encode()):
                client = name
    if client is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    request.state.client = client
    check_rate(client)
    return client


AUTH = [Depends(require_key)]

# ---------- Logging and error handling ----------


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        response = JSONResponse({"detail": "Internal server error"}, status_code=500)
    ms = (time.time() - start) * 1000
    logger.info("%s %s -> %s client=%s %.0fms", request.method, request.url.path,
                response.status_code, getattr(request.state, "client", "-"), ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})


# ---------- Request schema (validates allowed values) ----------
YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: float = Field(ge=0)


COLUMNS = list(Customer.model_fields.keys())


class SimRequest(BaseModel):
    customer: Customer
    changes: Dict[str, object]


# ---------- Helpers ----------
def to_df(customers: List[Customer]) -> pd.DataFrame:
    return pd.DataFrame([c.model_dump() for c in customers])[COLUMNS]


def risk_level(p: float) -> str:
    if p <= 0.25:
        return "Low"
    if p <= 0.50:
        return "Medium"
    return "High"


def top_reasons(df: pd.DataFrame, n: int = 3) -> List[List[str]]:
    xt = pre.transform(df)
    xt = xt.toarray() if hasattr(xt, "toarray") else xt
    sv = explainer.shap_values(xt)
    return [[NAMES[j] for j in np.argsort(-row)[:n] if row[j] > 0] for row in sv]


def _m2m(d):
    return d.Contract == "Month-to-month"


SCENARIOS = {
    "12-month plan with 10% off": lambda d: d.assign(
        MonthlyCharges=np.where(_m2m(d), d.MonthlyCharges * 0.9, d.MonthlyCharges),
        Contract=np.where(_m2m(d), "One year", d.Contract)),
    "Cheaper bundle / loyalty credit (15% off)": lambda d: d.assign(
        MonthlyCharges=np.where(d.MonthlyCharges > 80, d.MonthlyCharges * 0.85, d.MonthlyCharges)),
    "Free tech support": lambda d: d.assign(
        TechSupport=np.where(d.InternetService == "No", d.TechSupport, "Yes")),
    "Free online security": lambda d: d.assign(
        OnlineSecurity=np.where(d.InternetService == "No", d.OnlineSecurity, "Yes")),
    "Autopay with bill credit": lambda d: d.assign(
        PaymentMethod=np.where(d.PaymentMethod == "Electronic check",
                               "Bank transfer (automatic)", d.PaymentMethod)),
}


def ranked_actions(df: pd.DataFrame, probs: np.ndarray, top: int = 2):
    gains = pd.DataFrame({k: probs - cal.predict_proba(f(df))[:, 1] for k, f in SCENARIOS.items()})
    out = []
    for i, row in gains.iterrows():
        if risk_level(probs[i]) == "Low":
            out.append([])
            continue
        picks = row.nlargest(top)
        out.append([{"action": k, "estimated_risk_reduction_pts": round(float(v) * 100, 1)}
                    for k, v in picks.items() if v > 0.01])
    return out


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"service": "Customer Retention Intelligence API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", dependencies=AUTH)
def predict(customer: Customer):
    df = to_df([customer])
    p = float(cal.predict_proba(df)[0, 1])
    return {
        "churn_probability": round(p, 4),
        "risk_level": risk_level(p),
        "monthly_revenue_at_risk": round(p * customer.MonthlyCharges, 2),
        "top_reasons": top_reasons(df)[0],
    }


@app.post("/recommend", dependencies=AUTH)
def recommend(customer: Customer):
    df = to_df([customer])
    probs = cal.predict_proba(df)[:, 1]
    actions = ranked_actions(df, probs)[0]
    return {
        "churn_probability": round(float(probs[0]), 4),
        "risk_level": risk_level(float(probs[0])),
        "recommended_actions": actions or "Monitor only",
        "note": "Impacts are model estimates, not proven causal effects.",
    }


@app.post("/simulate", dependencies=AUTH)
def simulate(req: SimRequest):
    bad = [k for k in req.changes if k not in COLUMNS]
    if bad:
        raise HTTPException(status_code=422, detail=f"Unknown fields: {bad}")
    base = req.customer.model_dump()
    new = {**base, **req.changes}
    try:
        Customer(**new)  # validates the changed values
    except ValidationError as e:
        errors = [{"field": ".".join(str(p) for p in x["loc"]), "message": x["msg"]}
                  for x in e.errors()]
        raise HTTPException(status_code=422, detail={"detail": "Invalid changes", "errors": errors})
    before = float(cal.predict_proba(pd.DataFrame([base])[COLUMNS])[0, 1])
    after = float(cal.predict_proba(pd.DataFrame([new])[COLUMNS])[0, 1])
    return {
        "before": round(before, 4),
        "after": round(after, 4),
        "change_pts": round((after - before) * 100, 1),
        "note": "Estimated impact from the model, not a guaranteed outcome.",
    }


@app.post("/revenue-at-risk", dependencies=AUTH)
def revenue_at_risk(customers: List[Customer]):
    if not customers:
        raise HTTPException(status_code=422, detail="Send at least one customer")
    if len(customers) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"Too many customers. Maximum is {MAX_BATCH}")
    df = to_df(customers)
    df["churn_prob"] = cal.predict_proba(df)[:, 1]
    df["rev_at_risk"] = df["churn_prob"] * df["MonthlyCharges"]
    top = df.sort_values("rev_at_risk", ascending=False).head(10)
    return {
        "customers": len(df),
        "monthly_revenue_at_risk": round(float(df.rev_at_risk.sum()), 2),
        "annual_revenue_at_risk": round(float(df.rev_at_risk.sum()) * 12, 2),
        "by_contract": df.groupby("Contract").rev_at_risk.sum().round(2).to_dict(),
        "top_10": top[["Contract", "MonthlyCharges", "churn_prob", "rev_at_risk"]].round(3).to_dict("records"),
    }
    
