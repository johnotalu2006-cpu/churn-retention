"""Tests the live API from outside. Usage:
    pip install requests
    set RETENTION_API_KEY=your_key        (Windows)
    export RETENTION_API_KEY=your_key     (Mac/Linux)
    python test_api.py
"""
import os
import sys

import requests

BASE = os.environ.get("RETENTION_API_URL", "https://customer-retention-api-3iun.onrender.com")
KEY = os.environ.get("RETENTION_API_KEY")
if not KEY:
    sys.exit("Set RETENTION_API_KEY first.")

H = {"X-API-Key": KEY}
CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 171.0,
}
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail and not ok else ""))


def post(path, body, headers=H):
    return requests.post(BASE + path, json=body, headers=headers, timeout=90)


print("Waking the service (the first call can take up to a minute)...")
r = requests.get(BASE + "/health", timeout=90)
check("GET /health returns 200", r.status_code == 200, r.status_code)

r = post("/predict", CUSTOMER, headers={})
check("POST /predict without key returns 401", r.status_code == 401, r.status_code)

r = post("/predict", CUSTOMER, headers={"X-API-Key": "wrong-key"})
check("POST /predict with wrong key returns 401", r.status_code == 401, r.status_code)

r = post("/predict", CUSTOMER)
j = r.json() if r.status_code == 200 else {}
check("POST /predict returns probability and risk level",
      r.status_code == 200 and 0 <= j.get("churn_probability", -1) <= 1 and j.get("risk_level") in ("Low", "Medium", "High"),
      r.text[:150])

r = post("/predict", {**CUSTOMER, "Contract": "Weekly"})
check("POST /predict rejects invalid Contract (422)", r.status_code == 422, r.status_code)

r = post("/predict", {**CUSTOMER, "MonthlyCharges": -5})
check("POST /predict rejects negative charges (422)", r.status_code == 422, r.status_code)

r = post("/recommend", CUSTOMER)
check("POST /recommend returns actions", r.status_code == 200 and "recommended_actions" in r.json(), r.text[:150])

r = post("/simulate", {"customer": CUSTOMER, "changes": {"Contract": "One year"}})
j = r.json() if r.status_code == 200 else {}
check("POST /simulate lowers risk for a one-year contract",
      r.status_code == 200 and j.get("after", 1) < j.get("before", 0), r.text[:150])

r = post("/simulate", {"customer": CUSTOMER, "changes": {"Contract": "Weekly"}})
check("POST /simulate rejects invalid change (422)", r.status_code == 422, r.status_code)

r = post("/revenue-at-risk", [CUSTOMER, {**CUSTOMER, "Contract": "Two year", "MonthlyCharges": 40}])
j = r.json() if r.status_code == 200 else {}
check("POST /revenue-at-risk returns totals",
      r.status_code == 200 and j.get("customers") == 2 and j.get("monthly_revenue_at_risk", 0) > 0, r.text[:150])

r = post("/revenue-at-risk", [])
check("POST /revenue-at-risk rejects empty list (422)", r.status_code == 422, r.status_code)

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
