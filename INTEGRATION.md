# Integration Guide: Customer Retention Intelligence API

Use this API to score customers for churn risk, get the reasons, receive recommended retention actions, simulate changes, and estimate revenue at risk. Connect it to a CRM, billing system or internal tool.

**Base URL:** `https://customer-retention-api-3iun.onrender.com`
**Interactive docs:** `https://customer-retention-api-3iun.onrender.com/docs`

## Authentication

Every endpoint except `/health` needs your API key in a request header:

```
X-API-Key: YOUR_API_KEY
```

Requests with a missing or wrong key return `401`. Each client can have its own key, so access can be revoked per client without affecting others. Keep the key on your server (environment variable or secrets manager). Never put it in website JavaScript, mobile app code or a public repository. If it leaks, generate a new key and update the `API_KEY` environment variable on the host.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check (no key needed) |
| POST | `/predict` | Churn probability, risk level, top reasons |
| POST | `/recommend` | Top two retention actions with estimated impact |
| POST | `/simulate` | Before and after risk for changed fields |
| POST | `/revenue-at-risk` | Revenue at risk for a list of customers |

## Customer object

`/predict`, `/recommend` and `/revenue-at-risk` expect these fields (all required):

| Field | Type | Example |
|---|---|---|
| gender | string | "Female" |
| SeniorCitizen | integer (0 or 1) | 0 |
| Partner | string | "No" |
| Dependents | string | "No" |
| tenure | integer (months) | 2 |
| PhoneService | string | "Yes" |
| MultipleLines | string | "No" |
| InternetService | string | "Fiber optic" |
| OnlineSecurity | string | "No" |
| OnlineBackup | string | "No" |
| DeviceProtection | string | "No" |
| TechSupport | string | "No" |
| StreamingTV | string | "No" |
| StreamingMovies | string | "No" |
| Contract | string | "Month-to-month" |
| PaperlessBilling | string | "Yes" |
| PaymentMethod | string | "Electronic check" |
| MonthlyCharges | number | 85.5 |
| TotalCharges | number | 171.0 |

Allowed values are enforced. Anything else returns `422` with the field name.

| Field | Allowed values |
|---|---|
| gender | Male, Female |
| SeniorCitizen | 0, 1 |
| Partner, Dependents, PhoneService, PaperlessBilling | Yes, No |
| MultipleLines | Yes, No, No phone service |
| InternetService | DSL, Fiber optic, No |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Yes, No, No internet service |
| Contract | Month-to-month, One year, Two year |
| PaymentMethod | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| tenure | integer, 0 to 120 |
| MonthlyCharges | number, 0 to 1000 |
| TotalCharges | number, 0 or more |

Map your own system's values to these before calling.

## Example: curl

```bash
curl -X POST "https://customer-retention-api-3iun.onrender.com/predict" \
  -H "X-API-Key: YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":85.5,"TotalCharges":171.0}'
```

Example response:

```json
{
  "churn_probability": 0.7078,
  "risk_level": "High",
  "monthly_revenue_at_risk": 60.52,
  "top_reasons": ["tenure", "Contract_Month-to-month", "InternetService_Fiber optic"]
}
```

## Example: Python

```python
import os
import requests

BASE = "https://customer-retention-api-3iun.onrender.com"
HEADERS = {"X-API-Key": os.environ["RETENTION_API_KEY"]}

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 171.0,
}

# Risk score and reasons
print(requests.post(f"{BASE}/predict", json=customer, headers=HEADERS, timeout=60).json())

# Recommended actions
print(requests.post(f"{BASE}/recommend", json=customer, headers=HEADERS, timeout=60).json())

# What if this customer moved to a one-year contract?
body = {"customer": customer, "changes": {"Contract": "One year"}}
print(requests.post(f"{BASE}/simulate", json=body, headers=HEADERS, timeout=60).json())

# Revenue at risk for a list of customers
print(requests.post(f"{BASE}/revenue-at-risk", json=[customer], headers=HEADERS, timeout=60).json())
```

## Example: JavaScript (server side, such as Node.js)

```javascript
const BASE = "https://customer-retention-api-3iun.onrender.com";

async function predict(customer) {
  const res = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: {
      "X-API-Key": process.env.RETENTION_API_KEY,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(customer),
  });
  if (!res.ok) throw new Error(`API error ${res.status}`);
  return res.json();
}
```

Call the API from your backend, not from browser code. A key in browser JavaScript is visible to every visitor.

## Responses

- `/predict`: `churn_probability`, `risk_level` (Low, Medium or High), `monthly_revenue_at_risk`, `top_reasons`.
- `/recommend`: `churn_probability`, `risk_level`, `recommended_actions` (each with `action` and `estimated_risk_reduction_pts`, or "Monitor only" for low risk), and a note.
- `/simulate`: `before`, `after`, `change_pts`, and a note.
- `/revenue-at-risk`: `customers`, `monthly_revenue_at_risk`, `annual_revenue_at_risk`, `by_contract`, `top_10`.

Risk levels: Low is up to 25%, Medium is 25% to 50%, High is above 50%.

## Errors

| Code | Meaning |
|---|---|
| 401 | Missing or invalid API key |
| 413 | `/revenue-at-risk` batch is larger than 5,000 customers |
| 422 | A field is missing, has the wrong type, or is not an allowed value. The response lists each problem as `{"field": ..., "message": ...}` |
| 429 | Rate limit exceeded. Wait for the number of seconds in the `Retry-After` header |
| 500 | Unexpected server error (`{"detail": "Internal server error"}`) |

## Operational notes

- **Cold starts.** On a free hosting plan the service sleeps after inactivity, and the first request can take up to about 50 seconds. Use a generous timeout and retry once.
- **Batching.** Use `/revenue-at-risk` with a list for portfolio-level numbers rather than looping over single customers.
- **Rate limits.** 60 requests per minute per client by default. Larger volumes should use `/revenue-at-risk` batches.
- **Logging.** Each request is logged with method, path, status, client name and duration. Customer data and API keys are never logged.

## Important limitations

- The model was trained on the public IBM Telco Customer Churn dataset. Validate it on your own historical data before using scores for business decisions.
- Recommended actions and simulation results are model estimates based on correlations, not proven causal effects. Test interventions with a controlled experiment.
- Scores describe a customer's current profile, not a prediction over a specific time window.
- 
