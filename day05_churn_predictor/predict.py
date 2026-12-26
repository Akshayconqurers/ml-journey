import json
import sys
from pathlib import Path

import joblib
import pandas as pd

import churn_features  # noqa: F401  (the saved model needs this module importable)

BASE = Path(__file__).parent
MODEL = BASE / "artifacts" / "churn_model.joblib"
if not MODEL.exists():
    raise SystemExit("Model not found. Run: python train.py")

model = joblib.load(MODEL)
card = json.loads((BASE / "artifacts" / "model_card.json").read_text())

if len(sys.argv) > 1:
    customers = pd.read_csv(sys.argv[1])
else:
    loyal = {"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
             "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
             "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
             "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
             "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
             "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 70.0,
             "TotalCharges": 4200.0}
    risky = {**loyal, "tenure": 2, "Partner": "No", "Dependents": "No",
             "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
             "DeviceProtection": "No", "TechSupport": "No", "Contract": "Month-to-month",
             "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
             "MonthlyCharges": 95.0, "TotalCharges": 190.0}
    middle = {**risky, "tenure": 18, "Contract": "One year", "OnlineSecurity": "Yes",
              "TechSupport": "Yes", "MonthlyCharges": 75.0, "TotalCharges": 1350.0}
    customers = pd.DataFrame([loyal, risky, middle])

X = customers[card["expects_columns"]]
prob = model.predict_proba(X)[:, 1]
for i, p in enumerate(prob, 1):
    action = "HIGH RISK: contact with a retention offer" if p >= card["threshold"] else "low risk"
    print(f"Customer {i}: {p:.0%} chance of churn -> {action}")
