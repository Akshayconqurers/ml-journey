import pandas as pd

ADDON_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "n_addons", "avg_charge"]
CATEGORICAL = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
               "MultipleLines", "InternetService", "Contract", "PaperlessBilling",
               "PaymentMethod", "is_new_customer"] + ADDON_SERVICES
RAW_COLUMNS = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
               "MultipleLines", "InternetService"] + ADDON_SERVICES + [
               "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges arrives as text with blank strings -> numbers (blank becomes NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["n_addons"] = sum((df[c] == "Yes").astype(int) for c in ADDON_SERVICES)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["avg_charge"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    return df
