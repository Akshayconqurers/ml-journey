import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import RAW_CATEGORICAL, RAW_COLUMNS, RAW_NUMERIC, add_features

SEED = 42
Path("artifacts").mkdir(exist_ok=True)

df = pd.read_csv("data/titanic.csv")
X, y = df[RAW_COLUMNS], df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)


def build(numeric, categorical, engineer=True, **rf_params):
    """Full pipeline: (optional) feature engineering -> preprocessing -> model."""
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    steps = []
    if engineer:
        steps.append(("features", FunctionTransformer(add_features)))
    steps += [("prep", prep),
              ("clf", RandomForestClassifier(random_state=SEED, n_estimators=300,
                                             max_depth=5, **rf_params))]
    return Pipeline(steps)


NEW_NUMERIC = RAW_NUMERIC + ["family_size", "fare_per_person"]
NEW_CATEGORICAL = RAW_CATEGORICAL + ["is_alone", "age_missing"]

setups = {
    "A: Day 3 features": build(RAW_NUMERIC, RAW_CATEGORICAL, engineer=False),
    "B: + engineered features": build(NEW_NUMERIC, NEW_CATEGORICAL),
    "C: B + class_weight balanced": build(NEW_NUMERIC, NEW_CATEGORICAL, class_weight="balanced"),
}

# Compare on several metrics. 'recall' = how many real survivors we catch.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = {}
for name, model in setups.items():
    res = cross_validate(model, X_train, y_train, cv=cv,
                         scoring=["accuracy", "recall", "f1"])
    rows[name] = {m: res[f"test_{m}"].mean() for m in ["accuracy", "recall", "f1"]}
table = pd.DataFrame(rows).T.round(3)
print(table, "\n")

best_name = table["f1"].idxmax()
best = setups[best_name].fit(X_train, y_train)
print(f"Chosen setup: {best_name}\n")
print(classification_report(y_test, best.predict(X_test), target_names=["died", "survived"]))

# Save the model together with notes about it (a tiny "model card").
joblib.dump(best, "artifacts/titanic_v2.joblib")
card = {"setup": best_name, "expects_columns": RAW_COLUMNS,
        "cv_scores": table.loc[best_name].to_dict()}
Path("artifacts/titanic_v2_card.json").write_text(json.dumps(card, indent=2))
print("Saved artifacts/titanic_v2.joblib and titanic_v2_card.json")
