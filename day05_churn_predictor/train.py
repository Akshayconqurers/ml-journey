import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn_features import CATEGORICAL, NUMERIC, RAW_COLUMNS, add_features

warnings.filterwarnings("ignore", message="Precision is ill-defined")  # baseline never predicts 'churn'
SEED = 42
BASE = Path(__file__).parent
(BASE / "images").mkdir(exist_ok=True)
(BASE / "artifacts").mkdir(exist_ok=True)

# ---------------- 1. Load + inspect (Day 3) ----------------
df = pd.read_csv(BASE / "data" / "telco_churn.csv")
y = (df["Churn"] == "Yes").astype(int)
X = df[RAW_COLUMNS]            # customerID is an identifier, not a predictor -> excluded
print(f"{len(df)} customers | churn rate: {y.mean():.1%}\n")

# ---------------- 2. EDA charts (Day 2) ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
(df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
   .sort_values().plot.bar(ax=axes[0], color="teal", rot=0))
axes[0].set_title("Churn rate by contract type")
axes[0].set_ylabel("% who churn")
for label, grp in df.groupby("Churn"):
    axes[1].hist(grp["tenure"], bins=24, alpha=0.6, label=f"Churn = {label}")
axes[1].set_title("Customer tenure (months)")
axes[1].set_xlabel("months with company")
axes[1].legend()
fig.tight_layout()
fig.savefig(BASE / "images" / "eda.png", dpi=150)
plt.close(fig)

# ---------------- 3. Split (Day 1: locked test set) ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)


# ---------------- 4. Pipeline: features -> preprocessing -> model (Days 3-4) ----------------
def make(clf):
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("prep", prep), ("clf", clf)])


# ---------------- 5. Compare models vs baseline (Day 1 + Day 4 metrics) ----------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
candidates = {
    "baseline": make(DummyClassifier(strategy="most_frequent")),
    "logistic_regression": make(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": make(RandomForestClassifier(random_state=SEED, class_weight="balanced")),
}
rows = {}
for name, model in candidates.items():
    res = cross_validate(model, X_train, y_train, cv=cv,
                         scoring=["recall", "precision", "f1", "roc_auc"])
    rows[name] = {m: res[f"test_{m}"].mean() for m in ["recall", "precision", "f1", "roc_auc"]}
compare = pd.DataFrame(rows).T.round(3)
print(compare, "\n")

# ---------------- 6. Tune the two real models with GridSearchCV (Day 3) ----------------
grids = {
    "logistic_regression": {"clf__C": [0.01, 0.1, 1, 10]},
    "random_forest": {"clf__n_estimators": [200, 400], "clf__max_depth": [5, 8, 12],
                      "clf__min_samples_leaf": [3, 10]},
}
tuned = {}
for name, grid in grids.items():
    gs = GridSearchCV(candidates[name], grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
    tuned[name] = gs
    print(f"{name}: best CV F1 = {gs.best_score_:.3f} with {gs.best_params_}")
best_name = max(tuned, key=lambda n: tuned[n].best_score_)
best = tuned[best_name].best_estimator_
print(f"\nWinner: {best_name}\n")

# ---------------- 7. Pick a decision threshold (Day 4 idea) ----------------
# Using training data only: which probability cut-off gives the best F1?
cv_prob = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = [t / 100 for t in range(20, 71, 5)]
threshold = max(thresholds, key=lambda t: f1_score(y_train, cv_prob >= t))
print(f"Chosen threshold: {threshold}")

# ---------------- 8. Final exam on the locked test set ----------------
test_prob = best.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)
print(classification_report(y_test, test_pred, target_names=["stays", "churns"]))
auc = roc_auc_score(y_test, test_prob)
print(f"ROC-AUC: {auc:.3f}")

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, display_labels=["stays", "churns"], ax=ax)
ax.set_title("Churn model: test-set mistakes")
fig.tight_layout()
fig.savefig(BASE / "images" / "confusion_matrix.png", dpi=150)
plt.close(fig)

# ---------------- 9. What drives churn? ----------------
names = best.named_steps["prep"].get_feature_names_out()
clf = best.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    weights = pd.Series(clf.feature_importances_, index=names)
    title = "Top churn drivers (importance)"
else:
    weights = pd.Series(clf.coef_[0], index=names)
    title = "Top churn drivers (+ raises churn risk, - lowers it)"
top = weights.reindex(weights.abs().nlargest(10).index).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
signed = not hasattr(clf, "feature_importances_")
top.plot.barh(ax=ax, color=["firebrick" if v > 0 else "teal" for v in top] if signed else "teal")
ax.set_title(title)
fig.tight_layout()
fig.savefig(BASE / "images" / "drivers.png", dpi=150)
plt.close(fig)

# ---------------- 10. Save model + model card (Days 1 & 4) ----------------
joblib.dump(best, BASE / "artifacts" / "churn_model.joblib")
card = {
    "model": best_name, "threshold": threshold, "expects_columns": RAW_COLUMNS,
    "test_metrics": {"recall": round(recall_score(y_test, test_pred), 3),
                     "precision": round(precision_score(y_test, test_pred), 3),
                     "f1": round(f1_score(y_test, test_pred), 3), "roc_auc": round(auc, 3)},
}
(BASE / "artifacts" / "model_card.json").write_text(json.dumps(card, indent=2))
print("\nSaved model + model card to artifacts/")
