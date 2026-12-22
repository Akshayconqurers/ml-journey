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
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
Path("images").mkdir(exist_ok=True)
Path("artifacts").mkdir(exist_ok=True)

# ---------- 1. Load and inspect ----------
df = pd.read_csv("data/titanic.csv")
print(f"Rows: {len(df)}, columns: {df.shape[1]}")
print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0], "\n")

# ---------- 2. Choose features carefully ----------
# 'alive' is just the target written as text: using it would be LEAKAGE (the model cheats).
# 'class', 'who', 'adult_male', 'embark_town' repeat other columns; 'deck' is ~77% missing.
target = "survived"
numeric = ["age", "sibsp", "parch", "fare"]
categorical = ["pclass", "sex", "embarked"]
X = df[numeric + categorical]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# ---------- 3. Preprocessing: fix missing values, scale numbers, encode text ----------
# This lives inside the pipeline, so it learns only from training data (no leakage).
preprocess = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])


def make(clf):
    return Pipeline([("prep", preprocess), ("clf", clf)])


# ---------- 4. Compare models ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
candidates = {
    "baseline": make(DummyClassifier(strategy="most_frequent")),
    "logistic_regression": make(LogisticRegression(max_iter=1000)),
    "random_forest": make(RandomForestClassifier(random_state=SEED)),
}
for name, model in candidates.items():
    acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"{name:22s} accuracy = {acc.mean():.3f} (+/- {acc.std():.3f})")

# ---------- 5. Tune the Random Forest with GridSearchCV ----------
# GridSearchCV tries every combination below using cross-validation.
grid = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [3, 5, 8, None],
    "clf__min_samples_leaf": [1, 3, 5],
}
search = GridSearchCV(make(RandomForestClassifier(random_state=SEED)), grid,
                      cv=cv, scoring="accuracy", n_jobs=-1)
search.fit(X_train, y_train)
print(f"\nBest settings: {search.best_params_}")
print(f"Best CV accuracy: {search.best_score_:.3f}")

# ---------- 6. Final exam on the locked test set ----------
best = search.best_estimator_
preds = best.predict(X_test)
print("\nTest set results:")
print(classification_report(y_test, preds, target_names=["died", "survived"]))

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, preds, display_labels=["died", "survived"], ax=ax)
ax.set_title("Titanic: model mistakes")
fig.tight_layout()
fig.savefig("images/day03_confusion_matrix.png", dpi=150)
plt.close(fig)

# ---------- 7. What mattered most? ----------
names = best.named_steps["prep"].get_feature_names_out()
importance = pd.Series(best.named_steps["clf"].feature_importances_, index=names)
top = importance.nlargest(8).sort_values()
fig, ax = plt.subplots(figsize=(6, 4.5))
top.plot.barh(ax=ax, color="teal")
ax.set_title("Top features for survival")
fig.tight_layout()
fig.savefig("images/day03_feature_importance.png", dpi=150)
plt.close(fig)
print("Top 3 features:", list(top.index[::-1][:3]))

joblib.dump(best, "artifacts/titanic_model.joblib")
print("Saved model to artifacts/titanic_model.joblib")
