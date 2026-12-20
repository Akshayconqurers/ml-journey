import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42  # reproducibility: same seed -> same results
OUT_DIR = Path("artifacts")
OUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load a built-in dataset as a DataFrame (swap this for your own CSV later)."""
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target


def build_models():
    """Candidate models. Each is wrapped in a Pipeline so scaling is learned
    only from training folds (prevents data leakage)."""
    return {
        # Baseline: always predicts the most common class. Any real model must beat this.
        "baseline": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "random_forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=SEED))]
        ),
    }


def main():
    X, y = load_data()
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Class balance:\n{y.value_counts(normalize=True).round(3)}\n")

    # Hold out a test set that is touched ONLY once, at the very end.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # Compare models with 5-fold cross-validation on the training data.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in build_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        results[name] = {"cv_f1_mean": scores.mean(), "cv_f1_std": scores.std()}
        print(f"{name:22s} F1 = {scores.mean():.3f} (+/- {scores.std():.3f})")

    # Pick the best model by CV score, then evaluate once on the test set.
    best_name = max(results, key=lambda k: results[k]["cv_f1_mean"])
    best_model = build_models()[best_name].fit(X_train, y_train)
    preds = best_model.predict(X_test)
    test_f1 = f1_score(y_test, preds)

    print(f"\nBest model: {best_name}  |  Test F1: {test_f1:.3f}\n")
    print(classification_report(y_test, preds, target_names=["malignant", "benign"]))

    # Save the model and a metrics file (what real projects do for deployment/tracking).
    joblib.dump(best_model, OUT_DIR / "best_model.joblib")
    report = {"best_model": best_name, "test_f1": test_f1, "cv_results": results}
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))

    # Feature importance / coefficients: a first taste of model interpretability.
    clf = best_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importance = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importance = abs(clf.coef_[0])
    else:
        importance = None
    if importance is not None:
        top = pd.Series(importance, index=X.columns).nlargest(5)
        print("Top 5 features:\n", top.round(3))

    # Prove the saved model works: reload and predict.
    loaded = joblib.load(OUT_DIR / "best_model.joblib")
    assert (loaded.predict(X_test) == preds).all()
    print("\nSaved model reloaded and verified in artifacts/")


if __name__ == "__main__":
    main()
