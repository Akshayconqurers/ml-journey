from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # lets the script save charts without opening a window
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
IMG = Path("images")
IMG.mkdir(exist_ok=True)

# ---------- PART 1: Look at the data ----------
iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
names = iris.target_names

print("Rows, columns:", X.shape)
print("Missing values:", int(X.isna().sum().sum()))
print("Flowers per species:\n", y.map(dict(enumerate(names))).value_counts(), "\n")

# Chart 1: can petal size separate the species?
fig, ax = plt.subplots(figsize=(6, 4.5))
for i, name in enumerate(names):
    part = X[y == i]
    ax.scatter(part["petal length (cm)"], part["petal width (cm)"], label=name, alpha=0.8)
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Petal width (cm)")
ax.set_title("Iris species by petal size")
ax.legend()
fig.tight_layout()
fig.savefig(IMG / "day02_petal_scatter.png", dpi=150)
plt.close(fig)

# ---------- PART 2: Experiment, which k works best? ----------
# Keep a test set locked away (same habit as Day 1).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

ks = list(range(1, 26))
scores = []
for k in ks:
    model = KNeighborsClassifier(n_neighbors=k)
    scores.append(cross_val_score(model, X_train, y_train, cv=5).mean())

best_k = ks[scores.index(max(scores))]
print(f"Best k from cross-validation: {best_k} (accuracy {max(scores):.3f})")

# Chart 2: accuracy for each k
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(ks, scores, marker="o")
ax.axvline(best_k, color="green", linestyle="--", label=f"best k = {best_k}")
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("Cross-validated accuracy")
ax.set_title("Experiment: choosing k")
ax.legend()
fig.tight_layout()
fig.savefig(IMG / "day02_k_experiment.png", dpi=150)
plt.close(fig)

# ---------- PART 3: Final exam + confusion matrix ----------
final = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
print(f"Test accuracy: {final.score(X_test, y_test):.3f}")

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_estimator(final, X_test, y_test, display_labels=names, ax=ax)
ax.set_title("Where does the model make mistakes?")
fig.tight_layout()
fig.savefig(IMG / "day02_confusion_matrix.png", dpi=150)
plt.close(fig)

print("Charts saved in images/")
