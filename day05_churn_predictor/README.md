# 📉 Customer Churn Predictor

**Which telecom customers are about to leave?** A mini project that ties together everything from Days 1 to 4 of [ml-journey](../README.md).

> Winning a new customer costs far more than keeping an existing one. If we can flag at-risk customers early, the company can contact them with a retention offer before they go.

## 🎯 Results (on 1,409 customers the model never saw)

| Metric | Score | What it means |
|---|---|---|
| **Recall (churners)** | **0.74** | Catches 3 out of 4 customers who will leave |
| Precision (churners) | 0.55 | About half of the flagged customers really would leave |
| F1 | 0.63 | Balance of the two |
| ROC-AUC | 0.844 | Ranks risky customers above safe ones about 84% of the time |

Baseline (always predict "stays") catches **0%** of churners, so the model adds real value.

**The trade-off, honestly:** to catch more churners we accept some false alarms. That is a sensible choice here, because a wasted retention offer costs little compared with a lost customer. If offers were expensive, we would raise the threshold for higher precision.

## 🔍 What the data says

![EDA](images/eda.png)

- **Contract type is the strongest signal:** month-to-month customers churn at roughly 43%, versus about 11% (one year) and 3% (two year).
- **New customers leave most:** churn is highest in the first few months.
- Customers **without online security or tech support** and those on **fiber optic** plans churn more.

![Drivers](images/drivers.png)

## 🧰 How Days 1 to 4 are used

| Skill | Where it appears |
|---|---|
| **Day 1:** seed, pipeline, cross-validation, baseline, save model | `SEED`, `Pipeline`, `StratifiedKFold`, `DummyClassifier`, `joblib.dump` |
| **Day 2:** EDA charts, tuning, confusion matrix | `images/eda.png`, `images/confusion_matrix.png` |
| **Day 3:** messy CSV, missing values, one-hot encoding, `GridSearchCV` | `TotalCharges` text-to-number fix, `ColumnTransformer`, grid search |
| **Day 4:** feature engineering in the pipeline, recall/F1, model card, load and predict | `churn_features.py`, `model_card.json`, `predict.py` |
| **New today:** choosing a decision threshold with cross-validation | `cross_val_predict` + best-F1 threshold (0.55) |

### Engineered features
- `n_addons`: number of add-on services the customer has
- `is_new_customer`: tenure of 6 months or less
- `avg_charge`: total charges divided by months with the company

### Data decisions
- `customerID` is an identifier, not a predictor, so it is **excluded**.
- `TotalCharges` is stored as text with 11 blanks, so it is converted to numbers and the blanks are imputed.

## ▶️ Run it

```bash
cd day05_churn_predictor
pip install -r requirements.txt
python train.py      # trains, evaluates, saves model + charts
python predict.py    # scores 3 example customers
```

Example output:

```text
Customer 1: 4% chance of churn -> low risk
Customer 2: 92% chance of churn -> HIGH RISK: contact with a retention offer
Customer 3: 32% chance of churn -> low risk
```

To score your own customers: `python predict.py customers.csv` (same columns as `data/telco_churn.csv`).

## 🗂️ Files

```
day05_churn_predictor/
├── data/telco_churn.csv     # IBM sample Telco customer churn dataset
├── churn_features.py        # cleaning + feature engineering
├── train.py                 # EDA, compare, tune, evaluate, save
├── predict.py               # load model, score customers
├── images/                  # charts
├── requirements.txt
└── artifacts/               # saved model + model card (created by train.py)
```

## ⚠️ Limitations and next steps

- Precision of 0.55 means many false alarms; a real deployment would weigh offer cost against customer value.
- The data is a public sample and a single snapshot; a real company would validate over time.
- Logistic Regression and Random Forest tied on tuned CV F1 (about 0.636), so the simpler model is also a fair choice.
- Next: serve it as an API and package it with Docker.
