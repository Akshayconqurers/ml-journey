<div align="center">

# 🧠 ml-journey

**Learning machine learning in public, one commit a day.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-plots-11557C)
[![CI](https://github.com/Akshayconqurers/ml-journey/actions/workflows/ci.yml/badge.svg)](https://github.com/Akshayconqurers/ml-journey/actions)
![Status](https://img.shields.io/badge/status-learning%20in%20public-brightgreen)

</div>

---

## 🚀 About

A hands-on repo where I learn ML by building small, working projects, starting with the habits used in real production ML: **reproducibility, honest evaluation, experiments and model saving**. Every day adds one new step, with notes on what I learned.

## 📅 Progress log

| Day | Topic | Code | Notes |
|---|---|---|---|
| 1 | Reproducible ML pipeline | [`day01_ml_pipeline.py`](day01_ml_pipeline.py) | [Revision PDF](notes/Day01_Revision.pdf) |
| 2 | First model, step by step (warm-up) | [`day02_first_model_step_by_step.py`](day02_first_model_step_by_step.py) | |
| 2 | Explore data and run experiments | [`day02_explore_and_experiment.py`](day02_explore_and_experiment.py) | [Day 2 notes](notes/day02_notes.md) |
| 3 | Real messy data + GridSearchCV | [`day03_real_data_and_tuning.py`](day03_real_data_and_tuning.py) | [Day 3 notes](notes/day03_notes.md) |
| 4 | Feature engineering + predicting with a saved model | [`day04_feature_engineering.py`](day04_feature_engineering.py), [`day04_predict.py`](day04_predict.py) | [Day 4 notes](notes/day04_notes.md) |

---

## 📦 Day 1: Reproducible ML Pipeline

Trains and compares models that classify tumors as **malignant or benign**.

```mermaid
flowchart LR
    A[Load data] --> B[Train/test split]
    B --> C[5-fold cross-validation]
    C --> D[Compare models vs baseline]
    D --> E[Evaluate best on test set]
    E --> F[Save model + metrics]
```

| Concept | Why it matters |
|---|---|
| 🎯 **Fixed seeds** | Anyone can reproduce my results |
| 🔗 **Pipelines** | Scaling + model travel together, which prevents data leakage |
| 📊 **Cross-validation** | Honest performance, not a lucky split |
| 🧪 **Baseline model** | A real model must beat a "dumb" one |
| 💾 **Model persistence** | Saves `best_model.joblib` + `metrics.json` |

**Results**

| Model | CV F1 |
|---|---|
| Baseline (most frequent) | 0.770 |
| Random Forest | 0.970 |
| **Logistic Regression** | **0.983** |

Final **test F1: 0.986** on data the model never saw.

---

## 📊 Day 2: Explore & Experiment

Two habits that surround every model: **look at the data first** (EDA), then **run experiments** to choose settings. Using the iris dataset and a KNN model:

- Explored the data with charts before modelling
- Tested `k = 1` to `25` with cross-validation and picked the best (`k = 6`)
- Evaluated mistakes with a confusion matrix (**test accuracy 0.967**)

<table>
  <tr>
    <td><img src="images/day02_k_experiment.png" alt="Choosing k" width="400"></td>
    <td><img src="images/day02_confusion_matrix.png" alt="Confusion matrix" width="350"></td>
  </tr>
</table>

---

## 🚢 Day 3: Real Data + Automatic Tuning

Predicting **Titanic survival** from a messy real-world CSV ([`data/titanic.csv`](data/titanic.csv)):

- Handled **missing values** and **text columns** inside a pipeline (`ColumnTransformer`)
- Caught a **leakage column** (`alive` is just the answer in disguise) and removed it
- Tuned a Random Forest automatically with **`GridSearchCV`**

| Model | CV accuracy |
|---|---|
| Baseline | 0.617 |
| Logistic Regression | 0.802 |
| **Random Forest (tuned)** | **0.826** |

Test accuracy **0.81**, but recall for survivors is only **0.59**. Accuracy alone hides that.

<table>
  <tr>
    <td><img src="images/day03_feature_importance.png" alt="Feature importance" width="400"></td>
    <td><img src="images/day03_confusion_matrix.png" alt="Confusion matrix" width="350"></td>
  </tr>
</table>

---

## 🔮 Day 4: Feature Engineering + Using the Model

Built better inputs and turned the model into something **usable**:

- Created new features (`family_size`, `is_alone`, `fare_per_person`, `age_missing`) **inside the pipeline**, so the saved model accepts raw data
- Compared setups on accuracy, **recall** and F1, not accuracy alone
- Loaded the saved model in a separate script to predict for new passengers (`day04_predict.py`)

| Setup | Accuracy | Survivor recall | F1 |
|---|---|---|---|
| Day 3 features | 0.826 | 0.681 | 0.749 |
| + engineered features | 0.812 | 0.674 | 0.732 |
| **+ `class_weight="balanced"`** | 0.823 | **0.795** | **0.776** |

💡 The new features alone did not help. Balancing the classes did, raising survivor recall from 0.68 to 0.80.

```text
Class 1, female, age 28.0: 98% chance -> SURVIVES
Class 3, male  , age 35.0: 15% chance -> does not survive
```

---

## ⚡ Quick start

```bash
git clone https://github.com/Akshayconqurers/ml-journey.git
cd ml-journey
pip install -r requirements.txt

python day01_ml_pipeline.py
python day02_explore_and_experiment.py
python day03_real_data_and_tuning.py
python day04_feature_engineering.py   # trains and saves the model
python day04_predict.py               # loads it and predicts
```

Models are saved to `artifacts/`; charts are saved to `images/`.

## 🗂️ Structure

```
ml-journey/
├── day01_ml_pipeline.py                 # reproducible pipeline + model comparison
├── day02_first_model_step_by_step.py    # beginner walkthrough (iris)
├── day02_explore_and_experiment.py      # EDA, tuning k, confusion matrix
├── day03_real_data_and_tuning.py        # messy CSV, preprocessing, GridSearchCV
├── day04_feature_engineering.py         # new features, metric comparison, save model
├── day04_predict.py                     # load saved model, predict new passengers
├── features.py                          # shared feature code (importable by any script)
├── data/                                # datasets (titanic.csv)
├── notes/                               # study notes and revision material
├── images/                              # charts used in this README
├── .github/workflows/ci.yml             # runs every script on each push
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [x] Day 1: Reproducible scikit-learn pipeline
- [x] Day 2: Explore data, run experiments, confusion matrix
- [x] Day 3: Real CSV data, preprocessing and `GridSearchCV`
- [x] Day 4: Feature engineering, saving and loading a model for predictions
- [ ] Serve the model as an API (FastAPI) + Docker
- [ ] Neural network with PyTorch
- [ ] GenAI / LLM mini-projects

---

<div align="center">

Built by [@Akshayconqurers](https://github.com/Akshayconqurers) · ⭐ Star the repo to follow the journey

</div>
