<div align="center">

# 🧠 ml-journey

**Learning machine learning in public, one commit a day.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-plots-11557C)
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

## ⚡ Quick start

```bash
git clone https://github.com/Akshayconqurers/ml-journey.git
cd ml-journey
pip install -r requirements.txt

python day01_ml_pipeline.py
python day02_explore_and_experiment.py
```

Day 1 writes to `artifacts/`; Day 2 writes charts to `images/`.

## 🗂️ Structure

```
ml-journey/
├── day01_ml_pipeline.py                 # reproducible pipeline + model comparison
├── day02_first_model_step_by_step.py    # beginner walkthrough (iris)
├── day02_explore_and_experiment.py      # EDA, tuning k, confusion matrix
├── notes/                               # study notes and revision material
├── images/                              # charts used in this README
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [x] Day 1: Reproducible scikit-learn pipeline
- [x] Day 2: Explore data, run experiments, confusion matrix
- [ ] Use my own dataset (CSV)
- [ ] Hyperparameter tuning with `GridSearchCV`
- [ ] Neural network with PyTorch
- [ ] GenAI / LLM mini-projects

---

<div align="center">

Built by [@Akshayconqurers](https://github.com/Akshayconqurers) · ⭐ Star the repo to follow the journey

</div>
