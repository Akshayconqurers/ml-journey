<div align="center">

# 🧠 ml-journey

**Learning machine learning in public, one commit a day.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/status-learning%20in%20public-brightgreen)

</div>

---

## 🚀 What is this?

A hands-on repo where I build real ML projects from the ground up, starting with the habits used in production ML: **reproducibility, pipelines, honest evaluation and model saving**. Each day adds one small, working step.

## 📦 Day 1: Reproducible ML Pipeline

[`day01_ml_pipeline.py`](day01_ml_pipeline.py) trains and compares models that classify tumors as **malignant or benign**.

```mermaid
flowchart LR
    A[Load data] --> B[Train/test split]
    B --> C[5-fold cross-validation]
    C --> D[Compare models vs baseline]
    D --> E[Evaluate best on test set]
    E --> F[Save model + metrics]
```

### ✨ What it demonstrates

| Concept | Why it matters |
|---|---|
| 🎯 **Fixed seeds** | Anyone can reproduce my results |
| 🔗 **Pipelines** | Scaling + model travel together, which prevents data leakage |
| 📊 **Cross-validation** | Honest performance, not a lucky split |
| 🧪 **Baseline model** | A real model must beat a "dumb" one |
| 💾 **Model persistence** | Saves `best_model.joblib` + `metrics.json` for deployment |
| 🔍 **Feature importance** | A first look at interpretability |

### 📈 Results

| Model | CV F1 |
|---|---|
| Baseline (most frequent) | 0.770 |
| Random Forest | 0.970 |
| **Logistic Regression** | **0.983** |

Final **test F1: 0.986** on data the model never saw during training.

## ⚡ Quick start

```bash
git clone https://github.com/Akshayconqurers/ml-journey.git
cd ml-journey
pip install -r requirements.txt
python day01_ml_pipeline.py
```

Outputs are written to `artifacts/`.

## 🗂️ Structure

```
ml-journey/
├── day01_ml_pipeline.py                 # reproducible pipeline + model comparison
├── day02_first_model_step_by_step.py    # beginner walkthrough on the iris dataset
├── requirements.txt
└── README.md
```

## 🛣️ Roadmap

- [x] Day 1: Reproducible scikit-learn pipeline
- [x] Day 2: First model, step by step
- [ ] Use my own dataset (CSV)
- [ ] Confusion matrix + plots
- [ ] Hyperparameter tuning (`GridSearchCV`)
- [ ] Neural network with PyTorch
- [ ] GenAI / LLM mini-projects

---

<div align="center">

Built by [@Akshayconqurers](https://github.com/Akshayconqurers) · ⭐ Star the repo to follow the journey

</div>
