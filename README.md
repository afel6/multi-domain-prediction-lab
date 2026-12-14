# Multi-Domain Prediction Lab

[![CI](https://github.com/afel6/multi-domain-prediction-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/afel6/multi-domain-prediction-lab/actions/workflows/ci.yml)

**Author:** Abdalraouf Alkabir

---

## Overview

**Multi-Domain Prediction Lab** is a reproducible, leakage-free supervised learning benchmark evaluating Artificial Neural Networks (ANN/MLP), Support Vector Machines (SVM) with feature selection and PCA, and Convolutional Neural Networks (CNN) with frozen-feature transfer across four distinct real-world problem domains. Every experiment follows a strict **60 / 20 / 20** train/validation/test protocol (`seed = 42`) with **zero cross-validation**, **train-only preprocessing**, **validation-only model selection**, and **single-touch test evaluation**.

---

## Problem Domains

| Domain | Dataset & Source | Task | Samples | Features | Split (60 / 20 / 20) | Stratification |
|---|---|---|---:|---:|---|---|
| **Agricultural Morphology Classification** | Dry Bean — UCI 602 (`10.24432/C50S4B`) | 7-class tabular classification | 13,611 | 16 geometric descriptors | 8,166 / 2,722 / 2,723 | Class label |
| **Civil-Engineering Materials Regression** | Concrete Compressive Strength — UCI 165 (`10.24432/C5PK67`) | Continuous regression (MPa) | 1,030 | 8 mix & curing-age features | 618 / 206 / 206 | Target quintile bins (split only) |
| **Radar & Ionosphere Signal Classification** | Ionosphere — UCI 52 (`10.24432/C5W01B`) | Binary classification (`g`/`b`) | 351 | 34 radar pulse attributes | 210 / 70 / 71 | Class label |
| **Handwritten Digit Recognition** | MNIST (stratified 10k subset, `seed = 42`) | 10-class image classification | 10,000 | 28×28×1 grayscale pixels | 6,000 / 2,000 / 2,000 | Digit class (official test unused) |

---

## Methods & No-Leakage Protocol

1. **Artificial Neural Networks (Dry Bean & Concrete):** Controlled 6-configuration factorial study (`ANN 1`–`ANN 6`) isolating depth (`64,64` vs `64,64,64,64`), width (`64,64` vs `128,128`), activation (`ReLU` vs `Sigmoid` vs `Tanh`), and regularisation (`Dropout 0.3` vs none) using `Adam`, `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)`, and `EarlyStopping(restore_best_weights=True)`. Concrete targets are standardised on `train` only and inverted back to MPa before metric computation.
2. **Support Vector Machines, Feature Selection & PCA (Ionosphere):** Train-only `Pipeline([VarianceThreshold(0.0), StandardScaler(), SVC(...)])` comparing 5 kernels (`linear`, `rbf`, `poly` deg 2, `poly` deg 3, `sigmoid`) strictly at `C = 1.0`, followed by controlled RBF `(C, gamma)` margin/boundary analysis (`(1, scale)` baseline + `(0.1, scale)`, `(10, scale)`, `(1, 0.01)`, `(1, 1)`), univariate feature selection (`SelectKBest` ANOVA F and Mutual Information), and `PCA` (`5, 10, 15, 20` + scree/cumulative variance). ROC-AUC uses `decision_function` (avoiding `probability=True` internal CV), and test accuracy includes 95% Wilson binomial proportion confidence intervals.
3. **Convolutional Neural Networks & Frozen-Feature Transfer (MNIST 10k):** Controlled 3-architecture comparison (`CNN 1`: 2 blocks `16, 32`; `CNN 2`: 3 blocks `16, 32, 64`; `CNN 3`: 2 blocks `32, 64`) using `3×3` same-padded convolutions + `ReLU` + `2×2` max pooling + `GlobalAveragePooling2D` + `Dense(64, ReLU)` + `Dense(10, Softmax)`. The validation-selected CNN backbone is then frozen to extract 64-d penultimate features (scaled on `train` only) for downstream ANN (MLP), RBF-SVM, and Random Forest heads.
4. **Protocol Guarantees:** No cross-validation APIs anywhere; all scalers, selectors, PCA transforms, and CNN backbones fit strictly on `train`; all hyperparameter/model choices made on `validation`; `test` evaluated once per task.

---

## Results

Headline validation and single-touch test metrics from the executed Google Colab run (`1,428.0 s` / `23.80 min`, `seed = 42`):

| Domain | Validation-Selected Model | Validation Score | Final Single-Touch Test Score |
|---|---|---|---|
| **Dry Bean** (7-class) | `ANN 5` (`64, 64 Tanh`, 5,703 params) | Acc `0.9394` · Macro-F1 **`0.9483`** | Acc **`0.9280`** · Bal Acc **`0.9381`** · Macro-P `0.9395` · Macro-R `0.9381` · Macro-F1 **`0.9388`** |
| **Concrete** (MPa regression) | `ANN 2` (`64, 64, 64, 64 ReLU`, 13,121 params) | MAE `3.949 MPa` · RMSE **`5.442 MPa`** · $R^2$ `0.8890` | MAE **`3.455 MPa`** · RMSE **`4.717 MPa`** · $R^2$ **`0.9183`** |
| **Ionosphere** (binary radar) | `SelectKBest_MI_k10` + RBF SVM (`C=1.0, gamma=scale`, 73 SVs) | Acc `0.9714` · Macro-F1 **`0.9683`** | **`68/71`** · Acc **`0.9577`** (95% Wilson CI **`[0.883, 0.986]`**) · Macro-P `0.9504` · Macro-R `0.9583` · Macro-F1 **`0.9541`** · AUC **`0.9670`** |
| **MNIST 10k** (end-to-end CNN) | `CNN 2` (3 blocks `16, 32, 64` + GAP + `Dense(64)`, 28,106 params) | Acc **`0.9760`** · Macro-F1 **`0.9756`** | Acc **`0.9760`** (`1,952/2,000`) · Macro-P `0.9761` · Macro-R `0.9755` · Macro-F1 **`0.9757`** |
| **MNIST 10k** (frozen 64-d heads) | Frozen `CNN 2` + SVM (RBF `C=1.0, gamma=0.1`) / ANN / RF | Val Macro-F1: SVM `0.9757` · ANN `0.9675` · RF `0.9660` | Test Macro-F1: **SVM `0.9747`** (`0.631 s`) · **ANN `0.9722`** (`6.13 s`) · **RF `0.9707`** (`8.92 s`) |

---

## Repository Structure

```text
multi-domain-prediction-lab/
├── COE305_Abdalraouf_Standard_ML.ipynb   # Executed end-to-end notebook (18 code cells, outputs embedded)
├── REPORT.md                             # Full technical report (all tables, interpretations, audit, citations)
├── REPORT.pdf                            # Standalone publication-styled PDF report (26 pages, 22 figures)
├── README.md                             # Project overview and usage guide
├── requirements.txt                      # Python package requirements
├── figures/                              # 22 high-DPI figures (EDA, learning/LR curves, heatmaps, arch diagram, feature maps)
├── results/                              # 22 CSV/JSON result tables and environment/runtime manifests
├── tests/
│   └── test_standard_ml.py               # Automated protocol, anti-leakage, split, SPEC_LOCK, and deliverable tests
└── .github/workflows/ci.yml              # GitHub Actions validation CI (ruff + pytest)
```

---

## How to Run (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) and upload `COE305_Abdalraouf_Standard_ML.ipynb` (or open directly from GitHub: `https://github.com/afel6/multi-domain-prediction-lab`).
2. Select a runtime (**Runtime → Change runtime type → T4 GPU** recommended for ~5–8 min execution; CPU runtime completes in ~24 min).
3. Run all cells sequentially (**Runtime → Run all**):
   - Cell 1 installs `ucimlrepo` automatically if missing.
   - All four datasets download automatically with zero local file dependencies.
   - All 22 figures are saved to `figures/`, all 22 tables/manifests to `results/`, and bundled into `standard_ml_outputs.zip`.

To run the local validation & anti-leakage test suite:

```bash
pip install -r requirements.txt
ruff check tests/
pytest -v tests/
```

---

## Reproducibility

- **Global Seed:** `42` (`PYTHONHASHSEED`, Python `random`, NumPy, scikit-learn `random_state`, and `tf.keras.utils.set_random_seed(42)` reset before every neural network run).
- **Logged Environment (`results/environment_info.json`):** Google Colab Linux `6.6.159+`, Python `3.13.18`, TensorFlow `2.21.0`, Keras `3.15.1`, scikit-learn `1.6.1`, NumPy `2.4.6`, Pandas `2.2.3`, SciPy `1.16.3`.
- **Automated Verification:** Continuous Integration (`Multi-Domain Prediction Lab CI`) enforces `ruff` linting, notebook AST & sequential execution checks, zero cross-validation APIs, train-only preprocessing isolation, and SPEC_LOCK result verification on every push.

---

## Author

**Abdalraouf Alkabir**  
Repository: [https://github.com/afel6/multi-domain-prediction-lab](https://github.com/afel6/multi-domain-prediction-lab)
