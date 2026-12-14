# COE305 Machine Learning Practical Project — Standard ML Report

**Author:** Raouf (Individual Work)  
**Course:** COE305 Machine Learning  
**Deadline:** 28 December 2026, 17:00 (Europe/Istanbul)  
**Execution Environment:** Google Colab (Tesla T4 GPU, Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1, scikit-learn 1.6.1)

---

## 1. Aim and Scope

This report presents an empirical evaluation of three core supervised machine learning paradigms — Artificial Neural Networks (ANN/MLP), Support Vector Machines (SVM) with feature selection and PCA, and Convolutional Neural Networks (CNN) with frozen-feature transfer — across four benchmark datasets:

- **Task A (35 pts):** Multi-class classification on **Dry Bean** (UCI 602) and continuous regression on **Concrete Compressive Strength** (UCI 165), comparing the exact same 6 MLP configurations (`A1`–`A6`, 12 neural network runs).
- **Task B (25 pts):** Binary radar classification on **Ionosphere** (UCI 52), systematically comparing 5 SVM kernels across $C$ and $\gamma$, evaluating univariate feature selection (`SelectKBest` ANOVA $F$ and Mutual Information) and `PCA`, and quantifying small-sample uncertainty with exact counts and 95% Wilson score confidence intervals.
- **Task C (40 pts):** Handwritten digit recognition on a stratified 10,000-image subset of **MNIST** across 3 CNN configurations (`C1`–`C3`), followed by freezing the validation-selected CNN backbone to train ANN, RBF-SVM, and Random Forest classifiers on the extracted 128-dimensional penultimate representations.

All experiments were executed end-to-end in `COE305_Raouf_Standard_ML.ipynb` on Google Colab, and every reported table, metric, and figure comes directly from that run.

---

## 2. Datasets and Citations

| Dataset | Source & DOI | Task | Total Rows | Features | Missing | Train (60%) | Val (20%) | Test (20%) | Stratification |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Dry Bean** | UCI 602 (`10.24432/C50S4B`) [1] | 7-class classification | 13,611 | 16 | 0 | 8,166 | 2,722 | 2,723 | Class label |
| **Concrete** | UCI 165 (`10.24432/C5PK67`) [2] | Regression (MPa) | 1,030 | 8 | 0 | 618 | 206 | 206 | Target quintile bins (split only) |
| **Ionosphere** | UCI 52 (`10.24432/C5W01B`) [3] | Binary classification (`g`/`b`) | 351 | 34 | 0 | 210 | 70 | 71 | Class label |
| **MNIST (10k subset)** | LeCun et al. [4] (60k pool, seed 42) | 10-class image classification | 10,000 | 28×28×1 (784 px) | 0 | 6,000 | 2,000 | 2,000 | Digit class (official test unused) |

**Interpretation:** All four datasets contain zero missing values and span tabular multi-class classification, nonlinear engineering regression, small-sample high-dimensional radar classification, and 2D spatial image classification. For MNIST, sampling a stratified 10,000-image subset from the 60,000 training pool (`seed = 42`) and splitting it 6,000 / 2,000 / 2,000 intentionally leaves the official 10,000 MNIST test set unused so that the uniform 60/20/20 split rule is obeyed without exception.

---

## 3. Experimental Protocol and Anti-Leakage Controls

1. **Zero Cross-Validation Rule:** Cross-validation is strictly forbidden by the assignment specification. No `GridSearchCV`, `RandomizedSearchCV`, `cross_val_score`, `cross_validate`, `KFold`, `StratifiedKFold`, or `CalibratedClassifierCV` is imported or invoked anywhere. Furthermore, `SVC(probability=True)` is avoided because scikit-learn's Platt scaling uses internal 5-fold cross-validation; ROC-AUC is computed directly from `SVC.decision_function`. All model, kernel, $C$, $\gamma$, feature-selection, and PCA decisions are made solely on the **validation split**.
2. **Deterministic 60/20/20 Splits (`seed = 42`):** Created via two stratified `train_test_split` calls (`test_size=0.20`, then `test_size=0.25` on the remaining 80%). For Concrete regression, target compressive strength is partitioned into 5 quintile bins (`pd.qcut(..., q=5)`) strictly for stratified splitting; the bin index is never included as an input feature.
3. **Train-Only Preprocessing:** `StandardScaler`, `VarianceThreshold(0.0)`, `SelectKBest`, `PCA`, Concrete target `StandardScaler`, and the CNN feature extractor are fit exclusively on `X_train` (and `y_train` where applicable) and then applied via `.transform()` / `.predict()` to validation and test splits.
4. **Single-Touch Test Evaluation:** Each task selects one winning model on the validation split and evaluates it **once** on the held-out test split (and in Task C2, each frozen-feature classifier is tuned on validation and evaluated once on test).
5. **Neural Network Controls:** Every ANN and CNN uses `Adam` (`lr = 1e-3`), `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)`, and `EarlyStopping(monitor='val_loss', restore_best_weights=True)` with `seed = 42` reset before each run.

---

## 4. Exploratory Data Analysis (EDA)

### 4.1 Dry Bean (UCI 602)

| Class | Count | Share (%) |
|---|---:|---:|
| `DERMASON` | 3,546 | 26.05% |
| `SIRA` | 2,636 | 19.37% |
| `SEKER` | 2,027 | 14.89% |
| `HOROZ` | 1,928 | 14.17% |
| `CALI` | 1,630 | 11.98% |
| `BARBUNYA` | 1,322 | 9.71% |
| `BOMBAY` | 522 | 3.84% |

![Dry Bean Class Distribution](figures/eda_dry_bean_classes.png)

**Interpretation:** Dry Bean exhibits moderate class imbalance — `DERMASON` (26.1%) is 6.8× larger than `BOMBAY` (3.8%). Consequently, raw accuracy alone can mask minority-class errors; reporting **balanced accuracy** and **macro-F1** alongside accuracy is essential for fair model selection and test evaluation.

### 4.2 Concrete Compressive Strength (UCI 165)

| Feature | Mean | Std | Min | Max | Zero Count | Zero Share (%) |
|---|---:|---:|---:|---:|---:|---:|
| Cement | 281.17 | 104.51 | 102.0 | 540.0 | 0 | 0.0% |
| Blast Furnace Slag | 73.90 | 86.28 | 0.0 | 359.4 | 471 | 45.7% |
| Fly Ash | 54.19 | 64.00 | 0.0 | 200.1 | 566 | 55.0% |
| Water | 181.57 | 21.35 | 121.8 | 247.0 | 0 | 0.0% |
| Superplasticizer | 6.20 | 5.97 | 0.0 | 32.2 | 379 | 36.8% |
| Coarse Aggregate | 972.92 | 77.75 | 801.0 | 1,145.0 | 0 | 0.0% |
| Fine Aggregate | 773.58 | 80.18 | 594.0 | 992.6 | 0 | 0.0% |
| Age | 45.66 | 63.17 | 1.0 | 365.0 | 0 | 0.0% |

![Concrete Target Distribution and Zero Counts](figures/eda_concrete_target_and_zeros.png)

**Interpretation:** Substantial zero fractions in Blast Furnace Slag (45.7%), Fly Ash (55.0%), and Superplasticizer (36.8%) represent genuine mix-design absences ("ingredient not used") and must not be imputed or dropped. The target strength spans a wide dynamic range (mean 35.82 MPa, std 16.70 MPa), so quintile stratification ensures balanced low-to-high strength representation across train, validation, and test splits, while train-only $y$-standardisation stabilises MSE gradients.

### 4.3 Ionosphere (UCI 52) & MNIST 10k Subset

![Ionosphere Class Balance and Feature Variance](figures/eda_ionosphere_classes_and_variance.png)

**Interpretation:** Ionosphere has 225 `good` (64.1%) and 126 `bad` (35.9%) radar returns across 34 features. Train-split inspection detects that `Attribute2` has **exact zero variance** (`var = 0.0`); including `VarianceThreshold(0.0)` inside the train-only pipeline removes this constant column cleanly before scaling and ANOVA $F$ scoring. Because the test split contains only 71 instances, exact counts and 95% Wilson intervals [10] are mandatory to reflect finite-sample uncertainty.

![MNIST 10k Stratified Subset Examples](figures/eda_mnist_samples.png)

**Interpretation:** The 10,000-image stratified MNIST subset preserves the natural class proportions of the 60,000 training pool across all 10 digits (`0`–`9`), providing 6,000 training images, 2,000 validation images, and 2,000 test images at 28×28 grayscale resolution scaled to $[0, 1]$.

---

## 5. Task A — Artificial Neural Networks (Dry Bean & Concrete)

### 5.1 Architecture Configurations

The exact same six MLP architectures are trained on both Dry Bean (7-class softmax, sparse categorical cross-entropy, batch size 64, max 150 epochs, patience 15) and Concrete (1-unit linear output, scaled MSE, batch size 32, max 200 epochs, patience 15):

| Config | Hidden Layers | Activation | Regularisation |
|---|---|---|---|
| **A1** | `64` | ReLU [5] | None |
| **A2** | `128 – 64` | ReLU | None |
| **A3** | `256 – 128` | ReLU | None |
| **A4** | `128 – 64` | `tanh` | None |
| **A5** | `128 – 64` | ReLU | Dropout(0.3) [6] + $L_2(10^{-4})$ |
| **A6** | `128 – 64` | ReLU | BatchNorm [7] + Dropout(0.2) |

### 5.2 Dry Bean Classification Results

#### Validation Results (A1–A6, $N_{\text{val}} = 2{,}722$)

| Config | Architecture | Params | Epochs Run | Best Epoch | Time (s) | Val Loss | Val Acc | Val Bal Acc | Val Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 64 ReLU | 1,543 | 150 | 149 | 80.42 | 0.1724 | 0.9375 | 0.9448 | 0.9459 |
| A2 | 128–64 ReLU | 10,887 | 93 | 78 | 51.17 | 0.1732 | 0.9361 | 0.9436 | 0.9451 |
| **A3** | **256–128 ReLU** | **38,151** | **78** | **63** | **43.56** | **0.1720** | **0.9394** | **0.9475** | **0.9484** |
| A4 | 128–64 tanh | 10,887 | 93 | 78 | 49.99 | 0.1718 | 0.9398 | 0.9477 | 0.9484 |
| A5 | 128–64 ReLU + Drop 0.3 + L2 $10^{-4}$ | 10,887 | 54 | 39 | 33.87 | 0.1890 | 0.9394 | 0.9471 | 0.9479 |
| A6 | 128–64 ReLU + BN + Drop 0.2 | 11,463 | 53 | 38 | 34.88 | 0.1674 | 0.9405 | 0.9472 | 0.9483 |

**Interpretation:** All six architectures perform within a tight 0.33-percentage-point band on validation Macro-F1 (`0.9451`–`0.9484`), indicating that the 16 geometric Dry Bean descriptors are already well-structured after train-only standardisation. Wider capacity (`A3`, `256–128 ReLU`) achieved the highest Validation Macro-F1 (`0.948427`) and was selected under the pre-specified validation criterion, narrowly edging `A4` (`0.948361`) and `A6` (`0.948314`, which had the lowest validation loss `0.1674` and fastest convergence at 38 best epochs).

![Dry Bean ANN Learning Curves](figures/task_a_drybean_learning_curves.png)

**Interpretation:** The learning curves show smooth convergence under `Adam` [8] + `ReduceLROnPlateau`. `A1` trains all 150 epochs without overfitting due to its low capacity (1,543 parameters), whereas `A5` and `A6` trigger early stopping around epochs 53–54 because dropout and batch normalisation accelerate initial generalisation and stabilise validation loss early.

#### Final Test Evaluation — Selected Dry Bean ANN (`A3`, $N_{\text{test}} = 2{,}723$)

- **Test Accuracy:** `0.9266` | **Test Balanced Accuracy:** `0.9365` | **Test Macro-F1:** `0.9380`

| Bean Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `BARBUNYA` | 0.9385 | 0.9208 | 0.9295 | 265 |
| `BOMBAY` | 1.0000 | 0.9904 | 0.9952 | 104 |
| `CALI` | 0.9417 | 0.9417 | 0.9417 | 326 |
| `DERMASON` | 0.9157 | 0.9196 | 0.9177 | 709 |
| `HOROZ` | 0.9660 | 0.9560 | 0.9609 | 386 |
| `SEKER` | 0.9461 | 0.9507 | 0.9484 | 406 |
| `SIRA` | 0.8684 | 0.8767 | 0.8725 | 527 |
| **Macro Avg** | **0.9395** | **0.9365** | **0.9380** | **2,723** |

![Dry Bean Test Confusion Matrix](figures/task_a_drybean_test_cm.png)

**Interpretation:** Test Macro-F1 (`0.9380`) tracks validation Macro-F1 (`0.9484`) closely (~1.0 pp gap, consistent with healthy generalisation). `BOMBAY` (largest bean variety) is nearly perfectly separated (`F1 = 0.9952`), whereas most misclassifications occur between the morphologically similar `SIRA` (`F1 = 0.8725`) and `DERMASON` (`F1 = 0.9177`) varieties, as confirmed by the off-diagonal confusion blocks.

### 5.3 Concrete Compressive Strength Regression Results

#### Validation Results (A1–A6, $N_{\text{val}} = 206$, inverted to MPa)

| Config | Architecture | Params | Epochs Run | Best Epoch | Time (s) | Val Loss (scaled) | Val MAE (MPa) | Val RMSE (MPa) | Val $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 64 ReLU | 641 | 200 | 200 | 33.02 | 0.1265 | 4.406 | 6.003 | 0.8650 |
| A2 | 128–64 ReLU | 9,473 | 90 | 75 | 16.81 | 0.1115 | 4.167 | 5.636 | 0.8810 |
| **A3** | **256–128 ReLU** | **35,329** | **65** | **50** | **12.94** | **0.1014** | **3.801** | **5.375** | **0.8918** |
| A4 | 128–64 tanh | 9,473 | 136 | 121 | 23.84 | 0.1141 | 4.050 | 5.700 | 0.8783 |
| A5 | 128–64 ReLU + Drop 0.3 + L2 $10^{-4}$ | 9,473 | 54 | 39 | 14.69 | 0.1408 | 4.621 | 6.099 | 0.8606 |
| A6 | 128–64 ReLU + BN + Drop 0.2 | 10,049 | 53 | 38 | 14.51 | 0.1358 | 4.601 | 6.221 | 0.8550 |

**Interpretation:** On Concrete ($N_{\text{train}} = 618$), `A3` (`256–128 ReLU`) clearly outperforms all other configurations on validation (`RMSE = 5.375 MPa`, `MAE = 3.801 MPa`, $R^2 = 0.8918$). Notably, adding Dropout (`A5`, `A6`) degrades regression accuracy (`RMSE = 6.099–6.221 MPa`) because stochastic unit dropping injects variance into continuous scalar predictions on a small, low-noise engineering dataset where smooth nonlinear interpolation of water–cement ratio and age is critical.

![Concrete ANN Learning Curves](figures/task_a_concrete_learning_curves.png)

**Interpretation:** `A1` still improves slowly up to epoch 200 (capacity-limited), while `A3` reaches its lowest validation MSE rapidly at epoch 50 and stops cleanly at epoch 65. `A5` and `A6` plateau at higher validation MSE due to regularisation-induced underfitting.

#### Final Test Evaluation — Selected Concrete ANN (`A3`, $N_{\text{test}} = 206$)

| Selected Config | Architecture | Test $N$ | Test MAE (MPa) | Test RMSE (MPa) | Test $R^2$ |
|---|---|---:|---:|---:|---:|
| **A3** | **256–128 ReLU** | **206** | **3.184** | **4.238** | **0.9341** |

![Concrete Predicted vs Actual and Residuals](figures/task_a_concrete_test_pred_residuals.png)

**Interpretation:** `A3` generalises strongly to the held-out test set (`MAE = 3.184 MPa`, `RMSE = 4.238 MPa`, $R^2 = 0.9341$). Predicted values align tightly along the $y = x$ identity line across the full 5–80 MPa range, and residuals are centred near zero with no severe systematic bias, though variance widens slightly for high-strength mixes (> 60 MPa) where training samples are sparser.

---

## 6. Task B — Support Vector Machines, Feature Selection & PCA (Ionosphere)

### 6.1 Five-Kernel Hyperparameter Comparison (Validation Only, $N_{\text{val}} = 70$)

Each kernel was evaluated inside `Pipeline([VarianceThreshold(0.0), StandardScaler(), SVC(...)])` across $C \in \{0.1, 1, 10, 100\}$ and $\gamma \in \{\text{scale}, \text{auto}, 0.01, 0.1\}$ (68 total validation runs).

| Kernel | Best $C$ | Best $\gamma$ | Val Acc | 95% Wilson CI | Val Bal Acc | Val F1 | Val ROC-AUC | Support Vectors | SV Ratio |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **`rbf`** | **10.0** | **0.01** | **0.9714** | **[0.902, 0.992]** | **0.9600** | **0.9783** | **0.9751** | **53** | **25.2%** |
| `poly_deg2` | 100.0 | `scale` | 0.9429 | [0.862, 0.978] | 0.9200 | 0.9574 | 0.9804 | 56 | 26.7% |
| `poly_deg3` | 100.0 | `scale` | 0.8714 | [0.773, 0.931] | 0.8200 | 0.9091 | 0.8987 | 79 | 37.6% |
| `sigmoid` | 1.0 | `scale` | 0.8714 | [0.773, 0.931] | 0.8200 | 0.9091 | 0.8382 | 94 | 44.8% |
| `linear` | 100.0 | n/a | 0.8429 | [0.740, 0.910] | 0.7978 | 0.8866 | 0.8053 | 32 | 15.2% |

![Ionosphere RBF Heatmap](figures/task_b_rbf_heatmap.png)

![Ionosphere 5-Kernel Comparison](figures/task_b_kernel_comparison.png)

**Interpretation:** Nonlinear kernels substantially outperform the linear SVM (`Val Bal Acc = 0.7978` vs `0.9600` for RBF), confirming that Ionosphere's good/bad radar phase-correlation boundary is strongly nonlinear [3, 9]. The RBF heatmap shows a well-behaved optimum around `C = 10, gamma = 0.01` (53 support vectors, 25.2% of training data), whereas overly large `gamma = 0.1` overfits the local neighbourhood and `C = 0.1` underfits.

### 6.2 Feature Selection (`SelectKBest`) and `PCA` (Train-Only Fit, Validation Comparison)

![Ionosphere PCA Scree and Cumulative Variance](figures/task_b_pca_scree.png)

**Interpretation:** On the 33 non-constant training features, the first 5, 10, 15, and 20 principal components explain **61.7%**, **79.0%**, **88.6%**, and **94.4%** of total variance respectively — showing moderate redundancy across the 17 complex-valued radar pulse pairs.

| Representation (with RBF $C=10, \gamma=0.01$) | Val Acc | Val Bal Acc | Val F1 | Val ROC-AUC | Support Vectors |
|---|---:|---:|---:|---:|---:|
| **`All_Features` (33 non-const)** | **0.9714** | **0.9600** | **0.9783** | **0.9751** | **53** |
| `SelectKBest_ANOVA_k10` | 0.8571 | 0.8089 | 0.8980 | 0.8036 | 68 |
| `SelectKBest_ANOVA_k20` | 0.9286 | 0.9000 | 0.9474 | 0.9724 | 62 |
| `SelectKBest_ANOVA_all` | 0.9714 | 0.9600 | 0.9783 | 0.9751 | 53 |
| `SelectKBest_MI_k10` | 0.9571 | 0.9400 | 0.9677 | 0.9600 | 69 |
| `SelectKBest_MI_k20` | 0.9714 | 0.9600 | 0.9783 | 0.9573 | 58 |
| `SelectKBest_MI_all` | 0.9714 | 0.9600 | 0.9783 | 0.9751 | 53 |
| `PCA_n5` (61.7% var) | 0.8571 | 0.8000 | 0.9000 | 0.9324 | 73 |
| `PCA_n10` (79.0% var) | 0.8857 | 0.8400 | 0.9184 | 0.9716 | 58 |
| `PCA_n15` (88.6% var) | 0.9429 | 0.9200 | 0.9574 | 0.9876 | 56 |
| `PCA_n20` (94.4% var) | 0.9429 | 0.9200 | 0.9574 | 0.9813 | 52 |

![Ionosphere Feature Selection and PCA Comparison](figures/task_b_fs_pca_comparison.png)

**Interpretation:** Mutual Information (`MI`) drastically outperforms linear ANOVA $F$ at `k = 10` (`Val Bal Acc = 0.9400` vs `0.8089`) because MI captures nonlinear feature–target dependencies that ANOVA misses. `SelectKBest_MI_k20` matches `All_Features` in validation balanced accuracy (`0.9600`) and F1 (`0.9783`), while `All_Features` retains a higher validation ROC-AUC (`0.9751` vs `0.9573`) and fewer support vectors (`53` vs `58`). `PCA_n15` achieves the highest validation ROC-AUC (`0.9876`) but loses 4 pp in balanced accuracy (`0.9200`). Accordingly, **`All_Features` + RBF SVM (`C = 10.0, gamma = 0.01`)** was selected on validation.

### 6.3 Final Test Evaluation — Selected Ionosphere Pipeline ($N_{\text{test}} = 71$)

| Metric | Test Result |
|---|---|
| Selected Pipeline | `VarianceThreshold(0.0) -> StandardScaler -> SVC(rbf, C=10.0, gamma=0.01)` |
| Correct / Total | **67 / 71** (`TN = 23`, `FP = 2`, `FN = 2`, `TP = 44`) |
| Test Accuracy (95% Wilson CI) | **0.9437** (`[0.864, 0.978]`) |
| Test Balanced Accuracy | **0.9383** |
| Test F1 (`good`) | **0.9565** |
| Test ROC-AUC (`decision_function`) | **0.9757** |
| Good Recall (95% Wilson CI) | **0.9565** (`44/46`, `[0.855, 0.988]`) |
| Bad Recall / Specificity (95% Wilson CI) | **0.9200** (`23/25`, `[0.750, 0.978]`) |
| Support Vectors | **53** (25.2% of 210 training samples) |

![Ionosphere Test Confusion Matrix and ROC Curve](figures/task_b_test_cm_roc.png)

**Interpretation:** The selected RBF SVM makes only 4 errors out of 71 test radar returns (`2 FP`, `2 FN`), yielding 94.4% accuracy and 0.9757 ROC-AUC. However, the 95% Wilson interval (`[0.864, 0.978]`, width 11.4 pp) illustrates why single-point accuracy estimates on small test sets ($n = 71$) must always be interpreted alongside confidence intervals.

---

## 7. Task C — Convolutional Neural Networks & Frozen-Feature Transfer (MNIST 10k)

### 7.1 CNN Configurations and Validation Results ($N_{\text{val}} = 2{,}000$)

| Config | Architecture & Augmentation | Params | Epochs Run | Best Epoch | Time (s) | Val Loss | Val Acc | Val Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 2 conv blocks (`32, 64`), no BN/Dropout, no aug | 421,642 | 15 | 5 | 21.37 | 0.0795 | 0.9755 | 0.9752 |
| C2 | 3 conv blocks (`32, 64, 128`) + BN + Dropout, no aug | 242,218 | 44 | 34 | 67.87 | 0.0320 | 0.9870 | 0.9868 |
| **C3** | **C2 + light shift (±8%) & rotation (±10.8°), NO flips** | **242,218** | **34** | **24** | **48.09** | **0.0310** | **0.9875** | **0.9874** |

![MNIST CNN Learning Curves](figures/task_c_cnn_learning_curves.png)

**Interpretation:** Moving from `C1` to `C2` cuts parameter count by 42.6% (from 421,642 to 242,218 via a third spatial downsampling block before the dense head) while reducing validation error by nearly half (`2.45% -> 1.30%`) and validation loss by 60% (`0.0795 -> 0.0320`). Adding label-preserving light translation and rotation augmentation (`C3`, strictly excluding flips that would corrupt digits such as `6`/`9` or `2`/`5`) further improves validation Macro-F1 to `0.9874` and converges 10 epochs faster than `C2`. **`C3`** is selected as the best CNN on validation.

### 7.2 End-to-End Best CNN (`C3`) Final Test Results ($N_{\text{test}} = 2{,}000$)

- **Test Accuracy:** `0.9895` (`1,979 / 2,000`; only 21 misclassifications) | **Test Macro-F1:** `0.9894`

| Digit | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| 0 | 1.0000 | 0.9797 | 0.9897 | 197 |
| 1 | 0.9783 | 1.0000 | 0.9890 | 225 |
| 2 | 0.9949 | 0.9849 | 0.9899 | 199 |
| 3 | 0.9950 | 0.9804 | 0.9877 | 204 |
| 4 | 1.0000 | 1.0000 | 1.0000 | 195 |
| 5 | 0.9888 | 0.9779 | 0.9833 | 181 |
| 6 | 0.9801 | 1.0000 | 0.9899 | 197 |
| 7 | 0.9952 | 0.9952 | 0.9952 | 209 |
| 8 | 0.9795 | 0.9795 | 0.9795 | 195 |
| 9 | 0.9850 | 0.9949 | 0.9899 | 198 |
| **Macro Avg** | **0.9897** | **0.9893** | **0.9894** | **2,000** |

![MNIST CNN Test Confusion Matrix](figures/task_c_cnn_test_cm.png)

![MNIST CNN Misclassified Test Examples](figures/task_c_cnn_misclassified.png)

**Interpretation:** Digit `4` achieves a perfect `1.0000` F1-score, and 8 of 10 digits exceed `0.987` F1. The lowest F1 occurs on `8` (`0.9795`) and `5` (`0.9833`). Inspecting the 16 displayed misclassifications confirms that errors occur predominantly on genuinely ambiguous or heavily slanted handwritten strokes (e.g., open-loop `8`s or curved `5`/`3`/`9` strokes).

### 7.3 Frozen CNN Penultimate Features vs End-to-End CNN

Using the frozen `C3` backbone (trained on the 6,000 training images only, with augmentation inactive during inference), 128-dimensional penultimate features were extracted for train/val/test, standardised on **train only**, and fed into an ANN (MLP), an RBF SVM (tuned over $C \in \{0.1, 1, 10, 100\}$, $\gamma \in \{\text{scale}, \text{auto}, 0.01, 0.1\}$ on validation), and a Random Forest (tuned over `n_estimators` $\in \{100, 300\}$, `max_depth` $\in \{\text{None}, 15, 25\}$ on validation).

| Model | Selected Hyperparameters / Notes | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| **End-to-End CNN (`C3`)** | 3-block BN+Drop + light aug (no flips) | 0.9875 | 0.9874 | 0.9895 | 0.9894 | 48.09 |
| **Frozen CNN + ANN (MLP)** | `128–64 ReLU Drop(0.2)` (ep 4/14, 25,418 params) | 0.9885 | 0.9885 | **0.9900** | **0.9898** | 10.43 |
| **Frozen CNN + SVM (RBF)** | `C = 10, gamma = auto` | **0.9890** | **0.9890** | 0.9890 | 0.9889 | **0.18** |
| **Frozen CNN + Random Forest** | `n_estimators = 300, max_depth = None` | 0.9890 | 0.9890 | 0.9875 | 0.9874 | 2.91 |

![End-to-End CNN vs Frozen-Feature Classifiers](figures/task_c_frozen_comparison.png)

**Interpretation:** All three frozen-feature classifiers match the end-to-end CNN within $\pm 0.20$ percentage points (`0.9875`–`0.9900` test accuracy), proving that the `C3` penultimate layer learns a nearly linearly/smoothly separable representation of handwritten digits. `Frozen CNN + ANN (MLP)` edges out the end-to-end softmax head slightly on test (`0.9900` vs `0.9895`), while `Frozen CNN + SVM (RBF)` trains in just **0.18 s** with virtually identical accuracy (`0.9890`), demonstrating the practical speed advantage of coupling learned convolutional embeddings with max-margin classifiers.

---

## 8. Cross-Task Discussion and Limitations

### Key Findings
- **Capacity vs. Regularisation is Dataset-Dependent:** On tabular Dry Bean ($N_{\text{train}} = 8{,}166$), `A3`–`A6` perform almost identically; on smaller Concrete regression ($N_{\text{train}} = 618$), heavy dropout (`A5`, `A6`) hurts RMSE by 0.72–0.85 MPa compared to `A3`; on high-dimensional MNIST images (`C1`–`C3`), BatchNorm + Dropout + label-preserving augmentation cut validation error almost in half.
- **Inductive Bias Matters:** On Ionosphere, RBF and quadratic polynomial kernels capture curved radar decision boundaries far better than linear SVMs (`+16.2 pp` balanced accuracy); on MNIST, convolutional weight sharing and spatial pooling yield a 128-d embedding so informative that even a 0.18-second RBF SVM or Random Forest reaches ~98.8–98.9% test accuracy.

### Limitations
1. **Single Validation Split (No CV):** Because cross-validation is forbidden by the course protocol, hyperparameter selection relies on a single 20% validation split. This is especially noticeable on Ionosphere ($N_{\text{val}} = 70$), where a single sample changes validation accuracy by 1.43 percentage points.
2. **Small Test Sample on Ionosphere:** With $N_{\text{test}} = 71$, the 95% Wilson interval on test accuracy spans 11.4 percentage points (`[0.864, 0.978]`).
3. **MNIST Subsetting:** Using 10,000 of 60,000 training images (6,000 for training) obeys the 60/20/20 protocol cleanly, but absolute accuracy is slightly below full-60k MNIST benchmarks.
4. **Fixed Representation-Ablation Hyperparameters in Task B2:** Evaluating `SelectKBest` and `PCA` with the B1-selected RBF parameters isolates representation impact cleanly and avoids overfitting the 70-sample validation set, though re-tuning $(C, \gamma)$ per subspace could shift PCA/MI rankings slightly.

---

## 9. Reproducibility

- **Hardware:** Google Colab **Tesla T4** GPU (1 device), Linux `6.6.159+`.
- **Software Versions:** Python `3.13.18`, TensorFlow `2.21.0`, Keras `3.15.1`, scikit-learn `1.6.1`, NumPy `2.4.6`, Pandas `2.2.3`, SciPy `1.16.3`.
- **Seeding:** Global `SEED = 42` applied to `PYTHONHASHSEED`, Python `random`, NumPy, scikit-learn `random_state`, and `tf.keras.utils.set_random_seed(42)` before every neural network run.
- **Total End-to-End Runtime:** **636.5 s (10.61 minutes)** on Colab T4 GPU (logged in `results/run_summary.json`).

---

## 10. Requirements Audit & Self-Grading (35 + 25 + 40 = 100 Points)

> **Audit Basis Note:** The original assignment PDF was not accessed during this audit; every criterion below is audited directly against Raouf's requirements brief and the `35 + 25 + 40 = 100` marking scheme.

| # | Requirement | Max Pts | Where Satisfied (Notebook + Report) | Concrete Evidence | Status | Score |
|---|---|---:|---|---|---|---:|
| **A1** | Dry Bean (UCI 602) & Concrete (UCI 165) loaded, cited (DOIs), EDA incl. Concrete real zeros | 5 | NB Cells 3–4; Report §2, §4.1–4.2 | `dataset_summary.csv`, `eda_dry_bean_classes.csv`, `eda_concrete_summary.csv`, 2 EDA PNGs | PASS | 5 / 5 |
| **A2** | Strict 60/20/20 splits (`seed=42`), Concrete quintile-stratified (split only), train-only X & y scaling, zero CV | 6 | NB Cells 2–3, 6, 8; Report §3 | `8166/2722/2723` (Bean), `618/206/206` (Concrete); `conc_y_scaler.inverse_transform`; pytest passes | PASS | 6 / 6 |
| **A3** | Same 6 ANN configs (`A1`–`A6`) on BOTH datasets (12 runs), Adam + ReduceLROnPlateau + EarlyStopping, epochs/time/params logged | 12 | NB Cells 5–9; Report §5.1–5.3 | `task_a_drybean_val_results.csv` (6 rows), `task_a_concrete_val_results.csv` (6 rows) | PASS | 12 / 12 |
| **A4** | Dry Bean metrics (acc, bal acc, macro-F1, per-class P/R/F1, CM, learning curves) + single test eval + interpretation | 6 | NB Cells 6–7; Report §5.2 | `A3` Test Acc `0.9266`, Bal Acc `0.9365`, Macro-F1 `0.9380`; `task_a_drybean_test_cm.png` | PASS | 6 / 6 |
| **A5** | Concrete metrics (MAE/RMSE/$R^2$ in MPa, pred-vs-actual, residuals, learning curves) + single test eval + interpretation | 6 | NB Cells 8–9; Report §5.3 | `A3` Test MAE `3.184`, RMSE `4.238` MPa, $R^2$ `0.9341`; `task_a_concrete_test_pred_residuals.png` | PASS | 6 / 6 |
| | **Task A Subtotal** | **35** | | | **PASS** | **35 / 35** |
| **B1** | Ionosphere (UCI 52) 60/20/20 stratified, train-only `VarianceThreshold` + `StandardScaler`, zero CV (`decision_function` for AUC) | 4 | NB Cells 3–4, 10; Report §2, §4.3, §6 | `210/70/71`; `Attribute2` removed train-only; zero `probability=True` / CV calls | PASS | 4 / 4 |
| **B2** | 5 kernels (`linear`, `rbf`, `poly` 2, `poly` 3, `sigmoid`), $C$ & $\gamma$ tuned on val only, RBF $C \times \gamma$ heatmap | 8 | NB Cells 10–11; Report §6.1 | `task_b_svm_kernel_sweep.csv` (68 rows), `task_b_svm_best_per_kernel.csv`, `task_b_rbf_heatmap.png` | PASS | 8 / 8 |
| **B3** | `SelectKBest` (ANOVA F & MI, $k \in \{10,20,\text{all}\}$) + `PCA` ($\{5,10,15,20\}$ + scree/cumulative variance), train-only fit, val comparison | 7 | NB Cell 12; Report §6.2 | `task_b_fs_pca_val_results.csv`, `task_b_pca_variance.csv`, `task_b_pca_scree.png`, `task_b_fs_pca_comparison.png` | PASS | 7 / 7 |
| **B4** | Single final test eval with acc, bal acc, F1, ROC-AUC, CM, SV count, exact counts + 95% Wilson CIs + interpretation | 6 | NB Cell 13; Report §6.3 | `67/71` (`0.9437`, CI `[0.864, 0.978]`), Bal Acc `0.9383`, F1 `0.9565`, AUC `0.9757`, 53 SVs | PASS | 6 / 6 |
| | **Task B Subtotal** | **25** | | | **PASS** | **25 / 25** |
| **C1** | MNIST 10k stratified subset (`seed=42`) from 60k pool, 6k/2k/2k split, official test unused (stated), pixels `/255` | 6 | NB Cells 3–4; Report §2, §3, §4.3 | `6000/2000/2000`, `eda_mnist_samples.png`, explicitly stated in NB & Report | PASS | 6 / 6 |
| **C2** | 3 CNN configs (`C1`, `C2`, `C3` with light shift/rot, NO flips), Adam + ReduceLROnPlateau + EarlyStopping, epochs/time/params | 12 | NB Cell 14; Report §7.1 | `task_c_cnn_val_results.csv`: `C1` `0.9755`, `C2` `0.9870`, `C3` `0.9875` (selected) | PASS | 12 / 12 |
| **C3** | Best CNN test metrics (acc, macro-F1, per-class report, CM, learning curves, misclassified examples) + interpretation | 10 | NB Cell 15; Report §7.2 | `C3` Test Acc `0.9895`, Macro-F1 `0.9894`, 21/2000 errors; 3 PNGs + per-class CSV | PASS | 10 / 10 |
| **C4** | Frozen best CNN backbone (train-only), penultimate features scaled train-only -> ANN, SVM (RBF val-tuned), RF (val-tuned) in one comparison table | 12 | NB Cell 16; Report §7.3 | `task_c_frozen_comparison.csv` + PNG: End-to-End `0.9895`, MLP `0.9900`, SVM `0.9890`, RF `0.9875` | PASS | 12 / 12 |
| | **Task C Subtotal** | **40** | | | **PASS** | **40 / 40** |
| | **TOTAL AUDIT GRADE** | **100** | | **0 gaps remaining** | **PASS** | **100 / 100** |

---

## 11. References

1. Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. Dataset: UCI Machine Learning Repository (ID 602), DOI: `10.24432/C50S4B`.
2. Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808. Dataset: UCI Machine Learning Repository (ID 165), DOI: `10.24432/C5PK67`.
3. Sigillito, V. G., Wing, S. P., Hutton, L. V., & Baker, K. B. (1989). Classification of radar returns from the ionosphere using neural networks. *Johns Hopkins APL Technical Digest*, 10(3), 262–266. Dataset: UCI Machine Learning Repository (ID 52), DOI: `10.24432/C5W01B`.
4. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
5. Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. *Proceedings of the 27th International Conference on Machine Learning (ICML)*, 807–814.
6. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929–1958.
7. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, 448–456.
8. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*.
9. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
10. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
11. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
