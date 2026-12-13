# Report draft — HealthAIoT MLP on the Cardiovascular Disease dataset

*All numbers below come from `HealthAIoT_Project.ipynb` (seed 42 unless stated).*

## 1. Cover sheet
Faculty: ______ · Course: ______ · Team no.: ______ · Members (name, ID): ______

## 2. The paper
**Citation:** H. Wang, K. A. Anurag, A. R. Benamer, P. Arora, G. Wander, M. R. Johnson, R. M. Anjana, V. Mohan, S. S. Gill, S. Uhlig, R. Buyya, "HealthAIoT: AIoT-driven smart healthcare system for sustainable cloud computing environments," *Internet of Things*, 2025. DOI: 10.1016/j.iot.2025.101555 (accepted 23 Feb 2025).

**Scope.** The paper has two MLPs (a diabetes predictor and a cloud scheduler). We re-implement **only the diabetes-prediction MLP** (§3.4, Table 5, Algorithm 2).

**Task.** Binary classification of diabetes risk from questionnaire-style health indicators.
**Original dataset.** CDC Diabetes Health Indicators (UCI), 253,680 records, 21 features, binary target; heavily imbalanced (13.93 % diabetic).
**Model.** 21 → 128 → 64 → 2; Leaky ReLU; BatchNorm on both hidden layers; dropout 0.24237 on the 2nd hidden layer; Glorot init; cross-entropy; AdamW (lr 0.006771, weight decay 0.000031); batch 128 (inferred from Table 5); split 60:12:28; StandardScaler; SMOTE on train only; early stopping on validation accuracy.
**Not reported:** number of epochs, early-stopping patience, Leaky ReLU slope, BN/activation order, random seed.
**Reported results:** accuracy 78.30 %, F1 0.7719 (averaging not stated); §4.5.4 gives 72.82 % precision (non-diabetic) and 76.53 % recall (diabetic), and error rates of 23.65 % / 22.18 %. *Note:* 76.53 % recall implies ≈23.47 % misses, so the paper's quoted figures are not perfectly self-consistent; we quote them as printed.
**Authors' stated limitations:** US-centric dataset limits generalisability; accuracy lower than state of the art because of the deliberately lightweight MLP.

## 3. The new dataset
Cardiovascular Disease dataset (Kaggle; file `cardio_train.csv`). 70,000 patient records; 11 features (age, gender, height, weight, systolic and diastolic BP, cholesterol, glucose, smoking, alcohol, activity) and the binary target `cardio` (50.0 % / 50.0 %). Different task domain and data from the paper's dataset; ≥ 2,000 records; public. *(Team to confirm it was not used in course sections.)*

After cleaning: **68,591** records (98.0 %). Split (stratified, seed 42): train **41,154** (60.0 %) · validation **8,231** (12.0 %) · test **19,206** (28.0 %). CVD prevalence is 49.5 % in each split.

## 4. Preprocessing
| Step | Rows removed | Remaining |
|---|---|---|
| Raw | – | 70,000 |
| Duplicates (ignoring `id`) | 24 | 69,976 |
| Height outside 120–220 cm | 53 | 69,923 |
| Weight outside 30–200 kg | 7 | 69,916 |
| Systolic BP outside 70–250 | 227 | 69,689 |
| Diastolic BP outside 40–200 | 995 | 68,694 |
| Systolic ≤ diastolic | 103 | 68,591 |

Other steps: `id` dropped; age days→years (÷365.25); gender recoded 0/1; cholesterol and glucose kept ordinal; StandardScaler fitted **on the training set only**; **no SMOTE** because classes are balanced. Cleaning thresholds are fixed physiological limits chosen before any modelling, so applying them before the split does not leak information. Seed 42 for split, initialisation and shuffling.

## 5. The model
Paper model as adapted: `Linear(11,128) → BN → LeakyReLU(0.01) → Linear(128,64) → BN → LeakyReLU(0.01) → Dropout(0.24237) → Linear(64,2)`; 10,306 trainable parameters.
Baseline: `Linear(11,16) → ReLU → Linear(16,2)`, Adam lr 1e-3, no BN/dropout; 226 parameters.

| Setting | Paper | Used |
|---|---|---|
| Input features | 21 | **11** (dataset) |
| Optimizer / lr / wd | AdamW / 0.006771 / 0.000031 | same |
| Batch | 128 (inferred) | 128 |
| Epochs / patience | not reported | max 100 / 10 (stopped at 21, best epoch 11) |
| Imbalance handling | SMOTE | none (balanced) |
| Leaky ReLU slope, BN order | not reported | 0.01, Linear→BN→Act |

Because of the 21→11 input change and the missing SMOTE step this is an **adapted implementation**.

## 6. Results
Test set, evaluated once per model.

| Model | Dataset | Accuracy | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|
| Paper (reported) | CDC Diabetes | 0.7830 | – | – | 0.7719* |
| Our paper-MLP | Cardio | 0.7282 | 0.7286 | 0.7280 | 0.7279 |
| Our baseline | Cardio | 0.7283 | 0.7286 | 0.7280 | 0.7280 |

\*averaging not stated in the paper; different dataset, so not a controlled comparison.

Per class:

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Paper-MLP | No CVD | 0.7217 | 0.7519 | 0.7365 | 9,703 |
| Paper-MLP | CVD | 0.7354 | 0.7040 | 0.7194 | 9,503 |
| Baseline | No CVD | 0.7218 | 0.7518 | 0.7365 | 9,703 |
| Baseline | CVD | 0.7354 | 0.7042 | 0.7195 | 9,503 |

Confusion matrices (rows = true, cols = predicted):
Paper-MLP `[[7296, 2407], [2813, 6690]]` · Baseline `[[7295, 2408], [2811, 6692]]`. ROC-AUC 0.7959 for both.
Figures: learning curves and confusion matrices in sections 3.3 and 3.4 of the notebook.

Supplementary (3 model seeds, same split; no decision depends on it): paper-MLP accuracy 0.7274 ± 0.0008, baseline 0.7285 ± 0.0004; ROC-AUC 0.7964 vs 0.7966.

## 7. Discussion
**Which model is better?** In practice neither. On seed 42 the gap is 0.01 accuracy point (0.7282 vs 0.7283). Over 3 seeds the baseline is marginally ahead on every seed (by 0.01–0.21 points; 0.11 on average), with the same ROC-AUC. The paper's heavier architecture (10,306 parameters, BatchNorm, dropout) buys nothing over a 226-parameter MLP on this data.

**Hardest class.** CVD is harder: recall 0.704 for both models vs 0.752 for No-CVD. ≈30 % of true CVD patients are predicted healthy (2,813 / 9,503 for the paper-MLP) — the clinically more costly error. The paper reports the same direction of error for diabetics (23.65 % missed).

**Learning curves.** Training and validation loss/accuracy track each other closely (gap of a few tenths of a point) and plateau within a few epochs at ≈0.54 loss / ≈74 % accuracy; there is no meaningful overfitting. Zig-zag between epochs reflects the large learning rate (0.0068). The performance ceiling is set by the information in the 11 features and by label/measurement noise, not by model capacity — consistent with both models landing at the same score.

**Versus the paper (78.3 %).** Not directly comparable: different disease and population; 21 vs 11 features (the CDC set includes self-rated health, BMI, age bands, etc.); imbalanced vs balanced classes; the paper applies SMOTE and evaluates accuracy on an imbalanced test set (where predicting the majority class is already ≈84 % accurate, so accuracy there is not on the same scale as ours); and the paper omits epochs/patience/seed. Our lower accuracy should not be read as an implementation failure; the equal-to-baseline result suggests the data, not the architecture, is the limit.

**Limitations.** Single split; BP values in this dataset are known to be noisy; threshold choices for cleaning are ours; paper details missing; the test set is a single sample of 19,206 patients.

**What we learned.** Rule-based cleaning matters for this dataset; leakage-free ordering of split/scale/clean; early stopping with a high learning rate; and that a larger model is not automatically better — always compare against a simple baseline.

## 8. Team contributions
| Member | Contribution |
|---|---|
| | |
