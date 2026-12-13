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
