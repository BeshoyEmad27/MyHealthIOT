# How this project works: a full explanation

This guide explains **what the project does, why each step exists, and how every file implements it**. Read it top to bottom once; afterwards use it as a reference.

---

## 1. The big picture

**Goal.** A published paper (HealthAIoT) trains a small neural network (an MLP) to predict whether a person has diabetes. We rebuild that network ourselves, train it on **different** data (does a patient have cardiovascular disease?), and check whether the paper's design is actually better than a much simpler network.

```
raw CSV ──► clean ──► split (train/val/test) ──► scale ──► train paper MLP ─┐
                                                      └───► train baseline ──┤
                                                                             ▼
                                                    evaluate ONCE on test set ──► tables, figures
```

Each box maps to code:

| Stage | Function / file | Notebook |
|---|---|---|
| Load + clean | `data.load_raw`, `data.clean` | 01, 02 |
| Split | `data.make_splits` | 02 |
| Scale | `data.scale` | 02 |
| Loaders | `data.make_loaders` | 03, 04 |
| Models | `models.PaperMLP`, `models.BaselineMLP` | 03, 04 |
| Training | `train.fit`, `experiments.train_*` | 03, 04 |
| Evaluation | `evaluate.*` | 05 |

---

## 2. The task: binary classification on tabular data

Each patient is a row of 11 numbers (age, blood pressure, cholesterol, …). The label `cardio` is 1 (disease) or 0 (none). The model reads the 11 numbers and outputs **two scores (logits)**, one per class; the larger score is the prediction.

---

## 3. The data and why it must be cleaned

`cardio_train.csv` has 70,000 rows, no missing values, and a 50/50 target. Three traps:

1. **Format**: separated by `;`, and `age` is in **days**.
2. **Impossible values**: systolic pressure of 16,020, negative pressures, a height of 55 cm, a weight of 10 kg. A network would try to learn from these recording errors.
3. **Order of blood pressure**: 1,234 rows have systolic below diastolic, which is physiologically impossible.

`data.clean()` applies fixed limits (height 120–220 cm, weight 30–200 kg, systolic 70–250, diastolic 40–200, systolic > diastolic), drops duplicates, converts age to years, and recodes gender to 0/1. Result: **68,591 rows (98 %)**. Each step's row count is saved in `results/tables/cleaning_log.csv`.

**Why cleaning before the split is safe.** Leakage means test-set information influencing training. These rules are fixed numbers decided from medical common sense, not computed from the data, so they carry no test-set information.

---

## 4. Splitting: train, validation, test

| Set | Share | Purpose |
|---|---|---|
| Train (41,154) | 60 % | learn the weights |
| Validation (8,231) | 12 % | decide when to stop training |
| Test (19,206) | 28 % | final, one-time grade |

The ratio is the paper's. The split is **stratified** (each set keeps the same disease share, 49.5 %) and uses **seed 42**, so everyone gets identical sets. Row ids are saved to `data/processed/split_ids.npz`, which guarantees the baseline uses the same rows as the paper model.

**The golden rule:** the test set is used once, at the end. If you adjust the model after looking at test results, the test score is no longer an honest estimate.

---

## 5. Scaling

Features live on different scales (age ≈ 53, smoke ∈ {0,1}, systolic ≈ 120). Neural networks train poorly on such mixes, so `StandardScaler` subtracts the mean and divides by the standard deviation for each feature.

**It is fitted on the training set only** and then applied unchanged to validation and test. Fitting on all data would let test-set means leak into training. You can see this in notebook 02: train means are exactly 0 and std 1, whereas validation and test are close but not exact.

---

## 6. The paper's model, piece by piece

```
Input (11)
 → Linear(11→128) → BatchNorm → LeakyReLU
 → Linear(128→64) → BatchNorm → LeakyReLU → Dropout(0.24237)
 → Linear(64→2)
```

| Component | What it does | Why it is there |
|---|---|---|
| **Linear layer** | `output = W·input + b` | learnable weights; the 128 and 64 are the layer widths |
| **BatchNorm** | re-centres and rescales each layer's outputs per mini-batch | stabilises and speeds up training |
| **LeakyReLU** | `x` if positive, `0.01·x` if negative | non-linearity; without it the network is just a linear model; the leak avoids "dead" neurons |
| **Dropout 0.24** | randomly zeroes 24 % of activations during training only | reduces overfitting |
| **Glorot init** | weights start with a variance suited to layer sizes | keeps signals from exploding or vanishing at the start |
| **Cross-entropy loss** | penalises confident wrong predictions | standard for classification |
| **AdamW** (lr 0.006771, wd 0.000031) | gradient descent with adaptive step sizes and decoupled weight decay | the optimiser the paper used |

**What training does.** For each mini-batch of 128 patients: forward pass → loss → `loss.backward()` computes how each weight should change → `optimizer.step()` updates them. One pass over all training patients is an **epoch**.

**Train vs eval mode.** `model.train()` enables dropout and lets BatchNorm use batch statistics. `model.eval()` disables dropout and uses BatchNorm's running averages. Forgetting `eval()` when predicting is a classic bug; `train.evaluate_loader` and `evaluate.predict` always switch it.

### What we changed from the paper

| | Paper | Ours | Why |
|---|---|---|---|
| Input | 21 | 11 | different dataset |
| Imbalance | SMOTE | none | our classes are 50/50 |
| Epochs, patience, LeakyReLU slope, BN order, seed | not reported | 100, 10, 0.01, Linear→BN→act, 42 | our choice; documented in `config.py` |

Because of this we call it an *adapted implementation*.

---

## 7. Early stopping

After each epoch we measure accuracy on the **validation** set. If it has not improved for 10 epochs, training stops, and `fit()` **restores the weights of the best epoch** (`copy.deepcopy(state_dict)`). This prevents training too long, and uses validation (not test) data to pick the model.

---

## 8. The baseline

`BaselineMLP`: `Linear(11→16) → ReLU → Linear(16→2)`, Adam lr 0.001, no BatchNorm, no dropout (226 parameters vs 10,306). It receives the **same split, scaler, batch size, seed and stopping rule**, so any difference in results comes from the model, not the setup. It answers: *is the paper's extra machinery worth it on our data?*

---

## 9. Evaluation

On the test set, each model is evaluated once:

* **Accuracy**: share of correct predictions.
* **Confusion matrix**: rows = truth, columns = prediction. Off-diagonal cells are the mistakes.
* **Precision** (of those predicted sick, how many are?), **recall** (of the truly sick, how many did we catch?) and **F1** (their harmonic mean), per class. We report **macro** F1 (plain mean over classes) and **weighted** F1 (weighted by class size), since the paper does not say which it used.
* **Curves**: train and validation loss and accuracy per epoch (`results/figures/curves_*.png`).

---

## 10. What the results mean

| | Accuracy | Macro F1 |
|---|---|---|
| Paper MLP | 0.7290 | 0.7285 |
| Baseline | 0.7294 | 0.7291 |
| Paper (own data) | 0.7830 | 0.7719 |

1. **The two models tie.** Across 3 seeds the gap (≈0.05 pt) is smaller than the seed-to-seed spread (≈0.1 pt), and its sign flips. A bigger network does not help when the features contain limited information.
2. **No overfitting**: train and validation curves stay within a few tenths of a point and plateau at ≈ 0.54 loss / 74 % accuracy. The zig-zag comes from the large learning rate.
3. **Disease class is harder**: recall ≈ 0.70, so ≈ 30 % of sick patients are missed. In screening this is the costly error; lowering the decision threshold would trade false alarms for fewer misses.
4. **The paper's 78.3 % is not comparable**: different disease, 21 vs 11 features, an imbalanced test set (a trivial classifier scores ≈ 84 % there vs ≈ 50 % here), and missing details in the paper.

---

## 11. File-by-file reference

* **`src/config.py`**: all constants. Change a hyperparameter here, never inside functions.
* **`src/data.py`**: `load_raw` (read CSV), `clean` (rules + log), `make_splits` (two stratified `train_test_split` calls to get 60/12/28), `scale` (fit on train), `make_loaders` (PyTorch `DataLoader`s; only the training loader shuffles, with a seeded generator).
* **`src/models.py`**: the two `nn.Module` classes and a parameter counter.
* **`src/train.py`**: `set_seed`, `evaluate_loader`, `fit` (loop + early stopping + history).
* **`src/experiments.py`**: builds model + optimiser from `config` and calls `fit`.
* **`src/evaluate.py`**: prediction, metrics, plots.
* **`src/inference.py`** and **`app/streamlit_app.py`**: the web front end (section 12).
* **`run_all.py`**: runs everything and writes `results/`.
* **`notebooks/`**: the same steps, with explanations and outputs, one concern per notebook; state is handed over through `data/processed/` and `results/checkpoints/`.

### Run order and outputs

`01` explore → `02` writes `split_ids.npz`, `arrays.npz` → `03` writes `paper_mlp.pt`, `history_paper.json` → `04` writes the baseline equivalents → `05` reads checkpoints, evaluates, writes `test_metrics.json`, `comparison.csv`, `per_class.csv`, confusion-matrix figures.

---

## 12. The Streamlit app

`streamlit run app/streamlit_app.py` starts a local web page (http://localhost:8501). It **does not train anything**: it loads what `run_all.py` produced.

| Needs | Created by | Used for |
|---|---|---|
| `results/checkpoints/*.pt` | training | the two models |
| `data/processed/scaler.json` | `data.save_scaler` | scaling a new patient exactly as training data was scaled |
| `results/tables/*` and `results/figures/*` | evaluation | the Results page |

**Prediction path** (`src/inference.py`): the form values are put in the fixed feature order → scaled with the *saved train-fitted* mean and std → passed through each model in `eval()` mode → `softmax` turns the two logits into probabilities → we show P(disease). `validate()` warns when an input is outside the ranges the models saw (the same limits as the cleaning rules).

**Why the scaler is saved:** the model only understands scaled numbers. Re-fitting a scaler on one patient (or on new data) would silently give wrong inputs, a common deployment bug.

**Caching:** `st.cache_resource` loads the models once; `st.cache_data` caches the CSV and tables, so the page reruns quickly each time you touch a widget (Streamlit reruns the whole script on every interaction).

**Deploying:** Streamlit Community Cloud works from a GitHub repo; commit `results/` and `data/processed/scaler.json` (they are small) so the app starts without retraining, and use a CPU-only torch to keep the install small.

**Limits to tell users:** about 3 in 10 true patients are predicted healthy, and the models never saw physiologically impossible inputs, so the demo is for teaching only.

---

## 13. Common questions

**Why not use SMOTE?** SMOTE synthesises extra minority-class samples. Our classes are already balanced, so it would add noise for no benefit.

**Why is validation accuracy sometimes higher than training accuracy?** Training metrics are computed after the same epoch in eval mode on a different sample; with nearly no overfitting the two are within noise.

**Why do notebooks and `run_all.py` agree exactly?** Same functions, same seed, deterministic CPU algorithms.

**Can I change a hyperparameter?** Yes, in `config.py`. Choose it using the **validation** score only; do not tune on the test score.

**How would I improve the model?** Feature engineering (BMI, pulse pressure), class weights or a lower threshold to raise recall, a tree-based baseline, and averaging over several seeds. For a fair claim, compare the modified model with the original on the same split, choosing the change on validation data.

**How do I reproduce on Colab?** Upload the repo, `!pip install -r requirements.txt`, then `!python run_all.py`.
