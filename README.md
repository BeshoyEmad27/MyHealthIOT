# HealthAIoT MLP on the Cardiovascular Disease Dataset

Re-implementation of the diabetes-prediction MLP from **HealthAIoT** (Wang et al., *Internet of Things*, 2025, [DOI 10.1016/j.iot.2025.101555](https://doi.org/10.1016/j.iot.2025.101555)), trained on a **different public dataset** (Cardiovascular Disease, 70,000 patients) and compared with a **simple baseline** on the **identical split**.

> **Scope:** only the healthcare-prediction MLP (paper §3.4). The IoT/cloud infrastructure and the cloud-scheduler MLP are out of scope.
> **Honest label:** this is an *adapted* implementation (input 21 → 11 features, no SMOTE), not an exact reproduction.

## Results (test set, 19,206 patients, seed 42)

| Model | Dataset | Accuracy | Macro F1 |
|---|---|---|---|
| Paper (reported) | CDC Diabetes | 0.7830 | 0.7719 *(averaging unspecified)* |
| Our paper-MLP (10,306 params) | Cardio | 0.7290 | 0.7285 |
| Our baseline (226 params) | Cardio | 0.7294 | 0.7291 |

Over 3 seeds: paper-MLP 0.7293 ± 0.0010, baseline 0.7288 ± 0.0008, so the two models are indistinguishable. On this data the information in the 11 features limits accuracy, not model capacity. About 30 % of true patients are predicted healthy (CVD recall ≈ 0.70). The paper's 78.3 % is on a different dataset and is not a controlled comparison. Full discussion: [`report/report.md`](report/report.md).

| Learning curves | Confusion matrix |
|---|---|
| ![curves](results/figures/curves_paper.png) | ![cm](results/figures/cm_paper.png) |

## Quick start

```bash
git clone https://github.com/<you>/healthaiot-cardio-mlp && cd healthaiot-cardio-mlp
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # full pipeline, ~1 min on CPU, writes results/
python run_all.py --seeds    # plus 3-seed stability table
```

### Web app (Streamlit)

```bash
streamlit run app/streamlit_app.py     # after `python run_all.py` has been run once
```

Pages: **Overview**, **Data explorer** (quality problems, cleaning funnel, distributions), **Try the models** (enter a patient, get P(CVD) from both models, what-if blood-pressure curve), **Results** (tables, confusion matrices, learning curves, seed stability) and **Paper vs ours**. The app only *reads* the saved models, scaler and tables; it never retrains. It is an educational demo, not a medical device.

No GPU needed. Results are deterministic (seed 42). Alternatively run `notebooks/01 … 05` in order, in Jupyter, Colab or Kaggle (notebooks add the repo root to `sys.path` and use relative paths).

## Repository layout

```
data/raw/cardio_train.csv     original dataset (see data/README.md)
data/processed/               generated: split ids, scaled arrays
src/config.py                 every setting, marked paper / adapted / not-reported
src/data.py                   load, clean, stratified split, scale, loaders
src/models.py                 PaperMLP, BaselineMLP
src/train.py                  training loop + early stopping
src/experiments.py            train_paper(), train_baseline()
src/evaluate.py               metrics, confusion matrices, curves
run_all.py                    end-to-end script (same logic as the notebooks)
src/inference.py              single-patient prediction + input validation (used by the app)
app/streamlit_app.py          Streamlit front end
notebooks/                    01 explore · 02 preprocess · 03 paper model · 04 baseline · 05 evaluate
results/{figures,tables,checkpoints}
report/report.md              written report
docs/HOW_IT_WORKS.md          full explanation of the method and the code
```

## Design decisions at a glance

| Decision | Reason |
|---|---|
| Input layer 11 (paper: 21) | the dataset has 11 usable features |
| No SMOTE | target is balanced (50/50) |
| Rule-based cleaning before the split | fixed physiological limits, no data statistics, so no leakage |
| Stratified 60/12/28 split | same ratio as the paper |
| Scaler fitted on train only | prevents leakage |
| Early stopping on validation accuracy (patience 10, max 100 epochs) | paper uses early stopping but gives no values |
| Test set used once per model | no tuning on test data |

Settings the paper does **not** report (epochs, patience, LeakyReLU slope, BatchNorm/activation order, seed) are our choices and are listed in `src/config.py`.

## Reproducibility notes

* Seed 42 fixes the split, weight initialisation and batch order; `torch.use_deterministic_algorithms(True)` is on. Notebook and script runs give identical metrics.
* The saved split (`data/processed/split_ids.npz`) guarantees both models see the same rows.

## Data and attribution

Dataset: *Cardiovascular Disease dataset* (Kaggle, S. Ulianova). Paper: see DOI above. Code in `src/` was written for this course project.

## Team

| Member | Contribution |
|---|---|
| [Name] | [what they did] |
