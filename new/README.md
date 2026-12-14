# HealthAIoT MLP: Cardiovascular Disease Prediction

We re-implemented the diabetes-prediction neural network from the HealthAIoT paper (Wang et al., *Internet of Things*, 2025) and trained it on a different public dataset: the Kaggle **Cardiovascular Disease** dataset, 70,000 patients. Then we compared it with a much smaller baseline network on exactly the same data split.

**Main finding:** the paper's model (10,306 parameters) and the small baseline (226 parameters) reach the same test accuracy, **72.8 %**. The extra layers, BatchNorm and Dropout add nothing on this data. What limits accuracy is the information in the 11 input features, not the size of the model.

![Block diagram of the project](block_diagram.svg)

## Results

Measured on the test set (19,206 patients, 28 % of the data). Each model was evaluated on it only once.

| Model | Parameters | Accuracy | Macro F1 | CVD recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Paper MLP (re-implemented) | 10,306 | 72.82 % | 0.7279 | 0.704 | 0.796 |
| Baseline MLP | 226 | 72.83 % | 0.7280 | 0.704 | 0.796 |
| *Paper, as reported (CDC diabetes data)* | – | *78.30 %* | *0.7719* | – | – |

The paper's own figure comes from a different disease, a different dataset (21 features) and imbalanced classes, so it is context only, not a direct comparison. In our test set, about 30 % of true CVD patients are predicted healthy. That is the costliest type of error.

## The two models

| | Paper MLP | Baseline MLP |
|---|---|---|
| Layers | Linear 11→128 → BatchNorm → LeakyReLU → Linear 128→64 → BatchNorm → LeakyReLU → Dropout (0.24237) → Linear 64→2 | Linear 11→16 → ReLU → Linear 16→2 |
| Optimizer | AdamW, lr 0.006771, weight decay 3.1e-5 | Adam, lr 0.001 |
| Initialization | Glorot (Xavier) | PyTorch default |

Both models use the same training loop:
- cross-entropy loss and batch size 128
- up to 100 epochs, with early stopping on validation accuracy (patience 10)
- seed 42 for the split, the weight initialization and the shuffling

## Data pipeline

1. **Load** `data/cardio_train.csv`: 70,000 rows, 11 features, binary target `cardio` (50 % / 50 %).
2. **Clean** with fixed physiological limits on height, weight and blood pressure, drop duplicate rows and keep only rows with systolic > diastolic. This leaves **68,591 rows** (98 %).
3. **Prepare features:** age from days to years, gender as 0/1, cholesterol and glucose kept as ordinal values 1–3.
4. **Split** into train, validation and test (60 : 12 : 28), stratified by the target, with seed 42.
5. **Scale** with a StandardScaler fitted on the training set only. There is no SMOTE step because the classes are already balanced.

## Folder contents

```
new/
├── HealthAIoT_Project.ipynb   full analysis: paper, data, cleaning, models, results
├── report.md                  written report
├── streamlit_app.py           interactive demo app
├── block_diagram.svg          the diagram above
├── requirements.txt           packages for the app
├── requirements-notebook.txt  app packages + notebook packages
├── data/
│   └── cardio_train.csv       Kaggle Cardiovascular Disease dataset
└── models/                    trained weights loaded by the app
    ├── paper.pt
    ├── baseline.pt
    ├── scaler.joblib
    └── history.json
```

## How to run

**App:**

```
cd new
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app loads the saved models from `models/`, so it starts in a few seconds. If that folder is missing, the app trains both models (about 20 seconds) and saves them there. Use the **Retrain models** button in the sidebar after you change a model or a hyperparameter.

**Notebook:** open `HealthAIoT_Project.ipynb` in Google Colab and run all cells (a CPU is enough), or locally from inside `new/`:

```
pip install -r requirements-notebook.txt
jupyter notebook HealthAIoT_Project.ipynb
```

## References

- H. Wang et al., "HealthAIoT: AIoT-driven smart healthcare system for sustainable cloud computing environments," *Internet of Things*, 2025. DOI: [10.1016/j.iot.2025.101555](https://doi.org/10.1016/j.iot.2025.101555)
- Cardiovascular Disease dataset, Kaggle: <https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset>

*Educational project. Not a medical device and not medical advice.*
