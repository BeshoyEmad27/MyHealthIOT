# HealthAIoT MLP on the Cardiovascular Disease dataset

Re-implementation of the diabetes-prediction MLP from H. Wang et al., "HealthAIoT: AIoT-driven smart healthcare
system for sustainable cloud computing environments", *Internet of Things*, 2025 (DOI 10.1016/j.iot.2025.101555),
trained on the Kaggle Cardiovascular Disease dataset (70,000 patients) and compared with a simple baseline.

- `HealthAIoT_Project.ipynb`: the full analysis (paper, data, cleaning, models, results)
- `report.md`: the written report

## Run the notebook

Open it in Google Colab and choose *Runtime > Run all* (the dataset is downloaded automatically), or locally:

```
pip install -r requirements.txt
jupyter notebook HealthAIoT_Project.ipynb
```
