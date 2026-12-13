# HealthAIoT MLP on the Cardiovascular Disease dataset

Re-implementation of the diabetes-prediction MLP from H. Wang et al., "HealthAIoT: AIoT-driven smart healthcare
system for sustainable cloud computing environments", *Internet of Things*, 2025 (DOI 10.1016/j.iot.2025.101555),
trained on the Kaggle Cardiovascular Disease dataset (70,000 patients) and compared with a simple baseline.

- `HealthAIoT_Project.ipynb`: the full analysis (paper, data, cleaning, models, results)
- `report.md`: the written report
- `streamlit_app.py`: interactive demo app; `models/` holds the trained weights it loads

## Run the app

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first run without `models/` trains both models (about a minute) and saves them; later runs load them.

## Run the notebook

Open it in Google Colab and choose *Runtime > Run all*, or locally:

```
pip install -r requirements-notebook.txt
jupyter notebook HealthAIoT_Project.ipynb
```
