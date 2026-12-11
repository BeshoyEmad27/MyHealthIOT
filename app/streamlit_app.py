"""Streamlit front end: explore the data, try the models, inspect results.

Run from the repository root:   streamlit run app/streamlit_app.py
(requires `python run_all.py` to have been run once, to create results/ and data/processed/)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src import data as D
from src import inference as I

st.set_page_config(page_title="HealthAIoT MLP · Cardio", page_icon="🫀", layout="wide")

# ---------------------------------------------------------------- helpers
ready = (C.CKPT_DIR / "paper_mlp.pt").exists() and (C.PROC_DIR / "scaler.json").exists()
if not ready:
    st.error("Results not found. Run `python run_all.py` from the repository root first, then reload this page.")
    st.stop()


@st.cache_data
def raw_data():
    return D.load_raw()


@st.cache_data
def clean_data():
    return D.clean(raw_data())


@st.cache_resource
def models():
    return I.load_models()


@st.cache_data
def jload(name):
    return json.load(open(C.TAB_DIR / name))


@st.cache_data
def csv(name):
    return pd.read_csv(C.TAB_DIR / name)


metrics = jload("test_metrics.json")
FEATURE_HELP = {
    "age_years": "Age (years)", "gender": "Gender (0 = female, 1 = male)", "height": "Height (cm)",
    "weight": "Weight (kg)", "ap_hi": "Systolic BP (mmHg)", "ap_lo": "Diastolic BP (mmHg)",
    "cholesterol": "Cholesterol (1 normal, 2 above, 3 well above)", "gluc": "Glucose (1-3)",
    "smoke": "Smoker", "alco": "Alcohol", "active": "Physically active",
}

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🫀 HealthAIoT MLP")
page = st.sidebar.radio("Page", ["Overview", "Data explorer", "Try the models", "Results", "Paper vs ours"])
st.sidebar.caption("Educational demo. Not a medical device and not medical advice.")

# ================================================================ Overview
if page == "Overview":
    st.title("Re-implementing the HealthAIoT diabetes MLP")
    st.write("A published paper trains a small neural network to predict diabetes. We rebuilt it, trained it on a "
             "**different dataset** (cardiovascular disease, 70,000 patients) and compared it with a **much simpler baseline** "
             "on exactly the same split.")
    a, b, c, d = st.columns(4)
    a.metric("Paper MLP accuracy", f"{metrics['paper']['accuracy']:.2%}")
    b.metric("Baseline accuracy", f"{metrics['baseline']['accuracy']:.2%}",
             f"{(metrics['baseline']['accuracy'] - metrics['paper']['accuracy']) * 100:+.2f} pt vs paper MLP")
    c.metric("Paper MLP parameters", "10,306")
    d.metric("Baseline parameters", "226")
    st.info("The two models tie. A model about 45× larger gives no measurable gain, which suggests the 11 input features, "
            "not the architecture, limit accuracy. The paper's own 78.3% is on a different dataset and is not directly comparable.")
    st.subheader("Pipeline")
    st.code("raw CSV → clean → stratified split 60/12/28 → scale (train-fit) → train paper MLP + baseline "
            "→ early stopping on validation accuracy → evaluate once on test set", language="text")
    st.write("Use the sidebar: explore the **data**, enter a patient on **Try the models**, or inspect **Results**.")

# ================================================================ Data explorer
elif page == "Data explorer":
    st.title("Data explorer")
    raw = raw_data()
    clean, log = clean_data()
    t1, t2, t3, t4 = st.tabs(["Preview", "Data-quality problems", "Cleaning funnel", "Distributions"])
    with t1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(raw):,}"); c2.metric("Columns", raw.shape[1]); c3.metric("CVD rate", f"{raw[C.TARGET].mean():.1%}")
        st.dataframe(raw.head(200), width="stretch")
        st.caption("File is semicolon-separated; age is stored in days; `id` is not a feature.")
    with t2:
        r = C.RULES
        issues = {
            "Systolic < diastolic": int((raw.ap_hi < raw.ap_lo).sum()),
            f"Systolic outside {r['ap_hi']}": int((~raw.ap_hi.between(*r['ap_hi'])).sum()),
            f"Diastolic outside {r['ap_lo']}": int((~raw.ap_lo.between(*r['ap_lo'])).sum()),
            f"Height outside {r['height_cm']} cm": int((~raw.height.between(*r['height_cm'])).sum()),
            f"Weight outside {r['weight_kg']} kg": int((~raw.weight.between(*r['weight_kg'])).sum()),
            "Duplicates (ignoring id)": int(raw.drop(columns='id').duplicated().sum()),
        }
        st.dataframe(pd.Series(issues, name="rows affected").to_frame(), width="stretch")
        st.write("Extremes in the raw file:")
        st.dataframe(raw[["height", "weight", "ap_hi", "ap_lo"]].agg(["min", "max"]), width="stretch")
    with t3:
        log = log.copy(); log["removed"] = -log["rows_remaining"].diff().fillna(0).astype(int)
        st.dataframe(log, width="stretch")
        st.metric("Rows kept", f"{len(clean):,}", f"{len(clean) / len(raw):.1%} of raw")
        st.dataframe(csv("split_sizes.csv").rename(columns={"Unnamed: 0": "split"}), width="stretch")
    with t4:
        col = st.selectbox("Feature", D.FEATURES, index=4)
        hue = st.checkbox("Split by disease status", value=True)
        d = clean[[col, C.TARGET]]
        bins = np.histogram_bin_edges(d[col], bins=min(40, max(d[col].nunique(), 2)))
        ch = alt.Chart(d).mark_bar(opacity=0.75).encode(
            x=alt.X(f"{col}:Q", bin=alt.Bin(extent=[bins[0], bins[-1]], maxbins=40), title=FEATURE_HELP[col]),
            y=alt.Y("count()", stack=None, title="patients"),
            color=alt.Color(f"{C.TARGET}:N", title="cardio") if hue else alt.value("#1C8C7C"))
        st.altair_chart(ch, width="stretch")
        corr = clean[D.FEATURES + [C.TARGET]].corr()[C.TARGET].drop(C.TARGET).sort_values()
        st.write("Correlation with the target (cleaned data):")
        st.bar_chart(corr)

# ================================================================ Try the models
elif page == "Try the models":
    st.title("Try the models on a patient")
    st.caption("Both models receive the same inputs and return P(cardiovascular disease). Illustration only.")
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input(FEATURE_HELP["age_years"], 18.0, 100.0, 54.0, 1.0)
        gender = c1.selectbox("Gender", [0, 1], format_func=lambda v: ["female", "male"][v])
        height = c1.number_input(FEATURE_HELP["height"], 100, 230, 165)
        weight = c2.number_input(FEATURE_HELP["weight"], 20.0, 250.0, 72.0)
        ap_hi = c2.number_input(FEATURE_HELP["ap_hi"], 40, 300, 120)
        ap_lo = c2.number_input(FEATURE_HELP["ap_lo"], 20, 220, 80)
        chol = c3.selectbox("Cholesterol", [1, 2, 3], format_func=lambda v: ["1 normal", "2 above normal", "3 well above"][v - 1])
        gluc = c3.selectbox("Glucose", [1, 2, 3], format_func=lambda v: ["1 normal", "2 above normal", "3 well above"][v - 1])
        smoke = c3.checkbox("Smoker"); alco = c3.checkbox("Drinks alcohol"); active = c3.checkbox("Physically active", value=True)
        go = st.form_submit_button("Predict", type="primary")
    patient = dict(age_years=age, gender=gender, height=height, weight=weight, ap_hi=ap_hi, ap_lo=ap_lo,
                   cholesterol=chol, gluc=gluc, smoke=int(smoke), alco=int(alco), active=int(active))
    if go:
        for w in I.validate(patient):
            st.warning(w)
        x = np.array([[patient[f] for f in D.FEATURES]], dtype=float)
        p = I.predict_proba(models(), x)
        a, b, c = st.columns(3)
        a.metric("Paper MLP · P(CVD)", f"{p['paper'][0]:.1%}")
        b.metric("Baseline · P(CVD)", f"{p['baseline'][0]:.1%}")
        c.metric("BMI", f"{weight / (height / 100) ** 2:.1f}")
        votes = {k: v[0] >= 0.5 for k, v in p.items()}
        if votes["paper"] == votes["baseline"]:
            st.success(f"Both models predict **{'cardiovascular disease' if votes['paper'] else 'no disease'}** (threshold 0.5).")
        else:
            st.info("The models disagree: the case lies near the decision boundary.")
        st.caption(f"Reminder: the test accuracy of both models is about {metrics['paper']['accuracy']:.0%}; "
                   "about 3 in 10 true patients are predicted healthy. Do not use this for health decisions.")
        st.subheader("What-if: vary systolic blood pressure")
        grid = np.arange(90, 201, 5)
        rows = np.tile(x, (len(grid), 1)); rows[:, D.FEATURES.index("ap_hi")] = grid
        rows[:, D.FEATURES.index("ap_lo")] = np.minimum(rows[:, D.FEATURES.index("ap_lo")], grid - 1)
        q = I.predict_proba(models(), rows)
        st.line_chart(pd.DataFrame({"Paper MLP": q["paper"], "Baseline": q["baseline"]}, index=grid))
    else:
        st.write("Fill in the form and press **Predict**.")

# ================================================================ Results
elif page == "Results":
    st.title("Results (test set, evaluated once)")
    t1, t2, t3, t4 = st.tabs(["Comparison", "Confusion matrices", "Learning curves", "Seed stability"])
    with t1:
        st.dataframe(csv("comparison.csv").round(4), width="stretch")
        st.caption("Paper row: different dataset, F1 averaging not stated. Context, not a controlled comparison.")
        st.dataframe(csv("per_class.csv").round(4), width="stretch")
    with t2:
        c1, c2 = st.columns(2)
        for col, name, title in ((c1, "paper", "Paper MLP"), (c2, "baseline", "Baseline")):
            cm = np.array(metrics[name]["confusion_matrix"])
            df = pd.DataFrame(cm, index=["True: no CVD", "True: CVD"], columns=["Pred: no CVD", "Pred: CVD"])
            col.subheader(title); col.dataframe(df, width="stretch")
            col.write(f"Recall: no CVD {cm[0, 0] / cm[0].sum():.1%} · CVD {cm[1, 1] / cm[1].sum():.1%}")
            col.image(str(C.FIG_DIR / f"cm_{name}.png"))
    with t3:
        which = st.radio("Model", ["paper", "baseline"], horizontal=True)
        h = jload(f"history_{which}.json")
        st.write(f"Epochs run: {h['epochs_run']} · best epoch: {h['best_epoch']} · best validation accuracy: {h['best_val_acc']:.4f}")
        ep = list(range(1, len(h["train_loss"]) + 1))
        l, r = st.columns(2)
        l.write("Loss"); l.line_chart(pd.DataFrame({"train": h["train_loss"], "validation": h["val_loss"]}, index=ep))
        r.write("Accuracy"); r.line_chart(pd.DataFrame({"train": h["train_acc"], "validation": h["val_acc"]}, index=ep))
        st.caption("Train and validation stay close: no meaningful overfitting. Zig-zag comes from the large learning rate.")
    with t4:
        p = C.TAB_DIR / "seed_stability.csv"
        if p.exists():
            sd = pd.read_csv(p); st.dataframe(sd.round(4), width="stretch")
            st.dataframe(sd.groupby("model")[["test_acc", "test_f1_macro"]].agg(["mean", "std"]).round(4), width="stretch")
        else:
            st.info("Run `python run_all.py --seeds` to create this table.")

# ================================================================ Paper vs ours
else:
    st.title("Paper vs our implementation")
    st.write("Wang et al., *Internet of Things*, 2025, DOI 10.1016/j.iot.2025.101555. Only the diabetes-prediction MLP is re-implemented.")
    st.dataframe(pd.DataFrame([
        ["Dataset", "CDC Diabetes (253,680)", "Cardiovascular Disease (70,000)"],
        ["Input features", "21", "11"],
        ["Architecture", "21 → 128 → 64 → 2", "11 → 128 → 64 → 2"],
        ["Layers", "LeakyReLU, BatchNorm, Dropout 0.24237, Glorot", "same"],
        ["Optimizer", "AdamW, lr 0.006771, wd 0.000031", "same"],
        ["Batch size", "128 (inferred)", "128"],
        ["Class imbalance", "SMOTE on train", "none (classes balanced)"],
        ["Split", "60 : 12 : 28", "60 : 12 : 28, stratified, seed 42"],
        ["Epochs / patience / slope", "not reported", "100 / 10 / 0.01 (our choice)"],
        ["Reported accuracy", "78.30% (F1 0.7719)", f"{metrics['paper']['accuracy']:.2%} (macro F1 {metrics['paper']['f1_macro']:.4f})"],
    ], columns=["Item", "Paper", "This project"]), width="stretch", hide_index=True)
    st.warning("The accuracies are not directly comparable: different disease, features, class balance and test-set composition "
               "(about 84% of the paper's test set is the majority class, versus 50% here).")
