"""HealthAIoT MLP demo on the Cardiovascular Disease dataset. Run: streamlit run streamlit_app.py"""
import copy
import json
import random
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data" / "cardio_train.csv"
MODEL_DIR = Path(__file__).parent / "models"
FEATURES = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
RULES = {"height": (120, 220), "weight": (30, 200), "ap_hi": (70, 250), "ap_lo": (40, 200)}
SEED, LR, WEIGHT_DECAY, DROPOUT, BATCH, EPOCHS, PATIENCE = 42, 0.006771, 0.000031, 0.24237, 128, 100, 10
NAMES = {"paper": "Paper MLP", "baseline": "Baseline"}
HELP = {"age_years": "Age (years)", "gender": "Gender (0 = female, 1 = male)", "height": "Height (cm)",
        "weight": "Weight (kg)", "ap_hi": "Systolic BP (mmHg)", "ap_lo": "Diastolic BP (mmHg)",
        "cholesterol": "Cholesterol (1-3)", "gluc": "Glucose (1-3)", "smoke": "Smoker", "alco": "Alcohol",
        "active": "Physically active"}

st.set_page_config(page_title="HealthAIoT MLP · Cardio", page_icon="🫀", layout="wide")


class PaperMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.BatchNorm1d(128), nn.LeakyReLU(),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(),
            nn.Dropout(DROPOUT), nn.Linear(64, 2))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        return self.net(x)


class BaselineMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.softmax(model(torch.from_numpy(X)), dim=1)[:, 1].numpy()


def loss_acc(model, X, y):
    p = np.clip(predict_proba(model, X), 1e-7, 1 - 1e-7)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log(1 - p)))), accuracy_score(y, p >= 0.5)


def fit(model, opt, train, val):
    loss_fn = nn.CrossEntropyLoss()
    X, y = (torch.from_numpy(a) for a in train)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, wait = -1, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(y))
        loss_sum, correct = 0.0, 0
        for i in range(0, len(y), BATCH):
            idx = perm[i:i + BATCH]
            out = model(X[idx])
            loss = loss_fn(out, y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(idx); correct += (out.argmax(1) == y[idx]).sum().item()
        val_loss, val_acc = loss_acc(model, *val)
        for k, v in zip(hist, (loss_sum / len(y), correct / len(y), val_loss, val_acc)):
            hist[k].append(v)
        if val_acc > best_acc:
            best_acc, best_state, hist["best_epoch"], wait = val_acc, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return hist


@st.cache_data
def raw_data():
    return pd.read_csv(DATA, sep=";")


@st.cache_data
def clean_data():
    d = raw_data().copy()
    d["age_years"] = d["age"] / 365.25
    d["gender"] = d["gender"] - 1
    log = [("raw", len(d))]
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "id"]); log.append(("duplicates (ignoring id)", len(d)))
    for c, (lo, hi) in RULES.items():
        d = d[d[c].between(lo, hi)]; log.append((f"{c} in [{lo}, {hi}]", len(d)))
    d = d[d.ap_hi > d.ap_lo]; log.append(("ap_hi > ap_lo", len(d)))
    log = pd.DataFrame(log, columns=["step", "rows left"])
    log["removed"] = -log["rows left"].diff().fillna(0).astype(int)
    return d.reset_index(drop=True), log


MAKERS = {"paper": (PaperMLP, lambda m: torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)),
          "baseline": (BaselineMLP, lambda m: torch.optim.Adam(m.parameters(), lr=1e-3))}
SCALER_FILE, HIST_FILE = MODEL_DIR / "scaler.joblib", MODEL_DIR / "history.json"
SAVED_FILES = [MODEL_DIR / f"{k}.pt" for k in MAKERS] + [SCALER_FILE, HIST_FILE]


@st.cache_resource(show_spinner="Loading the models (the first run trains and saves them, about a minute)...")
def train_models():
    """Load the saved models from MODEL_DIR; if any file is missing, train both models and save them."""
    clean, _ = clean_data()
    tv, te = train_test_split(clean, test_size=0.28, stratify=clean["cardio"], random_state=SEED)
    tr, va = train_test_split(tv, test_size=0.12 / 0.72, stratify=tv["cardio"], random_state=SEED)
    out = {"models": {}, "hist": {}, "p_test": {},
           "split": pd.DataFrame({"rows": [len(tr), len(va), len(te)], "cvd rate": [tr.cardio.mean(), va.cardio.mean(), te.cardio.mean()]},
                                 index=["train", "validation", "test"]).round(3)}
    if all(f.exists() for f in SAVED_FILES):
        scaler = joblib.load(SCALER_FILE)
        out["hist"] = json.loads(HIST_FILE.read_text())
        for name, (make, _) in MAKERS.items():
            model = make(len(FEATURES))
            model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", weights_only=True))
            out["models"][name] = model.eval()
        out["source"] = "loaded"
    else:
        scaler = StandardScaler().fit(tr[FEATURES])
        train = (scaler.transform(tr[FEATURES]).astype(np.float32), tr["cardio"].to_numpy().astype(np.int64))
        val = (scaler.transform(va[FEATURES]).astype(np.float32), va["cardio"].to_numpy().astype(np.int64))
        MODEL_DIR.mkdir(exist_ok=True)
        for name, (make, make_opt) in MAKERS.items():
            random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
            model = make(len(FEATURES))
            out["hist"][name] = fit(model, make_opt(model), train, val)
            out["models"][name] = model.eval()
            torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
        joblib.dump(scaler, SCALER_FILE)
        HIST_FILE.write_text(json.dumps(out["hist"]))
        out["source"] = "trained"
    out["scaler"], out["y_test"] = scaler, te["cardio"].to_numpy().astype(np.int64)
    x_test = scaler.transform(te[FEATURES]).astype(np.float32)
    out["p_test"] = {k: predict_proba(m, x_test) for k, m in out["models"].items()}
    return out


def predict_patients(rows):
    r = train_models()
    x = r["scaler"].transform(pd.DataFrame(rows, columns=FEATURES)).astype(np.float32)
    return {k: predict_proba(m, x) for k, m in r["models"].items()}


def warnings_for(p):
    w = [f"{k} = {p[k]} is outside the training range {lo}-{hi}; the prediction is unreliable."
         for k, (lo, hi) in RULES.items() if not lo <= p[k] <= hi]
    if p["ap_hi"] <= p["ap_lo"]:
        w.append("Systolic pressure must be higher than diastolic; such rows were removed from training.")
    return w


if not DATA.exists():
    st.error(f"Dataset not found: {DATA}. Put cardio_train.csv in the data folder next to this file.")
    st.stop()

R = train_models()
y_test = R["y_test"]
metrics = {k: {"accuracy": accuracy_score(y_test, p >= 0.5), "f1_macro": f1_score(y_test, p >= 0.5, average="macro"),
               "cvd_recall": ((p >= 0.5) & (y_test == 1)).sum() / (y_test == 1).sum(), "roc_auc": roc_auc_score(y_test, p)}
           for k, p in R["p_test"].items()}
params = {k: sum(p.numel() for p in m.parameters()) for k, m in R["models"].items()}

st.sidebar.title("🫀 HealthAIoT MLP")
page = st.sidebar.radio("Page", ["Overview", "Data explorer", "Try the models", "Results", "Paper vs ours"])
st.sidebar.caption("Educational demo. Not a medical device and not medical advice.")
st.sidebar.caption(f"Models {'loaded from' if R['source'] == 'loaded' else 'trained and saved to'} `{MODEL_DIR.name}/`.")
if st.sidebar.button("Retrain models", help="Delete the saved models and train them again (about a minute)."):
    for f in SAVED_FILES:
        f.unlink(missing_ok=True)
    train_models.clear()
    st.rerun()

if page == "Overview":
    st.title("Re-implementing the HealthAIoT diabetes MLP")
    st.write("A published paper trains a small neural network to predict diabetes. We rebuilt it, trained it on a "
             "**different dataset** (cardiovascular disease, 70,000 patients) and compared it with a **much simpler baseline** "
             "on exactly the same split.")
    a, b, c, d = st.columns(4)
    a.metric("Paper MLP accuracy", f"{metrics['paper']['accuracy']:.2%}")
    b.metric("Baseline accuracy", f"{metrics['baseline']['accuracy']:.2%}")
    c.metric("Paper MLP parameters", f"{params['paper']:,}")
    d.metric("Baseline parameters", f"{params['baseline']:,}")
    gap = metrics["paper"]["accuracy"] - metrics["baseline"]["accuracy"]
    st.info(f"Accuracy gap: {gap:+.2%}. A model about {params['paper'] // params['baseline']}× larger gives almost no gain, "
            "which suggests the 11 input features, not the architecture, limit accuracy. "
            "The paper's own 78.3% is on a different dataset and is not directly comparable.")
    st.subheader("Pipeline")
    st.code("raw CSV → clean → stratified split 60/12/28 → scale (train-fit) → train paper MLP + baseline "
            "→ early stopping on validation accuracy → evaluate once on test set", language="text")

elif page == "Data explorer":
    st.title("Data explorer")
    raw = raw_data()
    clean, log = clean_data()
    t1, t2, t3, t4 = st.tabs(["Preview", "Data-quality problems", "Cleaning funnel", "Distributions"])
    with t1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(raw):,}"); c2.metric("Columns", raw.shape[1]); c3.metric("CVD rate", f"{raw['cardio'].mean():.1%}")
        st.dataframe(raw.head(200), width="stretch")
        st.caption("File is semicolon-separated; age is stored in days; `id` is not a feature.")
    with t2:
        issues = {f"{c} outside {lo}-{hi}": int((~raw[c].between(lo, hi)).sum()) for c, (lo, hi) in RULES.items()}
        issues["Systolic < diastolic"] = int((raw.ap_hi < raw.ap_lo).sum())
        issues["Duplicates (ignoring id)"] = int(raw.drop(columns="id").duplicated().sum())
        st.dataframe(pd.Series(issues, name="rows affected").to_frame(), width="stretch")
        st.write("Extremes in the raw file:")
        st.dataframe(raw[["height", "weight", "ap_hi", "ap_lo"]].agg(["min", "max"]), width="stretch")
    with t3:
        st.dataframe(log, width="stretch", hide_index=True)
        st.metric("Rows kept", f"{len(clean):,}", f"{len(clean) / len(raw):.1%} of raw")
        st.dataframe(R["split"], width="stretch")
    with t4:
        col = st.selectbox("Feature", FEATURES, index=4)
        hue = st.checkbox("Split by disease status", value=True)
        d = clean[[col, "cardio"]]
        bins = np.histogram_bin_edges(d[col], bins=min(40, max(d[col].nunique(), 2)))
        ch = alt.Chart(d).mark_bar(opacity=0.75).encode(
            x=alt.X(f"{col}:Q", bin=alt.Bin(extent=[bins[0], bins[-1]], maxbins=40), title=HELP[col]),
            y=alt.Y("count()", stack=None, title="patients"),
            color=alt.Color("cardio:N", title="cardio") if hue else alt.value("#1C8C7C"))
        st.altair_chart(ch, width="stretch")
        st.write("Correlation with the target (cleaned data):")
        st.bar_chart(clean[FEATURES + ["cardio"]].corr()["cardio"].drop("cardio").sort_values())

elif page == "Try the models":
    st.title("Try the models on a patient")
    st.caption("Both models receive the same inputs and return P(cardiovascular disease). Illustration only.")
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input(HELP["age_years"], 18.0, 100.0, 54.0, 1.0)
        gender = c1.selectbox("Gender", [0, 1], format_func=lambda v: ["female", "male"][v])
        height = c1.number_input(HELP["height"], 100, 230, 165)
        weight = c2.number_input(HELP["weight"], 20.0, 250.0, 72.0)
        ap_hi = c2.number_input(HELP["ap_hi"], 40, 300, 120)
        ap_lo = c2.number_input(HELP["ap_lo"], 20, 220, 80)
        levels = ["1 normal", "2 above normal", "3 well above"]
        chol = c3.selectbox("Cholesterol", [1, 2, 3], format_func=lambda v: levels[v - 1])
        gluc = c3.selectbox("Glucose", [1, 2, 3], format_func=lambda v: levels[v - 1])
        smoke = c3.checkbox("Smoker"); alco = c3.checkbox("Drinks alcohol"); active = c3.checkbox("Physically active", value=True)
        go = st.form_submit_button("Predict", type="primary")
    patient = dict(age_years=age, gender=gender, height=height, weight=weight, ap_hi=ap_hi, ap_lo=ap_lo,
                   cholesterol=chol, gluc=gluc, smoke=int(smoke), alco=int(alco), active=int(active))
    if go:
        for w in warnings_for(patient):
            st.warning(w)
        x = np.array([[patient[f] for f in FEATURES]], dtype=float)
        p = predict_patients(x)
        a, b, c = st.columns(3)
        a.metric("Paper MLP · P(CVD)", f"{p['paper'][0]:.1%}")
        b.metric("Baseline · P(CVD)", f"{p['baseline'][0]:.1%}")
        c.metric("BMI", f"{weight / (height / 100) ** 2:.1f}")
        votes = {k: v[0] >= 0.5 for k, v in p.items()}
        if votes["paper"] == votes["baseline"]:
            st.success(f"Both models predict **{'cardiovascular disease' if votes['paper'] else 'no disease'}** (threshold 0.5).")
        else:
            st.info("The models disagree: the case lies near the decision boundary.")
        st.caption(f"Reminder: test accuracy is about {metrics['paper']['accuracy']:.0%} and about "
                   f"{1 - metrics['paper']['cvd_recall']:.0%} of true patients are predicted healthy. Do not use this for health decisions.")
        st.subheader("What-if: vary systolic blood pressure")
        grid = np.arange(90, 201, 5)
        rows = np.tile(x, (len(grid), 1))
        rows[:, FEATURES.index("ap_hi")] = grid
        rows[:, FEATURES.index("ap_lo")] = np.minimum(rows[:, FEATURES.index("ap_lo")], grid - 1)
        q = predict_patients(rows)
        st.line_chart(pd.DataFrame({"Paper MLP": q["paper"], "Baseline": q["baseline"]}, index=grid))
    else:
        st.write("Fill in the form and press **Predict**.")

elif page == "Results":
    st.title("Results (test set, evaluated once)")
    t1, t2, t3 = st.tabs(["Comparison", "Confusion matrices", "Learning curves"])
    with t1:
        table = pd.DataFrame(metrics).T.rename(index=NAMES)
        table.loc["Paper (reported, CDC Diabetes)"] = [0.783, np.nan, 0.7635, np.nan]
        st.dataframe(table.round(4), width="stretch")
        st.caption("Paper row: different dataset. Context, not a controlled comparison.")
        for k, p in R["p_test"].items():
            st.write(f"**{NAMES[k]}** per class:")
            rep = classification_report(y_test, p >= 0.5, target_names=["No CVD", "CVD"], output_dict=True)
            st.dataframe(pd.DataFrame(rep).T.round(4), width="stretch")
    with t2:
        cols = st.columns(2)
        for col, (k, p) in zip(cols, R["p_test"].items()):
            cm = confusion_matrix(y_test, p >= 0.5)
            col.subheader(NAMES[k])
            col.dataframe(pd.DataFrame(cm, index=["True: no CVD", "True: CVD"], columns=["Pred: no CVD", "Pred: CVD"]), width="stretch")
            col.write(f"Recall: no CVD {cm[0, 0] / cm[0].sum():.1%} · CVD {cm[1, 1] / cm[1].sum():.1%}")
    with t3:
        which = st.radio("Model", list(NAMES), format_func=NAMES.get, horizontal=True)
        h = R["hist"][which]
        st.write(f"Epochs run: {len(h['val_acc'])} · best epoch: {h['best_epoch']} · best validation accuracy: {max(h['val_acc']):.4f}")
        ep = list(range(1, len(h["train_loss"]) + 1))
        l, r = st.columns(2)
        l.write("Loss"); l.line_chart(pd.DataFrame({"train": h["train_loss"], "validation": h["val_loss"]}, index=ep))
        r.write("Accuracy"); r.line_chart(pd.DataFrame({"train": h["train_acc"], "validation": h["val_acc"]}, index=ep))
        st.caption("Train and validation stay close: no meaningful overfitting. Zig-zag comes from the large learning rate.")

else:
    st.title("Paper vs our implementation")
    st.write("Wang et al., *Internet of Things*, 2025, DOI 10.1016/j.iot.2025.101555. Only the diabetes-prediction MLP is re-implemented.")
    st.dataframe(pd.DataFrame([
        ["Dataset", "CDC Diabetes (253,680)", "Cardiovascular Disease (70,000)"],
        ["Input features", "21", "11"],
        ["Architecture", "21 → 128 → 64 → 2", "11 → 128 → 64 → 2"],
        ["Layers", "LeakyReLU, BatchNorm, Dropout 0.24237, Glorot", "same"],
        ["Optimizer", "AdamW, lr 0.006771, wd 0.000031", "same"],
        ["Batch size", "128", "128"],
        ["Class imbalance", "SMOTE on train", "none (classes balanced)"],
        ["Split", "60 : 12 : 28", "60 : 12 : 28, stratified, seed 42"],
        ["Epochs / patience", "not reported", f"{EPOCHS} / {PATIENCE} (our choice)"],
        ["Accuracy", "78.30% (weighted F1 0.7719)", f"{metrics['paper']['accuracy']:.2%} (macro F1 {metrics['paper']['f1_macro']:.4f})"],
    ], columns=["Item", "Paper", "This project"]), width="stretch", hide_index=True)
    st.warning("The accuracies are not directly comparable: different disease, features, class balance and test-set composition "
               "(about 86% of the paper's data is the majority class, versus 50% here).")
