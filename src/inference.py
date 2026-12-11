"""Single-patient inference used by the Streamlit app (and testable on its own)."""
import numpy as np
import torch

from . import config as C
from . import data as D
from . import models as M

FEATURES = D.FEATURES


def load_models():
    """Load both trained models in eval mode (BatchNorm uses running stats, no dropout)."""
    paper = M.PaperMLP(len(FEATURES)); paper.load_state_dict(torch.load(C.CKPT_DIR / "paper_mlp.pt"))
    base = M.BaselineMLP(len(FEATURES)); base.load_state_dict(torch.load(C.CKPT_DIR / "baseline_mlp.pt"))
    return {"paper": paper.eval(), "baseline": base.eval()}


def scale_rows(rows: np.ndarray) -> torch.Tensor:
    """Apply the TRAIN-fitted scaler saved during preprocessing."""
    s = D.load_scaler()
    return torch.tensor((rows - np.array(s["mean"])) / np.array(s["scale"]), dtype=torch.float32)


@torch.no_grad()
def predict_proba(models: dict, rows: np.ndarray) -> dict:
    """rows: (n, 11) raw feature values in FEATURES order -> {model: P(CVD) array}."""
    x = scale_rows(np.atleast_2d(rows).astype(np.float64))
    return {k: torch.softmax(m(x), dim=1)[:, 1].numpy() for k, m in models.items()}


def validate(p: dict) -> list:
    """Warnings if an input lies outside the ranges the models were trained on."""
    w = []
    for key, name in (("height", "height_cm"), ("weight", "weight_kg"), ("ap_hi", "ap_hi"), ("ap_lo", "ap_lo")):
        lo, hi = C.RULES[name]
        if not lo <= p[key] <= hi:
            w.append(f"{key} = {p[key]} is outside the training range {lo}-{hi}; the prediction is unreliable.")
    if p["ap_hi"] <= p["ap_lo"]:
        w.append("Systolic pressure must be higher than diastolic; such rows were removed from training.")
    return w
