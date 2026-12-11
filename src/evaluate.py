"""Test-set metrics and plots."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

CLASS_NAMES = ["No CVD (0)", "CVD (1)"]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for X, y in loader:
        ys.append(y.numpy())
        ps.append(model(X).argmax(1).numpy())
    return np.concatenate(ys), np.concatenate(ps)


def metrics(y_true, y_pred):
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                output_dict=True, digits=4)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "per_class": {k: rep[k] for k in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def plot_confusion(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[0],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[0].set(title=f"{title}\ncounts", xlabel="Predicted", ylabel="True")
    sns.heatmap(cm / cm.sum(1, keepdims=True), annot=True, fmt=".2%", cmap="Blues",
                ax=ax[1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[1].set(title=f"{title}\nrow-normalised (recall)", xlabel="Predicted", ylabel="True")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_curves(hist, title, path):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, hist["train_loss"], label="train"); ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].axvline(hist["best_epoch"], ls="--", c="gray", label=f"best epoch ({hist['best_epoch']})")
    ax[0].set(title=f"{title}: loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend()
    ax[1].plot(ep, hist["train_acc"], label="train"); ax[1].plot(ep, hist["val_acc"], label="validation")
    ax[1].axvline(hist["best_epoch"], ls="--", c="gray")
    ax[1].set(title=f"{title}: accuracy", xlabel="epoch", ylabel="accuracy"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
