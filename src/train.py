"""Training loop with early stopping on validation accuracy (paper Algorithm 2)."""
import copy
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate_loader(model, loader, criterion):
    """Returns (mean loss, accuracy) in eval mode (BN uses running stats, no dropout)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in loader:
        out = model(X)
        total_loss += criterion(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def fit(model, loaders, optimizer, max_epochs, patience):
    """Train with early stopping on VALIDATION accuracy. Test set is never touched.

    Logs train/val loss and accuracy every epoch (all four measured in eval mode
    so train and val curves are directly comparable). Restores the best weights.
    """
    criterion = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_state, best_epoch, bad = -1.0, None, 0, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for X, y in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        tl, ta = evaluate_loader(model, loaders["train"], criterion)
        vl, va = evaluate_loader(model, loaders["val"], criterion)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)

        if va > best_acc:
            best_acc, best_epoch, bad = va, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    hist["epochs_run"] = epoch
    hist["best_val_acc"] = best_acc
    return hist
