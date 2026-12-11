"""The two experiments: paper MLP and baseline. One function each."""
import torch

from . import config as C
from . import models as M
from . import train as T


def train_paper(loaders, n_in, seed=C.SEED):
    T.set_seed(seed)
    model = M.PaperMLP(n_in)
    opt = torch.optim.AdamW(model.parameters(), lr=C.PAPER["lr"],
                            weight_decay=C.PAPER["weight_decay"])
    return model, T.fit(model, loaders, opt, C.PAPER["max_epochs"], C.PAPER["patience"])


def train_baseline(loaders, n_in, seed=C.SEED):
    T.set_seed(seed)
    model = M.BaselineMLP(n_in)
    opt = torch.optim.Adam(model.parameters(), lr=C.BASE["lr"])
    return model, T.fit(model, loaders, opt, C.BASE["max_epochs"], C.BASE["patience"])
