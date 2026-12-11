"""Model definitions: the paper's MLP and a simple baseline."""
import torch.nn as nn

from . import config as C


class PaperMLP(nn.Module):
    """HealthAIoT diabetes MLP (Table 5), adapted to n_in input features.

    n_in -> 128 -> BN -> LeakyReLU -> 64 -> BN -> LeakyReLU -> Dropout -> 2
    Glorot (Xavier) initialisation. The paper does not state the order of
    BatchNorm and activation; we use Linear -> BN -> LeakyReLU (common default).
    """

    def __init__(self, n_in, hidden=C.PAPER["hidden"], dropout=C.PAPER["dropout"],
                 slope=C.PAPER["leaky_slope"], n_classes=2):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_in, h1), nn.BatchNorm1d(h1), nn.LeakyReLU(slope),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.LeakyReLU(slope),
            nn.Dropout(dropout),
            nn.Linear(h2, n_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)   # Glorot
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class BaselineMLP(nn.Module):
    """Deliberately simple: one small hidden layer, no BN, no dropout."""

    def __init__(self, n_in, hidden=C.BASE["hidden"], n_classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
