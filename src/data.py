"""Loading, cleaning, splitting, scaling and batching the cardio dataset."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from . import config as C

FEATURES = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"]


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """The file is semicolon-separated. Age is stored in DAYS."""
    return pd.read_csv(path, sep=";")


def clean(df: pd.DataFrame):
    """Rule-based cleaning. Returns (clean_df, log).

    Rule-based filters use fixed physiological limits, not statistics of the
    data, so doing this BEFORE the split does not leak information.
    """
    log = []

    def step(name, d):
        log.append({"step": name, "rows_remaining": len(d)})

    d = df.copy()
    step("raw", d)

    d["age_years"] = d["age"] / 365.25          # days -> years
    d["gender"] = d["gender"] - 1               # {1,2} -> {0,1}
    d = d.drop(columns=["age"])

    d = d.drop_duplicates(subset=[c for c in d.columns if c != "id"])
    step("drop duplicates (ignoring id)", d)

    lo, hi = C.RULES["height_cm"]
    d = d[d["height"].between(lo, hi)]
    step(f"height in [{lo},{hi}] cm", d)

    lo, hi = C.RULES["weight_kg"]
    d = d[d["weight"].between(lo, hi)]
    step(f"weight in [{lo},{hi}] kg", d)

    lo, hi = C.RULES["ap_hi"]
    d = d[d["ap_hi"].between(lo, hi)]
    step(f"ap_hi in [{lo},{hi}]", d)

    lo, hi = C.RULES["ap_lo"]
    d = d[d["ap_lo"].between(lo, hi)]
    step(f"ap_lo in [{lo},{hi}]", d)

    d = d[d["ap_hi"] > d["ap_lo"]]
    step("ap_hi > ap_lo", d)

    return d.reset_index(drop=True), pd.DataFrame(log)


def make_splits(d: pd.DataFrame, seed: int = C.SEED):
    """Stratified 60/12/28 split. Returns dict of DataFrames."""
    train_val, test = train_test_split(
        d, test_size=C.TEST_FRAC, stratify=d[C.TARGET], random_state=seed)
    val_rel = C.VAL_FRAC / (1 - C.TEST_FRAC)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val[C.TARGET], random_state=seed)
    return {"train": train, "val": val, "test": test}


def scale(splits: dict):
    """Fit StandardScaler on TRAIN only, apply to all. Returns arrays + scaler."""
    scaler = StandardScaler().fit(splits["train"][FEATURES])
    out = {}
    for k, df in splits.items():
        out[k] = (scaler.transform(df[FEATURES]).astype(np.float32),
                  df[C.TARGET].to_numpy().astype(np.int64))
    return out, scaler


def make_loaders(arrays: dict, batch_size: int, seed: int = C.SEED):
    """Only the training loader shuffles (with a seeded generator)."""
    g = torch.Generator().manual_seed(seed)
    loaders = {}
    for k, (X, y) in arrays.items():
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loaders[k] = DataLoader(ds, batch_size=batch_size,
                                shuffle=(k == "train"),
                                generator=g if k == "train" else None)
    return loaders


def save_scaler(scaler, path=C.PROC_DIR / "scaler.json"):
    """Persist the train-fitted scaler so the app can scale a single new patient."""
    import json
    json.dump({"features": FEATURES, "mean": scaler.mean_.tolist(),
               "scale": scaler.scale_.tolist()}, open(path, "w"), indent=2)


def load_scaler(path=C.PROC_DIR / "scaler.json"):
    import json
    return json.load(open(path))
