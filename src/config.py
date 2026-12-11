"""Single source of truth for every setting used in the project.

Each paper setting is annotated with where it comes from, so students can see
exactly which values are copied from the paper, which are adapted, and which
the paper does NOT report (and therefore are our own choice).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "cardio_train.csv"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
CKPT_DIR = ROOT / "results" / "checkpoints"

TARGET = "cardio"
SEED = 42                      # fixed everywhere (split, init, shuffling)

# ---- Split: paper uses 60:12:28 (train:val:test); we keep the same ratio ----
TEST_FRAC = 0.28
VAL_FRAC = 0.12                # fraction of the *whole* dataset

# ---- Cleaning rules (OUR choice; the paper's CDC data needed none of these) ----
# Chosen from physiological plausibility BEFORE looking at any model result.
RULES = {
    "height_cm": (120, 220),
    "weight_kg": (30, 200),
    "ap_hi": (70, 250),        # systolic blood pressure
    "ap_lo": (40, 200),        # diastolic blood pressure
}

# ---- Paper model (Table 5, Section 3.4.3) ----
PAPER = dict(
    hidden=(128, 64),          # paper: 21 -> 128 -> 64 -> 2  (we have 11 inputs)
    dropout=0.24237,           # paper: on 2nd hidden layer
    lr=0.006771,               # paper: AdamW
    weight_decay=0.000031,     # paper: AdamW
    batch_size=128,            # paper: inferred from "128 x 21" input size in Table 5
    # ---- NOT reported in the paper -> our choices, must be stated in the report ----
    leaky_slope=0.01,          # PyTorch default for LeakyReLU
    max_epochs=100,
    patience=10,               # early stopping on validation accuracy
)

# ---- Simple baseline (course-level MLP) ----
BASE = dict(
    hidden=16,
    lr=1e-3,
    batch_size=128,
    max_epochs=100,
    patience=10,
)

# Paper's reported results (Section 4.5.4) on the CDC Diabetes dataset
PAPER_RESULTS = dict(accuracy=0.7830, f1=0.7719)
