"""End-to-end pipeline (same logic as notebooks 02-05).

    python run_all.py            # main run, seed 42
    python run_all.py --seeds    # + supplementary 3-seed stability check
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from src import config as C
from src import data as D
from src import evaluate as E
from src import models as M
from src.experiments import train_baseline, train_paper


def main(run_seeds):
    for d in (C.PROC_DIR, C.FIG_DIR, C.TAB_DIR, C.CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1-2. load + clean
    raw = D.load_raw()
    clean, log = D.clean(raw)
    log.to_csv(C.TAB_DIR / "cleaning_log.csv", index=False)
    print(log.to_string(index=False))

    # 3. split (stratified 60/12/28) and save ids so every model uses the same rows
    splits = D.make_splits(clean, C.SEED)
    np.savez(C.PROC_DIR / "split_ids.npz",
             **{k: v["id"].to_numpy() for k, v in splits.items()})
    sizes = pd.DataFrame({k: {"rows": len(v), "pct": len(v) / len(clean),
                              "cvd_rate": v[C.TARGET].mean()} for k, v in splits.items()}).T
    sizes.to_csv(C.TAB_DIR / "split_sizes.csv")
    print(sizes)

    # 4. scale (fit on train only) + loaders
    arrays, scaler = D.scale(splits)
    D.save_scaler(scaler)
    np.savez(C.PROC_DIR / "arrays.npz",
             **{f"X_{k}": v[0] for k, v in arrays.items()},
             **{f"y_{k}": v[1] for k, v in arrays.items()})
    n_in = arrays["train"][0].shape[1]
    loaders_p = D.make_loaders(arrays, C.PAPER["batch_size"], C.SEED)
    loaders_b = D.make_loaders(arrays, C.BASE["batch_size"], C.SEED)

    # 5-6. train both models
    t0 = time.time()
    paper, hp = train_paper(loaders_p, n_in, C.SEED)
    base, hb = train_baseline(loaders_b, n_in, C.SEED)
    print(f"trained both in {time.time()-t0:.0f}s | paper best epoch {hp['best_epoch']}, "
          f"baseline best epoch {hb['best_epoch']}")
    torch.save(paper.state_dict(), C.CKPT_DIR / "paper_mlp.pt")
    torch.save(base.state_dict(), C.CKPT_DIR / "baseline_mlp.pt")
    E.save_json(hp, C.TAB_DIR / "history_paper.json")
    E.save_json(hb, C.TAB_DIR / "history_baseline.json")

    # 7. FINAL evaluation: test set used exactly once per model
    res = {}
    for name, model, loader in (("paper", paper, loaders_p["test"]),
                                ("baseline", base, loaders_b["test"])):
        yt, yp = E.predict(model, loader)
        res[name] = E.metrics(yt, yp)
    E.save_json(res, C.TAB_DIR / "test_metrics.json")
    E.plot_curves(hp, "Paper MLP", C.FIG_DIR / "curves_paper.png")
    E.plot_curves(hb, "Baseline MLP", C.FIG_DIR / "curves_baseline.png")
    E.plot_confusion(res["paper"]["confusion_matrix"], "Paper MLP (test)", C.FIG_DIR / "cm_paper.png")
    E.plot_confusion(res["baseline"]["confusion_matrix"], "Baseline MLP (test)", C.FIG_DIR / "cm_baseline.png")

    # 8. comparison tables
    def row(name, ds, m):
        pc = m["per_class"]
        return {"Model": name, "Dataset": ds, "Accuracy": m["accuracy"],
                "Macro precision": np.mean([pc[c]["precision"] for c in E.CLASS_NAMES]),
                "Macro recall": np.mean([pc[c]["recall"] for c in E.CLASS_NAMES]),
                "Macro F1": m["f1_macro"], "Weighted F1": m["f1_weighted"]}
    table = pd.DataFrame([
        {"Model": "Paper's reported model", "Dataset": "CDC Diabetes (253,680)",
         "Accuracy": C.PAPER_RESULTS["accuracy"], "Macro precision": np.nan,
         "Macro recall": np.nan, "Macro F1": np.nan, "Weighted F1": np.nan},
        row("Our implementation of paper MLP", "Cardio (cleaned)", res["paper"]),
        row("Our baseline (1x16 MLP)", "Cardio (cleaned)", res["baseline"]),
    ])
    table.to_csv(C.TAB_DIR / "comparison.csv", index=False)
    perclass = pd.DataFrame([
        {"Model": n, "Class": c, **{k: res[n]["per_class"][c][k]
                                    for k in ("precision", "recall", "f1-score", "support")}}
        for n in res for c in E.CLASS_NAMES])
    perclass.to_csv(C.TAB_DIR / "per_class.csv", index=False)
    print(table.round(4).to_string(index=False)); print(perclass.round(4).to_string(index=False))

    # 9. supplementary: model-seed stability (split fixed). Not used for any decision.
    if run_seeds:
        rows = []
        for s in (42, 43, 44):
            lp = D.make_loaders(arrays, C.PAPER["batch_size"], s)
            lb = D.make_loaders(arrays, C.BASE["batch_size"], s)
            for name, fn, ld in (("paper", train_paper, lp), ("baseline", train_baseline, lb)):
                m, h = fn(ld, n_in, s)
                yt, yp = E.predict(m, ld["test"])
                mt = E.metrics(yt, yp)
                rows.append({"seed": s, "model": name, "best_epoch": h["best_epoch"],
                             "test_acc": mt["accuracy"], "test_f1_macro": mt["f1_macro"]})
        sd = pd.DataFrame(rows)
        sd.to_csv(C.TAB_DIR / "seed_stability.csv", index=False)
        print(sd.groupby("model")[["test_acc", "test_f1_macro"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true")
    main(ap.parse_args().seeds)
