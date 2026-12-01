"""
Phase C added analysis C3 (results/revision_v2/PHASE_C_PLAN.md, written before this script was run): does the optimum of Hybrid GRU-D lie inside its tuning grid
if the learning rate is extended below 3e-4? Configurations (hidden, lr) in {32, 64, 128} x {1e-4} are tuned like the others (same tuning seeds {42, 123, 7},
same early stopping and settings, selection by mean validation AUROC on the primary outcome) and compared with the 12 configurations of
TUNING_BUDGET_WIDE.md, whose stored tuning runs are reused. If a 1e-4 configuration is selected over all 15, it is refitted for the five final seeds
(scores stored as hybrid_e2e_lr4); otherwise nothing is refitted and the result is that the optimum is interior.

Reuses the training functions of p2_3_neural.py unchanged. All new outputs are named e2e_lr4 / hybrid_e2e_lr4, so nothing stored is overwritten.
The summary JSON holds tuning traces and the selection only (aggregates). Resumable: a stored tuning or final run is never recomputed.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import p2_3_neural as N  # noqa: E402

E2E_WIDE = [(h, lr) for lr in (1e-2, 3e-3, 1e-3, 3e-4) for h in (32, 64, 128)]      # as in p2_32_wide_grid.py
NEW = [(h, 1e-4) for h in (32, 64, 128)]
GRID = E2E_WIDE + NEW


def _same(a, b):
    return a[0] == b[0] and abs(a[1] - b[1]) < 1e-12


def tune_path(i, s):
    """Stored tuning run of configuration i of GRID: primary grid, wide grid or this analysis."""
    hid, lr = GRID[i]
    for oi, g in enumerate(N.GRUD_GRID):
        if _same((hid, lr), g):
            return N.run_path("e2e", oi, s, "tune")
    if i < len(E2E_WIDE):
        return N.run_path("e2e_wide", i, s, "tune")
    return N.run_path("e2e_lr4", i - len(E2E_WIDE), s, "tune")


def main():
    print("device", N.DEVICE, "started", time.strftime("%H:%M:%S"), flush=True)
    T = N.build_tensors()
    for i in range(len(E2E_WIDE), len(GRID)):
        hid, lr = GRID[i]
        for s in C.TUNE_SEEDS:
            p = tune_path(i, s)
            if os.path.exists(p):
                continue
            model, fn, hist, secs = N.train_e2e(T, hid, lr, s)
            json.dump({"hid": hid, "lr": lr, "seed": s, "val_auroc": N.val_auroc(fn, T["val"]), "epochs": len(hist), "seconds": secs}, open(p, "w"))
            print("e2e_lr4 tune", i, s, json.load(open(p)), time.strftime("%H:%M:%S"), flush=True)
            del model
            torch.cuda.empty_cache()
    traces = []
    for i, (hid, lr) in enumerate(GRID):
        runs = [json.load(open(tune_path(i, s))) for s in C.TUNE_SEEDS]
        aucs = [r["val_auroc"] for r in runs]
        traces.append({"config": [hid, lr], "new_in_this_analysis": i >= len(E2E_WIDE), "val_auroc_per_tune_seed": aucs, "val_auroc_mean": float(np.mean(aucs)),
                       "epochs_per_tune_seed": [r["epochs"] for r in runs]})
    best = max(range(len(traces)), key=lambda i: (traces[i]["val_auroc_mean"], -i))
    hid, lr = GRID[best]
    out = {"budget": "PHASE_C_PLAN.md (C3)", "grid": [list(g) for g in GRID], "tuning_trace": traces, "selected_index": best, "selected": {"hidden": hid, "lr": lr},
           "selected_is_new_lr": best >= len(E2E_WIDE), "max_epochs": N.MAX_EPOCHS, "finals": {}}
    print("selected", out["selected"], "new lr selected:", out["selected_is_new_lr"], flush=True)
    C.dump(out, "phase2", "p2_35_lr1e4_grid_tuning.json")
    if best >= len(E2E_WIDE):
        for s in C.SEEDS:
            p = N.run_path("e2e_lr4", best - len(E2E_WIDE), s, "final")
            if not os.path.exists(p):
                model, fn, hist, secs = N.train_e2e(T, hid, lr, s)
                torch.save(model.state_dict(), os.path.join(P.CKPT_DIR, f"h2_e2e_lr4_seed{s}.pt"))
                N.store_scores("hybrid_e2e_lr4", s, T, fn)
                json.dump({"hid": hid, "lr": lr, "seed": s, "val_auroc": N.val_auroc(fn, T["val"]), "epochs": len(hist), "seconds": secs}, open(p, "w"))
                print("e2e_lr4 final", s, json.load(open(p)), time.strftime("%H:%M:%S"), flush=True)
                del model
                torch.cuda.empty_cache()
            out["finals"][str(s)] = json.load(open(p))
        C.dump(out, "phase2", "p2_35_lr1e4_grid_tuning.json")
    print("finished", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
