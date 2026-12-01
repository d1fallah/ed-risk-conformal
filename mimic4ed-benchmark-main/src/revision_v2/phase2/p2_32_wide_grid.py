"""
Added sensitivity analysis (pre-submission critique item B5): wider tuning grids at the 2 h landmark. The grids, the reuse rule and the decision rule were
written in results/revision_v2/phase2/TUNING_BUDGET_WIDE.md before this script existed. The pre-specified results (TUNING_BUDGET.md) stay primary.
Hypothesis stated before running: the wider grid moves the AUROC of each model by less than the C1 margin (0.0033), so C1 keeps its sign; a reversal is
possible because the primary recurrent configuration sat at a grid corner.

  stage e2e        Hybrid GRU-D end to end, 12 configurations x tuning seeds {42, 123, 7} (GPU; resumable), then five final seeds
  stage classical  timing-aware XGBoost (12 configurations x tuning seeds) and logistic regression (6 values of C) (CPU), then final refits

Reuses the training functions of p2_3_neural.py and p2_2_classical.py unchanged. Configurations shared with the primary grid reuse their stored tuning
results (the code is deterministic per configuration and seed); a stored final refit is reused only if the same configuration is selected. All new
outputs are named *_wide, so nothing stored is overwritten. Scores are stored, not printed; the summary JSON holds tuning traces and selections only.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import p2_3_neural as N  # noqa: E402
import p2_2_classical as K  # noqa: E402

E2E_WIDE = [(h, lr) for lr in (1e-2, 3e-3, 1e-3, 3e-4) for h in (32, 64, 128)]
XGB_WIDE = [(d, lr) for lr in (0.03, 0.05, 0.1) for d in (3, 4, 6, 8)]
LR_WIDE = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def _same(a, b):
    return a[0] == b[0] and abs(a[1] - b[1]) < 1e-12


def _old_index(cfg, grid):
    for i, g in enumerate(grid):
        if _same(cfg, g):
            return i
    return None


def stage_e2e():
    T = N.build_tensors()
    print({r: (len(T[r]["y"]), int(T[r]["y"].sum())) for r in P.ROLES}, flush=True)
    for ci, (hid, lr) in enumerate(E2E_WIDE):
        oi = _old_index((hid, lr), N.GRUD_GRID)
        for s in C.TUNE_SEEDS:
            if oi is not None:
                assert os.path.exists(N.run_path("e2e", oi, s, "tune")), "stored primary tuning run missing -- STOP"
                continue
            p = N.run_path("e2e_wide", ci, s, "tune")
            if os.path.exists(p):
                continue
            model, fn, hist, secs = N.train_e2e(T, hid, lr, s)
            json.dump({"hid": hid, "lr": lr, "seed": s, "val_auroc": N.val_auroc(fn, T["val"]), "epochs": len(hist), "seconds": secs}, open(p, "w"))
            print("e2e_wide tune", ci, s, json.load(open(p)), time.strftime("%H:%M:%S"), flush=True)
            del model
            torch.cuda.empty_cache()
    traces = []
    for ci, (hid, lr) in enumerate(E2E_WIDE):
        oi = _old_index((hid, lr), N.GRUD_GRID)
        aucs = [json.load(open(N.run_path("e2e", oi, s, "tune") if oi is not None else N.run_path("e2e_wide", ci, s, "tune")))["val_auroc"]
                for s in C.TUNE_SEEDS]
        traces.append({"config": [hid, lr], "reused_from_primary_grid": oi is not None, "val_auroc_per_tune_seed": aucs,
                       "val_auroc_mean": float(np.mean(aucs))})
    best = max(range(len(traces)), key=lambda i: (traces[i]["val_auroc_mean"], -i))
    hid, lr = E2E_WIDE[best]
    primary = json.load(open(os.path.join(P.RUN_DIR, "e2e_selected.json")))["selected"]
    same_as_primary = _same((hid, lr), (primary["hidden"], primary["lr"]))
    on_edge = hid in (32, 128) or lr in (1e-2, 3e-4)
    finals = {}
    for s in C.SEEDS:
        if same_as_primary:
            for r in P.ROLES:
                shutil.copyfile(os.path.join(P.PRED_DIR, f"h2_hybrid_e2e_{r}_seed{s}.npz"), os.path.join(P.PRED_DIR, f"h2_hybrid_e2e_wide_{r}_seed{s}.npz"))
            finals[s] = {"reused_primary_final": True}
            continue
        p = N.run_path("e2e_wide", best, s, "final")
        if not os.path.exists(p):
            model, fn, hist, secs = N.train_e2e(T, hid, lr, s)
            torch.save(model.state_dict(), os.path.join(P.CKPT_DIR, f"h2_e2e_wide_seed{s}.pt"))
            N.store_scores("hybrid_e2e_wide", s, T, fn)
            json.dump({"hid": hid, "lr": lr, "seed": s, "val_auroc": N.val_auroc(fn, T["val"]), "epochs": len(hist), "seconds": secs}, open(p, "w"))
            print("e2e_wide final", s, json.load(open(p)), time.strftime("%H:%M:%S"), flush=True)
            del model
            torch.cuda.empty_cache()
        finals[s] = json.load(open(p))
    out = {"budget": "TUNING_BUDGET_WIDE.md", "grid": [list(g) for g in E2E_WIDE], "tuning_trace": traces, "selected_index": best,
           "selected": {"hidden": hid, "lr": lr}, "same_as_primary_selection": same_as_primary, "selected_on_grid_edge": on_edge, "finals": finals}
    C.dump(out, "phase2", "p2_32_wide_grid_e2e.json")


def stage_classical():
    old = json.load(open(os.path.join(C.RES, "phase2", "p2_2_classical.json")))["h2"]["xgboost_timing"]["tuning_trace"]
    df = P.load_cohort("h2", "primary")
    R = {r: P.role(df, r) for r in P.ROLES}
    X = {r: P.h2_feature_frame(R[r], timing=True) for r in P.ROLES}
    y = {r: R[r]["y"].values for r in P.ROLES}
    out = {"budget": "TUNING_BUDGET_WIDE.md", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    # ---- logistic regression (deterministic): all six values fitted
    trace = []
    for c in LR_WIDE:
        m = K.lr_model(c).fit(X["fit"], y["fit"])
        trace.append({"C": c, "val_auroc": float(roc_auc_score(y["val"], m.predict_proba(X["val"])[:, 1]))})
        print("logreg_wide", c, round(trace[-1]["val_auroc"], 5), flush=True)
    best = max(trace, key=lambda t: t["val_auroc"])
    m = K.lr_model(best["C"]).fit(X["fit"], y["fit"])
    for r in P.ROLES:
        P.save_preds(f"h2_logreg_wide_{r}", 42, R[r], m.predict_proba(X[r])[:, 1])
    out["logreg"] = {"grid": LR_WIDE, "tuning_trace": trace, "selected": best, "selected_on_grid_edge": best["C"] in (LR_WIDE[0], LR_WIDE[-1])}
    # ---- timing-aware XGBoost: shared configurations reuse their stored tuning trace
    trace = []
    for depth, lr in XGB_WIDE:
        prev = [t for t in old if t["max_depth"] == depth and abs(t["learning_rate"] - lr) < 1e-12]
        if prev:
            aucs, reused = prev[0]["val_auroc_per_tune_seed"], True
        else:
            aucs, reused = [], False
            for s in C.TUNE_SEEDS:
                mm = K.xgb_model(depth, lr, s)
                mm.fit(X["fit"], y["fit"], eval_set=[(X["val"], y["val"])], verbose=False)
                aucs.append(float(roc_auc_score(y["val"], mm.predict_proba(X["val"])[:, 1])))
        trace.append({"max_depth": depth, "learning_rate": lr, "reused_from_primary_grid": reused, "val_auroc_per_tune_seed": aucs,
                      "val_auroc_mean": float(np.mean(aucs))})
        print("xgboost_timing_wide", depth, lr, round(trace[-1]["val_auroc_mean"], 5), "reused" if reused else "", flush=True)
    best = max(trace, key=lambda t: t["val_auroc_mean"])      # first maximum -> listed order is the tie-break
    finals = {}
    for s in C.SEEDS:
        mm = K.xgb_model(best["max_depth"], best["learning_rate"], s)
        mm.fit(X["fit"], y["fit"], eval_set=[(X["val"], y["val"])], verbose=False)
        for r in P.ROLES:
            P.save_preds(f"h2_xgboost_timing_wide_{r}", s, R[r], mm.predict_proba(X[r])[:, 1])
        finals[s] = {"best_iteration": int(mm.best_iteration), "val_auroc": float(roc_auc_score(y["val"], mm.predict_proba(X["val"])[:, 1]))}
    out["xgboost_timing"] = {"grid": [list(g) for g in XGB_WIDE], "tuning_trace": trace,
                             "selected": {k: best[k] for k in ("max_depth", "learning_rate")},
                             "selected_on_grid_edge": best["max_depth"] in (3, 8) or best["learning_rate"] in (0.03, 0.1), "finals": finals}
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    C.dump(out, "phase2", "p2_32_wide_grid_classical.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["e2e", "classical"])
    a = ap.parse_args()
    print("stage", a.stage, "device", N.DEVICE, "started", time.strftime("%H:%M:%S"), flush=True)
    {"e2e": stage_e2e, "classical": stage_classical}[a.stage]()
    print("stage", a.stage, "finished", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
