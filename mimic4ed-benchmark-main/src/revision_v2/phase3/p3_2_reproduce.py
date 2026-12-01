"""
Phase 3.2 -- reproduction check before any MC-MED scoring (EXTERNAL_VALIDATION_SPEC.md, D5).

The earlier runs stored predictions but not the logistic regression and tree models; they are refitted here with the selected configurations and seeds, and the
Hybrid GRU-D (end to end, with comorbidity count) is rebuilt from its stored checkpoints. Every one is compared with the stored MIMIC test predictions within the
pre-specified tolerances:
    logistic regression : max |dp| <= 1e-6
    trees               : max |dp| <= 1e-4 and |dAUROC| <= 0.0001
    Hybrid GRU-D        : max |dp| <= 1e-5
If any tolerance is exceeded, the script records it and exits with status 2 (stop and report; nothing downstream runs).
Also records hardware and library versions. Aggregates only.
"""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import xgboost as xgb
import sklearn
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "phase2"))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import p2_2_classical as P2  # noqa: E402
import p2_3_neural as N  # noqa: E402

TOL = {"logreg_dp": 1e-6, "trees_dp": 1e-4, "trees_auroc": 1e-4, "grud_dp": 1e-5}


def cpu_name():
    try:
        out = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=20).stdout.split("\n")
        return [x.strip() for x in out if x.strip() and x.strip() != "Name"][0]
    except Exception:
        return platform.processor()


def main():
    t0 = time.time()
    sel = json.load(open(os.path.join(C.RES, "phase2", "p2_2_classical.json")))["h2"]
    df = P.load_cohort("h2", "primary")
    R = {r: P.role(df, r) for r in P.ROLES}
    X = {r: P.h2_feature_frame(R[r], timing=True) for r in P.ROLES}
    y = {r: R[r]["y"].values for r in P.ROLES}
    rec = {"tolerances": TOL, "hardware_and_versions": {
        "machine": platform.platform(), "cpu": cpu_name(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": __import__("pandas").__version__, "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__, "torch": torch.__version__, "cuda": torch.version.cuda, "device_used_for_grud": str(N.DEVICE)}, "checks": {}}
    ok = True

    # ---- logistic regression
    c = sel["logreg"]["selected"]["C"]
    m = P2.lr_model(c).fit(X["fit"], y["fit"])
    p = m.predict_proba(X["test"])[:, 1]
    sid, stored = P.load_preds("h2_logreg_test", 42)
    assert np.array_equal(sid, R["test"]["stay_id"].values)
    d = float(np.max(np.abs(p - stored)))
    rec["checks"]["logreg"] = {"C": c, "max_abs_dp": d, "auroc_refit": float(roc_auc_score(y["test"], p)), "auroc_stored": float(roc_auc_score(y["test"], stored)),
                               "pass": bool(d <= TOL["logreg_dp"])}
    ok &= rec["checks"]["logreg"]["pass"]
    print("logreg", rec["checks"]["logreg"], flush=True)

    # ---- trees, five seeds
    bx = sel["xgboost_timing"]["selected"]
    rec["checks"]["trees"] = {"config": bx, "per_seed": {}}
    for s in C.SEEDS:
        mm = P2.xgb_model(bx["max_depth"], bx["learning_rate"], s)
        mm.fit(X["fit"], y["fit"], eval_set=[(X["val"], y["val"])], verbose=False)
        p = mm.predict_proba(X["test"])[:, 1]
        sid, stored = P.load_preds("h2_xgboost_timing_test", s)
        assert np.array_equal(sid, R["test"]["stay_id"].values)
        d = float(np.max(np.abs(p - stored)))
        da = abs(float(roc_auc_score(y["test"], p)) - float(roc_auc_score(y["test"], stored)))
        r = {"max_abs_dp": d, "abs_dauroc": da, "best_iteration_refit": int(mm.best_iteration),
             "best_iteration_stored": sel["xgboost_timing"]["finals"][str(s)]["best_iteration"], "pass": bool(d <= TOL["trees_dp"] and da <= TOL["trees_auroc"])}
        rec["checks"]["trees"]["per_seed"][str(s)] = r
        ok &= r["pass"]
        print("trees seed", s, r, flush=True)

    # ---- Hybrid GRU-D end to end with count (stored checkpoints)
    e2e = json.load(open(os.path.join(P.RUN_DIR, "e2e_selected.json")))["selected"]
    T = N.build_tensors()
    assert np.array_equal(T["test"]["df"]["stay_id"].values, R["test"]["stay_id"].values)
    rec["checks"]["hybrid_e2e"] = {"config": e2e, "per_seed": {}}
    for s in C.SEEDS:
        model = N.E2E(e2e["hidden"], N.E2E_STATIC_HIDDEN, N.E2E_STATIC_DROPOUT, N.FUSION_DROPOUT).to(N.DEVICE)
        model.load_state_dict(torch.load(os.path.join(P.CKPT_DIR, f"h2_e2e_seed{s}.pt"), map_location=N.DEVICE))
        model.eval()
        fn = lambda Xx, M, D, Pm, S: torch.sigmoid(model(Xx, M, D, Pm, S))  # noqa: E731
        p = N.batched(fn, T["test"])
        sid, stored = P.load_preds("h2_hybrid_e2e_test", s)
        d = float(np.max(np.abs(p - stored)))
        r = {"max_abs_dp": d, "auroc_rebuilt": float(roc_auc_score(y["test"], p)), "auroc_stored": float(roc_auc_score(y["test"], stored)), "pass": bool(d <= TOL["grud_dp"])}
        rec["checks"]["hybrid_e2e"]["per_seed"][str(s)] = r
        ok &= r["pass"]
        print("hybrid seed", s, r, flush=True)
        del model
    rec["all_pass"] = bool(ok)
    rec["seconds"] = round(time.time() - t0, 1)
    C.dump(rec, "phase3", "p3_2_reproduction.json")
    print("ALL PASS" if ok else "TOLERANCE EXCEEDED -- STOP AND REPORT", rec["seconds"], "s")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
