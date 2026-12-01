"""
Phase 3.3 -- fit the MIMIC models without the comorbidity count and score every MIMIC stay and every MC-MED visit (D2, D5, D6).
No MC-MED row is used for fitting, tuning, selection, scaling or thresholds. Selected configurations of the earlier analyses are reused; nothing is tuned.

Models (static inputs: age, sex, triage acuity):
  lr_t / xgb_t     logistic regression / trees with aggregate + timing features, primary-outcome label (selected configs of p2_2_classical)
  lr_nt / xgb_nt   the same without timing features (the existing variant of p2_26: its own selected configs), primary-outcome label
  hy               Hybrid GRU-D end to end, hidden 64, lr 0.003 (selected in p2_3_neural), primary-outcome label, five seeds
  lr_t_H / xgb_t_H the lr_t / xgb_t configurations refitted on MIMIC training with label H (sensitivity analysis, D6)
Predictions go to data/revision_v2/phase3/preds_nc/<model>_seed<s>.npz (m_sid, m: every MIMIC cohort row; x_sid, x: every MC-MED union-cohort row). Resumable.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
C, P, P2 = K.C, K.P, K.P2

SEEDS = C.SEEDS


def out_path(name, seed):
    return os.path.join(K.PRED_NC, f"{name}_seed{seed}.npz")


def save(name, seed, m_sid, m, x_sid, x):
    np.savez_compressed(out_path(name, seed), m_sid=m_sid, m=np.asarray(m, float), x_sid=x_sid, x=np.asarray(x, float))


def main():
    t0 = time.time()
    cfg = json.load(open(os.path.join(C.RES, "phase2", "p2_2_classical.json")))["h2"]
    nt = json.load(open(os.path.join(C.RES, "phase2", "p2_26_dedup_and_ablation_classical.json")))["variants"]["nt"]
    e2e = json.load(open(os.path.join(P.RUN_DIR, "e2e_selected.json")))["selected"]
    conf = {"lr_t": cfg["logreg"]["selected"]["C"], "xgb_t": cfg["xgboost_timing"]["selected"],
            "lr_nt": nt["logreg_selected"]["C"], "xgb_nt": nt["xgboost_selected"], "hy": e2e}
    print("configs", conf, flush=True)

    mdf = K.mimic_cohort()
    mv, mo, mp, md, mth = K.mimic_arrays(mdf)
    xdf, (xv, xo, xp, xd, xth) = K.mcmed_cohort()
    role = mdf["split_role"].values
    ymain = mdf["y"].values.astype(int)
    yH = mdf["H_T"].values.astype(int)
    hel = mdf["elig_primary_H"].values.astype(bool)

    def split_rows(label):
        if label == "primary":
            return {r: np.where(role == r)[0] for r in ("fit", "val")}
        return {r: np.where((role == r) & hel)[0] for r in ("fit", "val")}

    feats = {}
    for timing in (True, False):
        feats[timing] = (K.feature_frame(mv, mo, mp, mth, mdf["age"], mdf["sex"], mdf["triage_acuity"], timing),
                         K.feature_frame(xv, xo, xp, xth, xdf["age"], xdf["sex"], xdf["triage_acuity"], timing))
    print("features", {t: (f[0].shape, f[1].shape) for t, f in feats.items()}, flush=True)

    def classical(name, kind, timing, label):
        XM, XX = feats[timing]
        rows = split_rows(label)
        yy = ymain if label == "primary" else yH
        fit, val = rows["fit"], rows["val"]
        if kind == "lr":
            C_ = conf["lr_t" if timing else "lr_nt"]
            if os.path.exists(out_path(name, 42)):
                return
            m = P2.lr_model(C_).fit(XM.iloc[fit], yy[fit])
            save(name, 42, mdf["stay_id"].values, m.predict_proba(XM)[:, 1], xdf["stay_id"].values, m.predict_proba(XX)[:, 1])
            print(name, "done val AUROC", round(float(roc_auc_score(yy[val], m.predict_proba(XM.iloc[val])[:, 1])), 4), flush=True)
        else:
            g = conf["xgb_t" if timing else "xgb_nt"]
            for s in SEEDS:
                if os.path.exists(out_path(name, s)):
                    continue
                mm = P2.xgb_model(g["max_depth"], g["learning_rate"], s)
                mm.fit(XM.iloc[fit], yy[fit], eval_set=[(XM.iloc[val], yy[val])], verbose=False)
                save(name, s, mdf["stay_id"].values, mm.predict_proba(XM)[:, 1], xdf["stay_id"].values, mm.predict_proba(XX)[:, 1])
                print(name, s, "done best_iter", int(mm.best_iteration), "val AUROC", round(float(roc_auc_score(yy[val], mm.predict_proba(XM.iloc[val])[:, 1])), 4), flush=True)

    classical("lr_t", "lr", True, "primary")
    classical("xgb_t", "xgb", True, "primary")
    classical("lr_nt", "lr", False, "primary")
    classical("xgb_nt", "xgb", False, "primary")
    classical("lr_t_H", "lr", True, "H")
    classical("xgb_t_H", "xgb", True, "H")

    # ---- Hybrid GRU-D without count
    rows = split_rows("primary")
    SM = K.static_scaled(mdf["age"].values, mdf["sex"].values, mdf["triage_acuity"].values)
    SX = K.static_scaled(xdf["age"].values, xdf["sex"].values, xdf["triage_acuity"].values)
    Tfit = K.seq_tensors(mv[rows["fit"]], mo[rows["fit"]], mp[rows["fit"]], md[rows["fit"]], SM[rows["fit"]], ymain[rows["fit"]])
    Tval = K.seq_tensors(mv[rows["val"]], mo[rows["val"]], mp[rows["val"]], md[rows["val"]], SM[rows["val"]], ymain[rows["val"]])
    for s in SEEDS:
        if os.path.exists(out_path("hy", s)):
            continue
        model, epochs = K.train_e2e3(Tfit, Tval, e2e["hidden"], e2e["lr"], s)
        va = float(roc_auc_score(Tval["y"], K.score_e2e3(model, Tval)))
        pm = np.concatenate([K.score_e2e3(model, K.seq_tensors(mv[i:i + 20000], mo[i:i + 20000], mp[i:i + 20000], md[i:i + 20000], SM[i:i + 20000]))
                             for i in range(0, len(mdf), 20000)])
        px = np.concatenate([K.score_e2e3(model, K.seq_tensors(xv[i:i + 20000], xo[i:i + 20000], xp[i:i + 20000], xd[i:i + 20000], SX[i:i + 20000]))
                             for i in range(0, len(xdf), 20000)])
        save("hy", s, mdf["stay_id"].values, pm, xdf["stay_id"].values, px)
        print("hy", s, "epochs", epochs, "val AUROC", round(va, 4), flush=True)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
