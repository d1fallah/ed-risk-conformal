"""
Phase C added analysis C2 (results/revision_v2/PHASE_C_PLAN.md, written before this script was run): Hybrid GRU-D refitted on the external outcome H (direct
ED-to-ICU admission in (L, L+24 h]), as p3_3_fit_score.py did for the logistic regression and the trees (lr_t_H, xgb_t_H). Same configuration as the primary
model (hidden 64, lr 0.003 from e2e_selected.json), the same five seeds, same early stopping, no comorbidity count, nothing tuned; the fit and validation rows
are the stays eligible for H. No MC-MED row is used for fitting, tuning, selection or scaling. Scores go to the preds_nc folder as hy_H_seed<s>.npz (resumable).

Stage 2 scores the refit against the frozen primary-label model (hy) on the MIMIC-IV-ED test period and on MC-MED, outcome H, with the patient-cluster bootstrap of
p3_4_metrics.py (same functions, same resamples), and writes results/revision_v2/phase3/p3_8_hy_refit_H.json (aggregates only).
Usage: python p3_8_hy_refit_H.py [fit|metrics|all]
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
import p3_4_metrics as M  # noqa: E402
import p3_3_fit_score as F  # noqa: E402
C, P = K.C, K.P

SEEDS = C.SEEDS


def fit():
    t0 = time.time()
    e2e = json.load(open(os.path.join(P.RUN_DIR, "e2e_selected.json")))["selected"]
    print("configuration (the primary one)", e2e, flush=True)
    mdf = K.mimic_cohort()
    mv, mo, mp, md, mth = K.mimic_arrays(mdf)
    xdf, (xv, xo, xp, xd, xth) = K.mcmed_cohort()
    role = mdf["split_role"].values
    yH = mdf["H_T"].values.astype(int)
    hel = mdf["elig_primary_H"].values.astype(bool)
    rows = {r: np.where((role == r) & hel)[0] for r in ("fit", "val")}
    SM = K.static_scaled(mdf["age"].values, mdf["sex"].values, mdf["triage_acuity"].values)
    SX = K.static_scaled(xdf["age"].values, xdf["sex"].values, xdf["triage_acuity"].values)
    Tfit = K.seq_tensors(mv[rows["fit"]], mo[rows["fit"]], mp[rows["fit"]], md[rows["fit"]], SM[rows["fit"]], yH[rows["fit"]])
    Tval = K.seq_tensors(mv[rows["val"]], mo[rows["val"]], mp[rows["val"]], md[rows["val"]], SM[rows["val"]], yH[rows["val"]])
    print("fit rows", len(rows["fit"]), "events", int(yH[rows["fit"]].sum()), "val rows", len(rows["val"]), "events", int(yH[rows["val"]].sum()), flush=True)
    for s in SEEDS:
        if os.path.exists(F.out_path("hy_H", s)):
            continue
        model, epochs = K.train_e2e3(Tfit, Tval, e2e["hidden"], e2e["lr"], s)
        va = float(roc_auc_score(Tval["y"], K.score_e2e3(model, Tval)))
        pm = np.concatenate([K.score_e2e3(model, K.seq_tensors(mv[i:i + 20000], mo[i:i + 20000], mp[i:i + 20000], md[i:i + 20000], SM[i:i + 20000]))
                             for i in range(0, len(mdf), 20000)])
        px = np.concatenate([K.score_e2e3(model, K.seq_tensors(xv[i:i + 20000], xo[i:i + 20000], xp[i:i + 20000], xd[i:i + 20000], SX[i:i + 20000]))
                             for i in range(0, len(xdf), 20000)])
        F.save("hy_H", s, mdf["stay_id"].values, pm, xdf["stay_id"].values, px)
        print("hy_H", s, "epochs", epochs, "val AUROC", round(va, 4), time.strftime("%H:%M:%S"), flush=True)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("fit done", round((time.time() - t0) / 60, 1), "min", flush=True)


def metrics():
    mdf = K.mimic_cohort()
    xdf, _arr = K.mcmed_cohort()
    models = [("hy", SEEDS, "Hybrid GRU-D, primary-label fit"), ("hy_H", SEEDS, "Hybrid GRU-D refit on H")]
    m_scores, x_scores = {}, {}
    for name, seeds, _l in models:
        for s in seeds:
            msid, m, xsid, x = M.load_nc(name, s)
            assert np.array_equal(msid, mdf["stay_id"].values) and np.array_equal(xsid, xdf["stay_id"].values)
            m_scores[(name, s)], x_scores[(name, s)] = m, x
    te_mask = (mdf["split_role"] == "test").values
    mrow = te_mask & mdf["elig_primary_H"].values.astype(bool)
    xrow = xdf["elig_primary"].values.astype(bool)
    yM = mdf.loc[mrow, "H_T"].values.astype(int)
    yX = xdf.loc[xrow, "H"].values.astype(int)
    ms = {k: v[mrow] for k, v in m_scores.items()}
    xs = {k: v[xrow] for k, v in x_scores.items()}
    evM = M.evaluate_site(yM, mdf.loc[mrow, "subject_id"].values, ms, {m for m, _s, _l in models})
    evX = M.evaluate_site(yX, xdf.loc[xrow, "MRN"].values, xs, {m for m, _s, _l in models})
    res = {"bootstrap_resamples": M.B, "mimic_test": {"n": int(mrow.sum()), "positives": int(yM.sum())}, "mcmed": {"n": int(xrow.sum()), "positives": int(yX.sum())},
           "models": {"mimic_test": M.summarize(evM, models), "mcmed": M.summarize(evX, models)}, "refit_minus_primary_label": {}, "transfer": {}}
    for site, ev in (("mimic_test", evM), ("mcmed", evX)):
        da_, pa = M.seed_mean_draws(ev, "hy_H", SEEDS)
        db_, pb = M.seed_mean_draws(ev, "hy", SEEDS)
        res["refit_minus_primary_label"][site] = {"delta_auroc": pa - pb, "ci95": C.pct_ci(da_ - db_)}
    for m, seeds, label in models:
        dM, pM = M.seed_mean_draws(evM, m, seeds)
        dX, pX = M.seed_mean_draws(evX, m, seeds)
        res["transfer"][m] = {"label": label, "auroc_mcmed_minus_mimic": pX - pM, "ci95": C.pct_ci(dX - dM), "note": "independent bootstraps; descriptive"}
    res["change_in_site_difference_refit_minus_primary_label"] = res["transfer"]["hy_H"]["auroc_mcmed_minus_mimic"] - res["transfer"]["hy"]["auroc_mcmed_minus_mimic"]
    C.dump(res, "phase3", "p3_8_hy_refit_H.json")
    print({s: {k: round(v["delta_auroc"], 4) for k, v in [(s, res["refit_minus_primary_label"][s])]} for s in res["refit_minus_primary_label"]},
          "site-difference change", round(res["change_in_site_difference_refit_minus_primary_label"], 4), flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("fit", "all"):
        fit()
    if which in ("metrics", "all"):
        metrics()
