"""
Phase 3.10 -- intercept recalibration of the MC-MED overprediction (R5_RECALIBRATION_ADDENDUM.md; added analysis, P2-94).

Stored no-count scores for outcome H are shifted on the logit scale by an offset fitted on the patient-level 20% calibration part (slope fixed at 1) and
evaluated on the other 80%, before and after. The split of seed s is paired with training seed s (logistic regression: seed 42). The MIMIC-IV-ED test period
is the reference, before recalibration only. Nothing is refitted. Aggregates only; no row is printed or stored.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
from p3_4_metrics import logit_fit  # noqa: E402
C = K.C

MODELS = [("lr_t", [42], "Logistic regression"), ("xgb_t", C.SEEDS, "Trees (timing-aware)"), ("hy", C.SEEDS, "Hybrid GRU-D")]
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_offset(lg, y, iters=50):
    """Maximum-likelihood offset a in logit(p_recal) = lg + a (Newton; slope fixed at 1)."""
    a = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(lg + a)))
        g = (y - p).sum()
        h = (p * (1 - p)).sum()
        step = g / h
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def block(p, y):
    """Mean predicted risk, observed rate, O/E, calibration slope and intercept, AUROC, counts."""
    y = np.asarray(y, int)
    slope, icpt = logit_fit(y.astype(float), logit(p), np.ones(len(y)))
    mean_p, obs = float(np.mean(p)), float(y.mean())
    return {"n": int(len(y)), "positives": int(y.sum()), "mean_predicted": mean_p, "observed": obs, "o_over_e": obs / mean_p,
            "slope": slope, "intercept": icpt, "auroc": float(C.Scorer(y, p).auroc())}


def summarize(per_seed):
    out = {}
    for k in per_seed[0]:
        v = np.array([r[k] for r in per_seed], float)
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}
    return out


def main():
    mdf = K.mimic_cohort()
    xdf, _arr = K.mcmed_cohort()
    xrow = xdf["elig_primary"].values.astype(bool)
    x = xdf[xrow].reset_index(drop=True)
    y_x = x["H"].values.astype(int)
    mrow = np.where((mdf["split_role"] == "test").values & mdf["elig_primary_H"].values.astype(bool))[0]
    y_m = mdf["H_T"].values[mrow].astype(int)
    res = {"method": "logit offset fitted on the 20% calibration part, slope fixed at 1; evaluated on the other 80%; split of seed s paired with training seed s",
           "variability": "mean and SD over seeds combine training and split variability", "models": {}}
    for name, seeds, label in MODELS:
        ref, before, after, offsets = [], [], [], []
        for s in seeds:
            z = np.load(os.path.join(K.PRED_NC, f"{name}_seed{s}.npz"))
            assert np.array_equal(z["x_sid"], xdf["stay_id"].values) and np.array_equal(z["m_sid"], mdf["stay_id"].values)
            p_x = z["x"][xrow]
            cal = x[f"cal_s{s}"].values.astype(bool)
            a = fit_offset(logit(p_x[cal]), y_x[cal].astype(float))
            pe, ye = p_x[~cal], y_x[~cal]
            pe_re = 1.0 / (1.0 + np.exp(-(logit(pe) + a)))
            ref.append(block(z["m"][mrow], y_m))
            before.append(block(pe, ye))
            b = block(pe_re, ye)
            assert abs(b["auroc"] - before[-1]["auroc"]) < 1e-9, "a monotone shift changed the AUROC"
            after.append(b)
            offsets.append({"offset": a})
        res["models"][name] = {"label": label, "seeds": seeds, "mimic_test_reference": summarize(ref), "mcmed_eval_before": summarize(before),
                               "mcmed_eval_after": summarize(after), "offset": summarize(offsets)}
        m = res["models"][name]
        print(label, {t: {k: round(m[t][k]["mean"], 3) for k in ("o_over_e", "slope", "intercept")} for t in ("mcmed_eval_before", "mcmed_eval_after")}, flush=True)
    C.dump(res, "phase3", "p3_10_recal.json")


if __name__ == "__main__":
    main()
