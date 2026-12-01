"""
Added analysis (pre-submission critique item B1): variability of static split-conformal coverage over calibration draws. The bootstrap intervals of
p2_22 resample test patients with the calibration quantile held fixed, so they are conditional on the final-calibration subset. The coverage of a
split-conformal set given its calibration set follows a Beta distribution (k-th of n order statistics: Beta(k, n + 1 - k), k = ceil((n + 1)(1 - alpha))),
whose standard deviation is about sqrt(alpha (1 - alpha) / (n + 2)).
Hypothesis stated before running: about 0.003 for marginal coverage (n = 11,099 final-calibration stays) and about 0.011 for the class-1 coverage of a
Mondrian set (774 calibration positives), so the margins to the 0.89 threshold (0.892 primary model, 0.888 trees, 0.893 Mondrian class-1) lie within
one or two standard deviations of calibration-draw variability.
Two estimates: (1) the exact Beta law for each n; (2) an empirical check, a patient-cluster bootstrap of the final-calibration subset (1,000 draws),
recomputing the quantile in each draw and evaluating it on the whole test period, per model and seed, then averaging over seeds within each draw.
Static marginal LAC sets and static Mondrian-LAC sets at alpha = 0.10, as in p2_22. Aggregates only.
"""
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402

MODELS = [("hybrid_e2e", "h2_hybrid_e2e", C.SEEDS), ("xgboost_timing", "h2_xgboost_timing", C.SEEDS), ("logreg", "h2_logreg", [42])]
ALPHA = 0.10
VALID = 0.89


def beta_law(n, alpha=ALPHA):
    k = math.ceil((n + 1) * (1 - alpha))
    a, b = k, n + 1 - k
    d = stats.beta(a, b)
    return {"n": int(n), "k": int(k), "mean": float(d.mean()), "sd": float(d.std()), "sd_approx": math.sqrt(alpha * (1 - alpha) / (n + 2)),
            "prob_at_or_above_threshold": float(d.sf(VALID)), "central_95": [float(d.ppf(0.025)), float(d.ppf(0.975))]}


def higher_quantile(sorted_scores, n, alpha=ALPHA):
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    # np.quantile(method="higher") on n values: index ceil(level * (n - 1))
    return sorted_scores[int(math.ceil(level * (n - 1) - 1e-12))]


def main():
    df = P.load_cohort("h2", "primary")
    te, fc = P.role(df, "test"), P.role(df, "fc")
    y_te, y_fc = te["y"].values.astype(int), fc["y"].values.astype(int)
    n_fc, n_pos = int(len(y_fc)), int(y_fc.sum())
    res = {"alpha": ALPHA, "validity_threshold": VALID, "n_final_calibration": n_fc, "final_calibration_positives": n_pos,
           "n_test": int(len(y_te)), "beta_marginal": beta_law(n_fc), "beta_class1_mondrian": beta_law(n_pos), "models": {}}
    boot = C.ClusterBoot(fc["subject_id"].values, B=1000)
    W = np.array(list(boot.weights())).astype(np.int64)            # (B, n_fc) multiplicities
    res["calibration_resamples"] = int(len(W))
    m1_fc, m1_te = y_fc == 1, y_te == 1
    for name, key, seeds in MODELS:
        marg, c1 = [], []
        point_marg, point_c1 = [], []
        for s in seeds:
            sid_te, p_te = P.load_preds(f"{key}_test", s)
            sid_fc, p_fc = P.load_preds(f"{key}_fc", s)
            assert np.array_equal(sid_te, te["stay_id"].values) and np.array_equal(sid_fc, fc["stay_id"].values)
            p_te, p_fc = np.asarray(p_te, float), np.asarray(p_fc, float)
            s_fc = np.abs(y_fc - p_fc)                                # LAC score of the true label
            s_te_sorted = np.sort(np.abs(y_te - p_te))
            s1_fc = 1.0 - p_fc[m1_fc]                                  # class-1 score of calibration positives
            s1_te_sorted = np.sort(1.0 - p_te[m1_te])
            # point values with the observed calibration subset (must reproduce p2_22)
            q = higher_quantile(np.sort(s_fc), n_fc)
            q1 = higher_quantile(np.sort(s1_fc), n_pos)
            point_marg.append(np.searchsorted(s_te_sorted, q, side="right") / len(s_te_sorted))
            point_c1.append(np.searchsorted(s1_te_sorted, q1, side="right") / len(s1_te_sorted))
            om, o1 = np.argsort(s_fc), np.argsort(s1_fc)
            sm, s1s = s_fc[om], s1_fc[o1]
            wm_all, w1_all = W[:, om], W[:, m1_fc][:, o1]
            cm, cc = np.empty(len(W)), np.empty(len(W))
            for b in range(len(W)):
                for (sorted_s, w, target, out) in ((sm, wm_all[b], s_te_sorted, cm), (s1s, w1_all[b], s1_te_sorted, cc)):
                    n_b = int(w.sum())
                    level = min(1.0, math.ceil((n_b + 1) * (1 - ALPHA)) / n_b)
                    idx = int(math.ceil(level * (n_b - 1) - 1e-12))      # position in the expanded (repeated) sorted sample
                    qb = sorted_s[np.searchsorted(np.cumsum(w), idx, side="right")]
                    out[b] = np.searchsorted(target, qb, side="right") / len(target)
            marg.append(cm)
            c1.append(cc)
        dm, dc = np.mean(marg, axis=0), np.mean(c1, axis=0)
        res["models"][name] = {
            "seeds": len(seeds),
            "point_marginal": float(np.mean(point_marg)), "point_class1_mondrian": float(np.mean(point_c1)),
            "calib_draw_marginal_sd": float(dm.std(ddof=1)), "calib_draw_marginal_ci95": C.pct_ci(dm),
            "calib_draw_marginal_share_at_or_above_threshold": float((dm >= VALID).mean()),
            "calib_draw_class1_mondrian_sd": float(dc.std(ddof=1)), "calib_draw_class1_mondrian_ci95": C.pct_ci(dc),
            "calib_draw_class1_mondrian_share_at_or_above_threshold": float((dc >= VALID).mean()),
            # distance of the observed coverage below the mean coverage expected under exchangeability, in Beta standard deviations
            "marginal_shortfall_beta_sd_units": float((res["beta_marginal"]["mean"] - np.mean(point_marg)) / res["beta_marginal"]["sd"]),
            "class1_mondrian_shortfall_beta_sd_units": float((res["beta_class1_mondrian"]["mean"] - np.mean(point_c1)) / res["beta_class1_mondrian"]["sd"]),
        }
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["models"][name].items()}, flush=True)
    print("beta marginal", res["beta_marginal"], "\nbeta class-1", res["beta_class1_mondrian"])
    C.dump(res, "phase2", "p2_28_calibration_draw_variability.json")


if __name__ == "__main__":
    main()
