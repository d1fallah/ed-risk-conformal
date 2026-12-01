"""
Added analysis (author's request of 2026-11-25, 'clear the limits' of the coverage-against-nominal-level figure): empirical coverage of the five conformal methods
of Table I panel A over a fine grid of nominal levels, primary model (Hybrid GRU-D end to end), five seeds, MIMIC-IV-ED test period. Scoring only: the stored
predictions are scored with the code of p2_5_conformal.py (run_alpha), unchanged; nothing is retrained and no split, threshold or check is changed.

Levels 1 - alpha: 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99. The four levels of the stored suite (0.80, 0.90, 0.95, 0.99) must reproduce
p2_5_conformal.json to 1e-9 (asserted for every method and both coverages; a mismatch raises).
Uncertainty, kept separate (CLAUDE.md 1.4.1): (i) SD over the five seeds (training variability) for every method; (ii) for the STATIC methods, a patient-cluster
bootstrap of the test stays (1,000 resamples, the same resamples for every method and level, calibration fixed, coverage averaged over the five seeds in each
resample; percentile 95% interval). Not given for the online methods (ECI, Mondrian-ECI, periodic recalibration): their sets depend on the whole earlier stream, so
resampling stays of one realised stream is not a valid interval (p2_5_conformal.py states the same); for them only the SD over seeds is reported.
Aggregates only; no stay-level value is printed or written.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv2_common as C  # noqa: E402
import p2_5_conformal as M  # noqa: E402

LEVELS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
METHODS = ["static_lac", "eci_sets", "static_mondrian_lac", "mondrian_eci", "mondrian_recal_w10k"]
STATIC = ("static_lac", "static_mondrian_lac")
B = 1000
BOOT_SEED = 2026


def cover(sets, y):
    return sets[np.arange(len(y)), y]


def main():
    stored = json.load(open(os.path.join(C.RES, "phase2", "p2_5_conformal.json")))
    per = {m: {str(l): {"cov": [], "c1": []} for l in LEVELS} for m in METHODS}
    psum = {m: {str(l): [] for l in LEVELS} for m in STATIC}      # per-patient sums, per seed, static methods only
    inv = ng = n_pat = y_te = None
    for seed in C.SEEDS:
        S = M.load_streams(seed)
        y_te = S["test"]["y"]
        subj = S["test"]["df"]["subject_id"].values
        if inv is None:
            uniq, inv = np.unique(subj, return_inverse=True)
            ng = len(uniq)
            n_pat = np.bincount(inv, minlength=ng).astype(float)
            n1_pat = np.bincount(inv, weights=y_te, minlength=ng).astype(float)
        run = [r for r in stored["runs"] if r["seed"] == seed][0]
        for l in LEVELS:
            alpha = round(1.0 - l, 4)
            sets = M.run_alpha(S, alpha)
            for m in METHODS:
                cv = cover(np.asarray(sets[m], bool), y_te)
                c_m, c_1 = float(cv.mean()), float(cv[y_te == 1].mean())
                per[m][str(l)]["cov"].append(c_m)
                per[m][str(l)]["c1"].append(c_1)
                if str(alpha) in run["sweep"]:           # regression against the stored suite (levels 0.80, 0.90, 0.95, 0.99)
                    st = run["sweep"][str(alpha)][m]["metrics"]
                    assert abs(st["coverage_marginal"] - c_m) < 1e-9 and abs(st["coverage_class1"] - c_1) < 1e-9, (seed, m, l, st["coverage_marginal"], c_m)
                if m in STATIC:
                    psum[m][str(l)].append((np.bincount(inv, weights=cv.astype(float), minlength=ng), np.bincount(inv, weights=cv * y_te, minlength=ng)))
        print("seed", seed, "done", flush=True)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=B).astype(float)      # same resamples for every method and level
    out = {"levels": LEVELS, "seeds": C.SEEDS, "n_test": int(len(y_te)), "positives_test": int(y_te.sum()), "patients_test": int(ng),
           "bootstrap_resamples": B, "bootstrap_applies_to": list(STATIC),
           "note": "SD over seeds = training variability; bootstrap interval = sampling uncertainty of the test stays (static methods only, calibration fixed)",
           "methods": {}}
    for m in METHODS:
        out["methods"][m] = {}
        for l in LEVELS:
            d = per[m][str(l)]
            rec = {"coverage": {"mean": float(np.mean(d["cov"])), "sd": float(np.std(d["cov"], ddof=1))},
                   "coverage_class1": {"mean": float(np.mean(d["c1"])), "sd": float(np.std(d["c1"], ddof=1))}}
            if m in STATIC:
                cs = np.mean([a for a, _b in psum[m][str(l)]], axis=0)
                c1s = np.mean([b for _a, b in psum[m][str(l)]], axis=0)
                bm = (draws @ cs) / (draws @ n_pat)
                b1 = (draws @ c1s) / (draws @ n1_pat)
                rec["coverage"]["boot_ci95"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
                rec["coverage_class1"]["boot_ci95"] = [float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))]
            out["methods"][m][str(l)] = rec
    C.dump(out, "phase2", "p2_36_coverage_curve.json")
    print("written p2_36_coverage_curve.json")


if __name__ == "__main__":
    main()
