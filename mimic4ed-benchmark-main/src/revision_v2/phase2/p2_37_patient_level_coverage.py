"""
Added analysis (author's instruction of 2026-11-25, after an AI-generated critique that the one-stay-per-patient calibration check of p2_34 (C5) does not establish
exchangeability at the visit level): coverage when BOTH the final-calibration set and the test set keep one randomly chosen stay per patient (20 independent draws),
for static LAC and static Mondrian-LAC, primary model (Hybrid GRU-D end to end), five seeds, MIMIC-IV-ED test period. Scoring only: stored predictions, the unchanged
functions of rv2_conformal.py; nothing is retrained and no split, threshold or check is changed. Calibration and test patients are disjoint by construction of the split.
Reported, per method: coverage, class-1 coverage and set size for (i) the full calibration set and (ii) one stay per patient in calibration, each evaluated on the
one-stay-per-patient test draws, so that the patient-level estimate has a reference with the same test sample. Mean over draws, then mean and SD over the five seeds
(training variability); the draws are the sampling variability of which stay is kept and are summarised by their SD over draws. Aggregates only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402
import rv2_conformal as RC  # noqa: E402
import p2_common as P  # noqa: E402

ALPHA = 0.10
SEEDS = [42, 123, 7, 456, 789]
DRAWS = 20


def cover(sets, y):
    cv = sets[np.arange(len(y)), y]
    return {"coverage": float(cv.mean()), "coverage_class1": float(cv[y == 1].mean()), "set_size": float(sets.sum(axis=1).mean())}


def one_per_patient(subj, rng):
    uniq, inv = np.unique(subj, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uniq))]
    return np.array([rng.choice(ix) for ix in idx_by])


def ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def main():
    df = P.load_cohort("h2", "primary")
    te, fc = P.role(df, "test"), P.role(df, "fc")
    y, y_fc = te["y"].values.astype(int), fc["y"].values.astype(int)
    s_te, s_fc = te["subject_id"].values, fc["subject_id"].values
    assert not set(np.unique(s_te)) & set(np.unique(s_fc)), "calibration and test patients must be disjoint"
    picks_te = [one_per_patient(s_te, np.random.default_rng(5000 + d)) for d in range(DRAWS)]
    picks_fc = [one_per_patient(s_fc, np.random.default_rng(1000 + d)) for d in range(DRAWS)]     # the same calibration draws as p2_34 (C5)
    out = {"alpha": ALPHA, "draws": DRAWS, "seeds": SEEDS, "n_test_stays": int(len(y)), "n_test_patients": int(len(picks_te[0])), "positives_test_per_draw": ms([int(y[pk].sum()) for pk in picks_te]),
           "n_fc_stays": int(len(y_fc)), "n_fc_patients": int(len(picks_fc[0])), "per_seed": {}}
    for s in SEEDS:
        _sid, p = P.load_preds("h2_hybrid_e2e_test", s)
        _sf, pf = P.load_preds("h2_hybrid_e2e_fc", s)
        p, pf = np.asarray(p, float), np.asarray(pf, float)
        rec = {}
        for name, fn in (("static_lac", RC.static_lac_sets), ("static_mondrian_lac", RC.mondrian_static_sets)):
            sets_full, _q = fn(pf, y_fc, p, ALPHA)
            full_cal = [cover(sets_full[pk], y[pk]) for pk in picks_te]
            one_cal = []
            for d in range(DRAWS):
                sets_one, _q = fn(pf[picks_fc[d]], y_fc[picks_fc[d]], p, ALPHA)
                one_cal.append(cover(sets_one[picks_te[d]], y[picks_te[d]]))
            rec[name] = {"test_one_per_patient__full_calibration": {k: ms([r[k] for r in full_cal]) for k in ("coverage", "coverage_class1", "set_size")},
                         "test_one_per_patient__calibration_one_per_patient": {k: ms([r[k] for r in one_cal]) for k in ("coverage", "coverage_class1", "set_size")}}
        out["per_seed"][str(s)] = rec
        print("seed", s, {n: (round(rec[n]["test_one_per_patient__full_calibration"]["coverage"]["mean"], 3),
                              round(rec[n]["test_one_per_patient__calibration_one_per_patient"]["coverage"]["mean"], 3)) for n in rec}, flush=True)
    summ = {}
    for name in ("static_lac", "static_mondrian_lac"):
        summ[name] = {}
        for arm in ("test_one_per_patient__full_calibration", "test_one_per_patient__calibration_one_per_patient"):
            summ[name][arm] = {k: ms([out["per_seed"][str(s)][name][arm][k]["mean"] for s in SEEDS]) for k in ("coverage", "coverage_class1", "set_size")}
            summ[name][arm]["sd_over_draws_within_seed_mean"] = {k: float(np.mean([out["per_seed"][str(s)][name][arm][k]["std"] for s in SEEDS])) for k in ("coverage", "coverage_class1")}
    out["summary_over_seeds"] = summ
    C.dump(out, "phase2", "p2_37_patient_level_coverage.json")
    print("written p2_37_patient_level_coverage.json")


if __name__ == "__main__":
    main()
