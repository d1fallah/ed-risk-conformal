"""
Phase C added analyses C1, C4 and C5 (see results/revision_v2/PHASE_C_PLAN.md, written before this script was run). Scoring only: nothing is retrained and
no threshold, split or check is changed. Aggregates only; nothing row-level is printed or written.

C1  Five-seed plain-threshold PPV of the singleton set {1} for the primary model (Hybrid GRU-D end to end), as p2_23 did for seed 42.
C4  Test stays whose recovered year is 2019 or later (later than every training stay whatever the date offsets): AUROC of the three models and the coverage of the
    static LAC and Mondrian-LAC sets with the unchanged calibration; descriptively also by recovered year.
C5  Final-calibration set reduced to one random stay per patient (20 draws): static LAC and Mondrian-LAC coverage on the full test period.
Usage: python p2_34_added_scoring.py [c1|c4|c5|all]
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402
import rv2_conformal as RC  # noqa: E402
import p2_common as P  # noqa: E402

ALPHA = 0.10
SEEDS = [42, 123, 7, 456, 789]


def cover(sets, y):
    n = len(y)
    covered = sets[np.arange(n), y]
    return {"coverage": float(covered.mean()), "coverage_class1": float(covered[y == 1].mean()), "set_size": float(sets.sum(axis=1).mean())}


def plain_ppv(p, y, sens):
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    k = int(np.searchsorted(tp, sens * y.sum() - 1e-9)) + 1
    return float(tp[k - 1] / k)


def ms(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def load_h2():
    df = P.load_cohort("h2", "primary")
    return df, P.role(df, "test"), P.role(df, "fc")


def c1():
    df, te, fc = load_h2()
    y, y_fc = te["y"].values.astype(int), fc["y"].values.astype(int)
    stored = json.load(open(os.path.join(C.RES, "phase2", "p2_5_conformal.json")))
    ref = json.load(open(os.path.join(C.RES, "phase2", "p2_23_pr_operating_points.json")))["operating_points"]
    per = {}
    for s in SEEDS:
        sid, p = P.load_preds("h2_hybrid_e2e_test", s)
        sid_fc, p_fc = P.load_preds("h2_hybrid_e2e_fc", s)
        assert np.array_equal(sid, te["stay_id"].values) and np.array_equal(sid_fc, fc["stay_id"].values)
        p, p_fc = np.asarray(p, float), np.asarray(p_fc, float)
        run = [r for r in stored["runs"] if r["seed"] == s][0]
        d = {}
        for name, fn in (("static_lac", RC.static_lac_sets), ("static_mondrian_lac", RC.mondrian_static_sets)):
            sets, _q = fn(p_fc, y_fc, p, ALPHA)
            op = RC.operating_characteristics(sets, y)
            d[name] = {"ppv": op["ppv_only1"], "sensitivity": op["sensitivity_only1"], "false_alarms_per_100": op["false_alarms_per_100_patients"]}
        for name in ("mondrian_eci", "mondrian_recal_w10k"):
            op = run["sweep"][str(ALPHA)][name]["operating"]
            d[name] = {"ppv": op["ppv_only1"], "sensitivity": op["sensitivity_only1"], "false_alarms_per_100": op["false_alarms_per_100_patients"]}
        for name in d:
            d[name]["same_sensitivity_threshold_ppv"] = plain_ppv(p, y, d[name]["sensitivity"])
            d[name]["ppv_minus_plain"] = d[name]["ppv"] - d[name]["same_sensitivity_threshold_ppv"]
        per[str(s)] = d
        print("C1 seed", s, {k: round(v["ppv"], 3) for k, v in d.items()}, flush=True)
    for name in ("static_lac", "static_mondrian_lac", "mondrian_eci", "mondrian_recal_w10k"):   # seed 42 must reproduce p2_23
        for k in ("ppv", "sensitivity", "same_sensitivity_threshold_ppv"):
            assert abs(per["42"][name][k] - ref[name][k]) < 1e-9, (name, k, per["42"][name][k], ref[name][k])
    summ = {}
    for name in per["42"]:
        summ[name] = {k: ms([per[str(s)][name][k] for s in SEEDS]) for k in ("ppv", "sensitivity", "same_sensitivity_threshold_ppv", "false_alarms_per_100", "ppv_minus_plain")}
        summ[name]["ppv_minus_plain"]["max_abs_over_seeds"] = float(max(abs(per[str(s)][name]["ppv_minus_plain"]) for s in SEEDS))
    C.dump({"alpha": ALPHA, "seeds": SEEDS, "n_test": int(len(y)), "per_seed": per, "summary_over_seeds": summ,
            "note": "seed 42 reproduces p2_23_pr_operating_points.json to 1e-9; online methods from the stored suite run of each seed"}, "phase2", "p2_34_pr_five_seeds.json")


def boot_auc(y, scores, groups, n_boot=1000, seed=2026):
    """Patient-cluster bootstrap of the AUROC of each score vector (dict name -> array) and of the pairwise differences; percentile intervals."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uniq))]
    names = list(scores)
    res = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx_by[j] for j in pick])
        yy = y[ii]
        if yy.min() == yy.max():
            continue
        for n in names:
            res[n].append(roc_auc_score(yy, scores[n][ii]))
    out = {n: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for n, v in res.items()}
    diffs = {}
    for a in names:
        for b in names:
            if a < b:
                d = np.array(res[a]) - np.array(res[b])
                diffs[a + "_minus_" + b] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return out, diffs


def c4():
    df, te, fc = load_h2()
    y = te["y"].values.astype(int)
    yr = te["approx_real_year"].values
    subj = te["subject_id"].values
    y_fc = fc["y"].values.astype(int)
    models = {"hybrid_e2e": "h2_hybrid_e2e_test", "xgboost_timing": "h2_xgboost_timing_test", "logreg": "h2_logreg_test"}
    scores = {}
    for m, nm in models.items():
        seeds = SEEDS if m != "logreg" else [42]
        arr = []
        for s in seeds:
            sid, p = P.load_preds(nm, s)
            assert np.array_equal(sid, te["stay_id"].values)
            arr.append(np.asarray(p, float))
        scores[m] = arr
    groups = {"all_test": np.ones(len(y), bool), "year_2017": yr == 2017, "year_2018": yr == 2018, "year_2019_plus": yr >= 2019}
    out = {"definition": "recovered year = earliest year consistent with the anchor-year group; true year up to 2 years later; training stays have a recovered year of at most 2016, so a true year of at most 2018",
           "groups": {}}
    cov_seed = {}
    for s in SEEDS:
        _sid, p = P.load_preds("h2_hybrid_e2e_test", s)
        _sf, pf = P.load_preds("h2_hybrid_e2e_fc", s)
        cov_seed[s] = (np.asarray(p, float), np.asarray(pf, float))
    for g, mask in groups.items():
        yy = y[mask]
        rec = {"stays": int(mask.sum()), "patients": int(len(np.unique(subj[mask]))), "events": int(yy.sum()), "prevalence": float(yy.mean())}
        mean_scores = {}
        for m, arr in scores.items():
            aucs = [roc_auc_score(yy, a[mask]) for a in arr]
            rec["auroc_" + m] = ms(aucs)
            mean_scores[m] = np.mean([a[mask] for a in arr], axis=0)
        if g in ("year_2019_plus", "all_test"):
            nb = 1000 if g == "year_2019_plus" else 200
            ci, dci = boot_auc(yy, mean_scores, subj[mask], n_boot=nb)
            rec["bootstrap_ci_auroc_of_seed_averaged_score"] = ci
            rec["bootstrap_ci_differences"] = dci
            rec["bootstrap_resamples"] = nb
        cv = {"static_lac": [], "static_mondrian_lac": []}
        for s in SEEDS:
            p, pf = cov_seed[s]
            for name, fn in (("static_lac", RC.static_lac_sets), ("static_mondrian_lac", RC.mondrian_static_sets)):
                sets, _q = fn(pf, y_fc, p, ALPHA)
                cv[name].append(cover(sets[mask], yy))
        rec["coverage_static"] = {n: {k: ms([c[k] for c in lst]) for k in ("coverage", "coverage_class1", "set_size")} for n, lst in cv.items()}
        out["groups"][g] = rec
        print("C4", g, rec["stays"], rec["events"], {m: round(rec["auroc_" + m]["mean"], 3) for m in scores}, flush=True)
    C.dump(out, "phase2", "p2_34_confident_years.json")


def c5():
    df, te, fc = load_h2()
    y, y_fc = te["y"].values.astype(int), fc["y"].values.astype(int)
    subj = fc["subject_id"].values
    uniq, inv = np.unique(subj, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(uniq))]
    picks = [np.array([np.random.default_rng(1000 + d).choice(ix) for ix in idx_by]) for d in range(20)]
    out = {"n_fc_stays": int(len(y_fc)), "n_fc_patients": int(len(uniq)), "draws": 20, "events_in_reduced_calibration": ms([int(y_fc[pk].sum()) for pk in picks]), "per_seed": {}}
    for s in SEEDS:
        _sid, p = P.load_preds("h2_hybrid_e2e_test", s)
        _sf, pf = P.load_preds("h2_hybrid_e2e_fc", s)
        p, pf = np.asarray(p, float), np.asarray(pf, float)
        rec = {}
        for name, fn in (("static_lac", RC.static_lac_sets), ("static_mondrian_lac", RC.mondrian_static_sets)):
            full = cover(fn(pf, y_fc, p, ALPHA)[0], y)
            runs = [cover(fn(pf[pk], y_fc[pk], p, ALPHA)[0], y) for pk in picks]
            rec[name] = {"full_calibration": full, "one_stay_per_patient": {k: ms([r[k] for r in runs]) for k in ("coverage", "coverage_class1", "set_size")}}
        out["per_seed"][str(s)] = rec
        print("C5 seed", s, {n: (round(rec[n]["full_calibration"]["coverage"], 3), round(rec[n]["one_stay_per_patient"]["coverage"]["mean"], 3)) for n in rec}, flush=True)
    summ = {}
    for name in ("static_lac", "static_mondrian_lac"):
        summ[name] = {"full_calibration": {k: ms([out["per_seed"][str(s)][name]["full_calibration"][k] for s in SEEDS]) for k in ("coverage", "coverage_class1", "set_size")},
                      "one_stay_per_patient": {k: ms([out["per_seed"][str(s)][name]["one_stay_per_patient"][k]["mean"] for s in SEEDS]) for k in ("coverage", "coverage_class1", "set_size")}}
    out["summary_over_seeds"] = summ
    C.dump(out, "phase2", "p2_34_one_stay_per_patient.json")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("c1", "all"):
        c1()
    if which in ("c4", "all"):
        c4()
    if which in ("c5", "all"):
        c5()
