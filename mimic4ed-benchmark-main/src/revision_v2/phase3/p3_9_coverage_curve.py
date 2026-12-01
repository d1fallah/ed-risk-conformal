"""
Added analysis (author's request of 2026-11-25): empirical coverage against the nominal level on the EXTERNAL site (MC-MED, outcome H, direct ICU admission), the
protocol arms of p3_5_conformal.py scored over the same fine grid of levels as p2_36_coverage_curve.py (0.50 ... 0.99). Scoring only: the stored predictions of the
Hybrid GRU-D without the comorbidity count (hy_seed*.npz) are scored with the functions of p3_5_conformal.py / rv2_conformal.py unchanged; nothing is retrained and
no MC-MED row is used for fitting, tuning or selection (calibration on the MIMIC final-calibration subset relabelled with H; arm ii recalibrates on the patient-level
20% part). Arms: static LAC and Mondrian-LAC (calibrated on MIMIC, scored on MC-MED); local recalibration of both on the 20% part, scored on the other 80%; online
ECI, Mondrian-ECI and periodic recalibration (W = 10,000, R = 2,000) across the site change, MC-MED stream in the random order of seed s.
The level 0.90 must reproduce p3_5_conformal.json to 1e-9 (asserted). Uncertainty kept separate: SD over the five seeds for every arm; for the static and the locally
recalibrated arms also a patient-cluster bootstrap of the evaluated visits (1,000 resamples, calibration fixed, coverage averaged over the five seeds in each resample;
percentile 95% interval); not for the online arms (their sets depend on the earlier stream). Aggregates only.
"""
import json
import os
import sys

os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
import rv2_conformal as RC  # noqa: E402
C = K.C

LEVELS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
ARMS = ["static_lac", "static_mondrian_lac", "local_lac", "local_mondrian", "eci_sets", "mondrian_eci", "mondrian_recal_w10k"]
BOOT_ARMS = ("static_lac", "static_mondrian_lac", "local_lac", "local_mondrian")
STORED_KEY = {"static_lac": ("static_mcmed", "static_lac"), "static_mondrian_lac": ("static_mcmed", "static_mondrian_lac"),
              "local_lac": ("local_recal_mcmed", "static_lac_recalibrated"), "local_mondrian": ("local_recal_mcmed", "static_mondrian_lac_recalibrated"),
              "eci_sets": ("online_mcmed", "eci_sets"), "mondrian_eci": ("online_mcmed", "mondrian_eci"), "mondrian_recal_w10k": ("online_mcmed", "mondrian_recal_w10k")}
B = 1000
BOOT_SEED = 2026


def cover(sets, y):
    return np.asarray(sets, bool)[np.arange(len(y)), y]


def main():
    stored = json.load(open(os.path.join(C.RES, "phase3", "p3_5_conformal.json")))["summary_over_seeds"]
    mdf = K.mimic_cohort()
    xdf, _a = K.mcmed_cohort()
    xrow = xdf["elig_primary"].values.astype(bool)
    x = xdf[xrow].reset_index(drop=True)
    y_x = x["H"].values.astype(int)
    mrn = x["MRN"].values

    def mimic_rows(role):
        rows = np.where((mdf["split_role"] == role).values & mdf["elig_primary_H"].values.astype(bool))[0]
        d = mdf.iloc[rows]
        order = np.lexsort((d["intime"].values.astype("datetime64[ns]").astype(np.int64), d["approx_real_year"].values))
        return rows[order]

    R = {r: mimic_rows(r) for r in ("cs", "fc", "test")}
    yM = {r: mdf["H_T"].values[R[r]].astype(int) for r in R}
    per = {a: {str(l): {"cov": [], "c1": []} for l in LEVELS} for a in ARMS}
    psum = {a: {str(l): [] for l in LEVELS} for a in BOOT_ARMS}
    groups = {}          # arm family -> (inverse index, n_groups, n per group, n class 1 per group), identical across seeds for 'static'; per seed for 'local'
    for s in C.SEEDS:
        z = np.load(os.path.join(K.PRED_NC, f"hy_seed{s}.npz"))
        assert np.array_equal(z["x_sid"], xdf["stay_id"].values)
        p = {r: z["m"][R[r]] for r in R}
        p_x = z["x"][xrow]
        cal = x[f"cal_s{s}"].values.astype(bool)
        perm = np.random.default_rng(s).permutation(len(p_x))
        pc, yc, pe, ye, mrn_e = p_x[cal], y_x[cal], p_x[~cal], y_x[~cal], mrn[~cal]
        for fam, (m_, y_) in (("static", (mrn, y_x)), (f"local{s}", (mrn_e, ye))):
            if fam not in groups:
                u, inv = np.unique(m_, return_inverse=True)
                groups[fam] = (inv, len(u), np.bincount(inv, minlength=len(u)).astype(float), np.bincount(inv, weights=y_, minlength=len(u)).astype(float))
        for l in LEVELS:
            alpha = round(1.0 - l, 4)
            cvs = {}
            cvs["static_lac"] = cover(RC.static_lac_sets(p["fc"], yM["fc"], p_x, alpha)[0], y_x)
            cvs["static_mondrian_lac"] = cover(RC.mondrian_static_sets(p["fc"], yM["fc"], p_x, alpha)[0], y_x)
            cvs["local_lac"] = cover(RC.static_lac_sets(pc, yc, pe, alpha)[0], ye)
            cvs["local_mondrian"] = cover(RC.mondrian_static_sets(pc, yc, pe, alpha)[0], ye)
            pp, yp = p_x[perm], y_x[perm]
            sets, q, lr = RC.eci_marginal_sets(p["cs"], yM["cs"], p["fc"], yM["fc"], pp, yp, alpha)
            cvs["eci_sets"] = cover(sets, yp)
            sets, q, lr, fell = RC.mondrian_eci_sets_run(p["cs"], yM["cs"], p["fc"], yM["fc"], pp, yp, alpha)
            cvs["mondrian_eci"] = cover(sets, yp)
            sets, q = RC.mondrian_recal_sets(p["fc"], yM["fc"], pp, yp, alpha, 10000)
            cvs["mondrian_recal_w10k"] = cover(sets, yp)
            for a in ARMS:
                yy = ye if a.startswith("local") else (yp if a in ("eci_sets", "mondrian_eci", "mondrian_recal_w10k") else y_x)
                cv = cvs[a]
                per[a][str(l)]["cov"].append(float(cv.mean()))
                per[a][str(l)]["c1"].append(float(cv[yy == 1].mean()))
                if abs(l - 0.90) < 1e-9:                  # regression against the stored external suite
                    blk, key = STORED_KEY[a]
                    assert abs(stored[blk][f"{key}.metrics.coverage_marginal"]["mean"] - np.mean(per[a][str(l)]["cov"])) < 1e-9 or len(per[a][str(l)]["cov"]) < len(C.SEEDS), (a, s)
                if a in BOOT_ARMS:
                    fam = "static" if a.startswith("static") else f"local{s}"
                    inv, ng = groups[fam][0], groups[fam][1]
                    psum[a][str(l)].append((np.bincount(inv, weights=cv.astype(float), minlength=ng), np.bincount(inv, weights=cv * yy, minlength=ng), fam))
        print("seed", s, "done", flush=True)
    for a in ARMS:        # final regression at the level 0.90 over the five seeds
        blk, key = STORED_KEY[a]
        for k, nm in (("cov", "coverage_marginal"), ("c1", "coverage_class1")):
            assert abs(stored[blk][f"{key}.metrics.{nm}"]["mean"] - np.mean(per[a]["0.9"][k])) < 1e-9, (a, nm, stored[blk][f"{key}.metrics.{nm}"]["mean"], np.mean(per[a]["0.9"][k]))
    rng = np.random.default_rng(BOOT_SEED)
    out = {"levels": LEVELS, "seeds": C.SEEDS, "outcome": "H (direct ICU admission in (L, L+24 h])", "n_mcmed": int(len(y_x)), "positives_mcmed": int(y_x.sum()),
           "bootstrap_resamples": B, "bootstrap_applies_to": list(BOOT_ARMS),
           "note": "SD over seeds = training variability; bootstrap interval = sampling uncertainty of the evaluated visits (static and locally recalibrated arms only, calibration fixed)", "arms": {}}
    draw_cache = {}
    for a in ARMS:
        out["arms"][a] = {}
        for l in LEVELS:
            d = per[a][str(l)]
            rec = {"coverage": {"mean": float(np.mean(d["cov"])), "sd": float(np.std(d["cov"], ddof=1))},
                   "coverage_class1": {"mean": float(np.mean(d["c1"])), "sd": float(np.std(d["c1"], ddof=1))}}
            if a in BOOT_ARMS:
                if a.startswith("static"):
                    inv, ng, npat, n1pat = groups["static"]
                    key = ("static",)
                    if key not in draw_cache:
                        draw_cache[key] = np.random.default_rng(BOOT_SEED).multinomial(ng, np.full(ng, 1.0 / ng), size=B).astype(float)
                    dr = draw_cache[key]
                    cs = np.mean([u for u, _v, _f in psum[a][str(l)]], axis=0)
                    c1s = np.mean([v for _u, v, _f in psum[a][str(l)]], axis=0)
                    bm, b1 = (dr @ cs) / (dr @ npat), (dr @ c1s) / (dr @ n1pat)
                else:        # the evaluated 80% part differs by seed: bootstrap each seed's part with the same resample index, then average the coverages
                    bm_all, b1_all = [], []
                    for u, v, fam in psum[a][str(l)]:
                        inv, ng, npat, n1pat = groups[fam]
                        if fam not in draw_cache:
                            draw_cache[fam] = np.random.default_rng(BOOT_SEED).multinomial(ng, np.full(ng, 1.0 / ng), size=B).astype(float)
                        dr = draw_cache[fam]
                        bm_all.append((dr @ u) / (dr @ npat))
                        b1_all.append((dr @ v) / (dr @ n1pat))
                    bm, b1 = np.mean(bm_all, axis=0), np.mean(b1_all, axis=0)
                rec["coverage"]["boot_ci95"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
                rec["coverage_class1"]["boot_ci95"] = [float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))]
            out["arms"][a][str(l)] = rec
    C.dump(out, "phase3", "p3_9_coverage_curve.json")
    print("written p3_9_coverage_curve.json")


if __name__ == "__main__":
    main()
