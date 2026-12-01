"""
Phase 3.4 -- discrimination and calibration on both sites for outcome H, transfer contrasts, ranking, sensitivity analyses (EXTERNAL_VALIDATION_SPEC.md, D6).

Per model and site: AUROC and AUPRC (mean over five training seeds, SD over seeds, 95% patient-cluster bootstrap interval of the seed mean; 1,000 resamples, draws
paired across models within a site), calibration slope and intercept (on the seed-averaged probability; unpenalized logistic recalibration; cluster bootstrap).
Transfer difference per model = AUROC on MC-MED minus AUROC on MIMIC test (both for H, independent bootstraps; the interval is the percentile interval of the
difference of resampled values). Descriptive only: no margin, no significance claim (D6). AUPRC depends on prevalence and is reported with it, never contrasted
across sites. Secondary: ranking on MC-MED (paired intervals). Also: timing-feature check, refit on H at MIMIC, cost of dropping the comorbidity count on MIMIC
(stored with-count models vs the no-count refits), ED-departure sensitivity analysis. Aggregates only.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
C, P = K.C, K.P

B = 1000
SEEDS = C.SEEDS
PRIMARY = [("lr_t", [42], "Logistic regression"), ("xgb_t", SEEDS, "Trees (timing-aware)"), ("hy", SEEDS, "Hybrid GRU-D")]
TIMING_CHECK = [("lr_nt", [42], "Logistic regression, no timing"), ("xgb_nt", SEEDS, "Trees, no timing")]
HREFIT = [("lr_t_H", [42], "Logistic regression refit on H"), ("xgb_t_H", SEEDS, "Trees refit on H")]
WITH_COUNT = [("h2_logreg", [42], "Logistic regression with count"), ("h2_xgboost_timing", SEEDS, "Trees with count"), ("h2_hybrid_e2e", SEEDS, "Hybrid GRU-D with count")]


def load_nc(name, s):
    z = np.load(os.path.join(K.PRED_NC, f"{name}_seed{s}.npz"))
    return z["m_sid"], z["m"], z["x_sid"], z["x"]


def logit_fit(y, x, w, iters=30):
    a, b = 0.0, 1.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a + b * x)))
        r = w * (y - p)
        g = np.array([r.sum(), (r * x).sum()])
        s = w * p * (1 - p)
        H = np.array([[s.sum(), (s * x).sum()], [(s * x).sum(), (s * x * x).sum()]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        a += step[0]
        b += step[1]
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(b), float(a)


def evaluate_site(y, groups, scores, calib_keys):
    """scores: {(model, seed): array}. Returns point values and bootstrap draws."""
    boot = C.ClusterBoot(groups, B=B)
    sc = {k: C.Scorer(y, v) for k, v in scores.items()}
    pt_auc = {k: s.auroc() for k, s in sc.items()}
    pt_prc = {k: s.auprc() for k, s in sc.items()}
    d_auc = {k: np.empty(B) for k in sc}
    d_prc = {k: np.empty(B) for k in sc}
    # calibration on the seed-averaged probability of each model
    mean_p = {}
    for (m, s), v in scores.items():
        mean_p.setdefault(m, []).append(v)
    mean_p = {m: np.mean(vs, axis=0) for m, vs in mean_p.items() if m in calib_keys}
    lg = {m: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for m, p in mean_p.items()}
    yy = np.asarray(y, float)
    d_cal = {m: np.empty((B, 2)) for m in mean_p}
    for b, w in enumerate(boot.weights()):
        for k, s in sc.items():
            d_auc[k][b] = s.auroc(w)
            d_prc[k][b] = s.auprc(w)
        for m in mean_p:
            d_cal[m][b] = logit_fit(yy, lg[m], w)
    cal_pt = {m: logit_fit(yy, lg[m], np.ones(len(yy))) for m in mean_p}
    return {"y": np.asarray(y), "pt_auc": pt_auc, "pt_prc": pt_prc, "d_auc": d_auc, "d_prc": d_prc, "cal_pt": cal_pt, "d_cal": d_cal}


def summarize(ev, models):
    out = {}
    for m, seeds, label in models:
        per = [ev["pt_auc"][(m, s)] for s in seeds]
        prc = [ev["pt_prc"][(m, s)] for s in seeds]
        da = np.mean([ev["d_auc"][(m, s)] for s in seeds], axis=0)
        dp = np.mean([ev["d_prc"][(m, s)] for s in seeds], axis=0)
        r = {"label": label, "seeds": seeds, "auroc_seed_mean": float(np.mean(per)), "auroc_seed_sd": float(np.std(per, ddof=1)) if len(per) > 1 else 0.0,
             "auroc_ci95": C.pct_ci(da), "auprc_seed_mean": float(np.mean(prc)), "auprc_seed_sd": float(np.std(prc, ddof=1)) if len(prc) > 1 else 0.0,
             "auprc_ci95": C.pct_ci(dp), "auroc_per_seed": per}
        if m in ev["cal_pt"]:
            slope, icpt = ev["cal_pt"][m]
            r["calibration_on_seed_mean_probability"] = {"slope": slope, "intercept": icpt, "slope_ci95": C.pct_ci(ev["d_cal"][m][:, 0]), "intercept_ci95": C.pct_ci(ev["d_cal"][m][:, 1])}
        out[m] = r
    return out


def seed_mean_draws(ev, m, seeds):
    return np.mean([ev["d_auc"][(m, s)] for s in seeds], axis=0), float(np.mean([ev["pt_auc"][(m, s)] for s in seeds]))


def main():
    t0 = time.time()
    mdf = K.mimic_cohort()
    xdf, _arr = K.mcmed_cohort()
    nc_models = PRIMARY + TIMING_CHECK + HREFIT
    # ---- score tables
    m_scores, x_scores = {}, {}
    for name, seeds, _l in nc_models:
        for s in seeds:
            msid, m, xsid, x = load_nc(name, s)
            assert np.array_equal(msid, mdf["stay_id"].values) and np.array_equal(xsid, xdf["stay_id"].values)
            m_scores[(name, s)], x_scores[(name, s)] = m, x
    te_mask = (mdf["split_role"] == "test").values
    res = {"bootstrap_resamples": B, "sites": {}}

    def site_block(tag, mrow, yM, xrow, yX, models, calib):
        ms = {k: v[mrow] for k, v in m_scores.items() if k[0] in {m for m, _s, _l in models}}
        xs = {k: v[xrow] for k, v in x_scores.items() if k[0] in {m for m, _s, _l in models}}
        evM = evaluate_site(yM, mdf.loc[mrow, "subject_id"].values, ms, calib)
        evX = evaluate_site(yX, xdf.loc[xrow, "MRN"].values, xs, calib)
        rec = {"mimic_test": {"n": int(mrow.sum()), "positives": int(np.sum(yM)), "prevalence": float(np.mean(yM)), "models": summarize(evM, models)},
               "mcmed": {"n": int(xrow.sum()), "positives": int(np.sum(yX)), "prevalence": float(np.mean(yX)), "models": summarize(evX, models)}, "transfer": {}}
        for m, seeds, label in models:
            dM, pM = seed_mean_draws(evM, m, seeds)
            dX, pX = seed_mean_draws(evX, m, seeds)
            rec["transfer"][m] = {"label": label, "auroc_mcmed_minus_mimic": pX - pM, "ci95": C.pct_ci(dX - dM), "note": "independent bootstraps; descriptive, no margin"}
        # ranking on MC-MED (paired draws: same visits, same resamples)
        names = [m for m, _s, _l in models]
        pairs = [("hy", "xgb_t"), ("hy", "lr_t"), ("xgb_t", "lr_t")]
        rec["ranking_mcmed_paired"] = {}
        for a, b in pairs:
            if a in names and b in names:
                da_, pa = seed_mean_draws(evX, a, dict((m, s) for m, s, _l in models)[a])
                db_, pb = seed_mean_draws(evX, b, dict((m, s) for m, s, _l in models)[b])
                rec["ranking_mcmed_paired"][f"{a}_minus_{b}"] = {"delta": pa - pb, "ci95": C.pct_ci(da_ - db_)}
                da_, pa = seed_mean_draws(evM, a, dict((m, s) for m, s, _l in models)[a])
                db_, pb = seed_mean_draws(evM, b, dict((m, s) for m, s, _l in models)[b])
                rec.setdefault("ranking_mimic_test_paired", {})[f"{a}_minus_{b}"] = {"delta": pa - pb, "ci95": C.pct_ci(da_ - db_)}
        return rec, evM, evX

    # ---- primary (H, admission-order time) with the timing check and the refit on H, scored together so every draw is paired
    mrowH = te_mask & mdf["elig_primary_H"].values.astype(bool)
    xrowH = xdf["elig_primary"].values.astype(bool)
    yMH = mdf.loc[mrowH, "H_T"].values.astype(int)
    yXH = xdf.loc[xrowH, "H"].values.astype(int)
    rec, evM, evX = site_block("primary", mrowH, yMH, xrowH, yXH, nc_models, {m for m, _s, _l in nc_models})
    res["primary_H"] = rec
    # timing-feature check: difference between the timing-aware and no-timing variants at each site
    tc = {}
    for a, b, seeds_a, seeds_b in (("xgb_t", "xgb_nt", SEEDS, SEEDS), ("lr_t", "lr_nt", [42], [42])):
        out = {}
        for site, ev in (("mimic_test", evM), ("mcmed", evX)):
            da_, pa = seed_mean_draws(ev, a, seeds_a)
            db_, pb = seed_mean_draws(ev, b, seeds_b)
            out[site] = {"delta_auroc_timing_minus_no_timing": pa - pb, "ci95": C.pct_ci(da_ - db_)}
        tc[f"{a}_minus_{b}"] = out
    res["timing_feature_check"] = tc
    # refit on H: difference to the primary-label model
    rh = {}
    for a, b, seeds in (("xgb_t_H", "xgb_t", SEEDS), ("lr_t_H", "lr_t", [42])):
        out = {}
        for site, ev in (("mimic_test", evM), ("mcmed", evX)):
            da_, pa = seed_mean_draws(ev, a, seeds)
            db_, pb = seed_mean_draws(ev, b, seeds)
            out[site] = {"delta_auroc_refit_on_H_minus_primary_label": pa - pb, "ci95": C.pct_ci(da_ - db_)}
        rh[f"{a}_minus_{b}"] = out
    res["refit_on_H_sensitivity"] = rh
    del evM, evX
    print("primary done", round((time.time() - t0) / 60, 1), "min", flush=True)

    # ---- cost of dropping the comorbidity count, on MIMIC test, outcome H (stored with-count models vs no-count refits; same stays, paired)
    te = P.role(P.load_cohort("h2", "primary"), "test")
    keep = mdf.set_index("stay_id").loc[te["stay_id"].values]
    kmask = keep["elig_primary_H"].values.astype(bool)
    yk = keep.loc[kmask, "H_T"].values.astype(int)
    grp = keep.loc[kmask, "subject_id"].values
    sc_cost = {}
    for key, seeds, _l in WITH_COUNT:
        for s in seeds:
            sid, sc = P.load_preds(f"{key}_test", s)
            assert np.array_equal(sid, te["stay_id"].values)
            sc_cost[(key, s)] = np.asarray(sc, float)[kmask]
    nc_map = {"h2_logreg": "lr_t", "h2_xgboost_timing": "xgb_t", "h2_hybrid_e2e": "hy"}
    sid_to_row = pd.Series(np.arange(len(mdf)), index=mdf["stay_id"].values)
    rows = sid_to_row.loc[te["stay_id"].values[kmask]].values
    for nm in nc_map.values():
        for s in (SEEDS if nm != "lr_t" else [42]):
            sc_cost[(nm, s)] = m_scores[(nm, s)][rows]
    ev = evaluate_site(yk, grp, sc_cost, set())
    cost = {"n": int(len(yk)), "positives": int(yk.sum()), "models": {}}
    for key, nm in nc_map.items():
        seeds = [42] if nm == "lr_t" else SEEDS
        da_, pa = seed_mean_draws(ev, key, seeds)
        db_, pb = seed_mean_draws(ev, nm, seeds)
        cost["models"][nm] = {"auroc_with_count": pa, "auroc_without_count": pb, "delta_without_minus_with": pb - pa, "ci95": C.pct_ci(db_ - da_)}
    res["cost_of_dropping_count_mimic_test_H"] = cost
    print("cost done", round((time.time() - t0) / 60, 1), "min", flush=True)

    # ---- ED-departure sensitivity analysis (event time = ED departure at both sites; eligibility: present at L)
    mrowD = te_mask
    xrowD = xdf["elig_departure"].values.astype(bool)
    yMD = mdf.loc[mrowD, "H_T_departure"].values.astype(int)
    yXD = xdf.loc[xrowD, "H_departure"].values.astype(int)
    dep_models = PRIMARY
    recD, _a, _b = site_block("departure", mrowD, yMD, xrowD, yXD, dep_models, {m for m, _s, _l in dep_models})
    res["departure_sensitivity"] = recD
    res["seconds"] = round(time.time() - t0, 1)
    C.dump(res, "phase3", "p3_4_metrics.json")
    for site in ("mimic_test", "mcmed"):
        print(site, {m: round(v["auroc_seed_mean"], 4) for m, v in res["primary_H"][site]["models"].items()}, flush=True)
    print({m: round(v["auroc_mcmed_minus_mimic"], 4) for m, v in res["primary_H"]["transfer"].items()})
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
