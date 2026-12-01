"""
Phase 3.5 -- conformal protocol on MC-MED (EXTERNAL_VALIDATION_SPEC.md, D7), alpha = 0.10, validity threshold 0.89.

Model: the Hybrid GRU-D without the comorbidity count (D2), seed s paired with split seed s and stream permutation s, five seeds. Labels: outcome H.
Calibration data: the MIMIC final-conformal-calibration subset relabelled with H (the labels change, the model does not); learning-rate selection of the online methods
uses the MIMIC calibration-selection subset, also relabelled with H. No MC-MED row is used for fitting, tuning, selection or thresholds except where a protocol arm
says so (ii: recalibration on the 20% calibration part, evaluated on the other 80%).
  (i)   static LAC and Mondrian-LAC calibrated on MIMIC, evaluated on MIMIC test (reference) and on MC-MED.
  (ii)  local recalibration on MC-MED: patient-level 20% calibration part (cal_s<seed>), evaluation on the other 80%.
  (iii) online methods across a real site change: ECI (marginal sets), Mondrian-ECI and periodic recalibration (Mondrian, W = 10,000, R = 2,000) run on the MIMIC
        calibration stream followed by the MC-MED evaluation stream in a random order (permutation s); the MIMIC test stream (chronological) is the reference.
        This tests recovery after a site change, not drift within MC-MED (dates are shifted per patient). Coverage is also reported by stream block.
Reported: marginal and class-1 coverage, PPV and sensitivity of the singleton {1}, false alarms per 100 patients, abstention, and the comparison of the singleton
with a plain probability threshold at the same sensitivity. Uncertainty: across-seed SD (no patient bootstrap for streams). Aggregates only.
"""
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
import rv2_conformal as RC  # noqa: E402
from m2_mondrian_eci_pilot import set_metrics  # noqa: E402
C = K.C

ALPHA = 0.10
VALID = 0.89
SEEDS = C.SEEDS
BLOCKS = [(0, 1000), (1000, 5000), (5000, None)]


def plain_threshold(p, y, target_sens):
    """Plain probability threshold with the sensitivity of the singleton rule {1}; PPV and false alarms per 100 patients at that threshold."""
    y = np.asarray(y, int)
    if target_sens is None or not np.isfinite(target_sens) or (y == 1).sum() == 0:
        return None
    t = float(np.quantile(p[y == 1], 1.0 - target_sens))
    flag = p >= t
    return {"threshold": t, "sensitivity": float(flag[y == 1].mean()), "ppv": float(y[flag].mean()) if flag.any() else None,
            "false_alarms_per_100_patients": float(100.0 * (flag & (y == 0)).sum() / len(y))}


def block_coverage(sets, y):
    y = np.asarray(y, int)
    cov = sets[np.arange(len(y)), y]
    out = []
    for a, b in BLOCKS:
        sl = slice(a, b)
        yy = y[sl]
        out.append({"from": a, "to": int(len(y)) if b is None else b, "n": int(len(yy)), "positives": int((yy == 1).sum()), "coverage_marginal": float(cov[sl].mean()),
                    "coverage_class1": float(cov[sl][yy == 1].mean()) if (yy == 1).any() else None})
    return out


def report(sets, p, y, q=None, blocks=False):
    sets = np.asarray(sets, bool)
    r = {"metrics": set_metrics(sets, y, q), "operating": RC.operating_characteristics(sets, y)}
    r["plain_threshold_same_sensitivity"] = plain_threshold(p, y, r["operating"]["sensitivity_only1"])
    r["valid_marginal"] = bool(r["metrics"]["coverage_marginal"] >= VALID)
    r["valid_class1"] = bool(r["metrics"]["coverage_class1"] >= VALID)
    if blocks:
        r["blocks"] = block_coverage(sets, y)
    return r


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for i, e in enumerate(v):
                out.update(flat(e, f"{prefix}{k}[{i}]."))
    return out


def summarize(per_seed):
    keys = sorted({k for r in per_seed for k in flat(r)})
    out = {}
    for k in keys:
        vals = [flat(r).get(k) for r in per_seed]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}
    return out


def main():
    t0 = time.time()
    mdf = K.mimic_cohort()
    xdf, _a = K.mcmed_cohort()
    xrow = xdf["elig_primary"].values.astype(bool)
    x = xdf[xrow].reset_index(drop=True)
    y_x = x["H"].values.astype(int)

    def mimic_rows(role):
        rows = np.where((mdf["split_role"] == role).values & mdf["elig_primary_H"].values.astype(bool))[0]
        d = mdf.iloc[rows]
        order = np.lexsort((d["intime"].values.astype("datetime64[ns]").astype(np.int64), d["approx_real_year"].values))
        return rows[order]

    R = {r: mimic_rows(r) for r in ("cs", "fc", "test")}
    yM = {r: mdf["H_T"].values[R[r]].astype(int) for r in R}
    res = {"alpha": ALPHA, "valid_threshold": VALID, "model": "hy (Hybrid GRU-D without comorbidity count)",
           "n": {"mimic_cs": int(len(R["cs"])), "mimic_fc": int(len(R["fc"])), "mimic_test": int(len(R["test"])), "mcmed": int(len(y_x))},
           "positives": {"mimic_cs": int(yM["cs"].sum()), "mimic_fc": int(yM["fc"].sum()), "mimic_test": int(yM["test"].sum()), "mcmed": int(y_x.sum())},
           "class1_feasible_on_mimic_fc": RC.feasibility(int(yM["fc"].sum()), ALPHA), "seeds": {}}
    per = {"static_mimic_test": [], "static_mcmed": [], "local_recal_mcmed": [], "online_mcmed": [], "online_mimic_test": []}
    for s in SEEDS:
        z = np.load(os.path.join(K.PRED_NC, f"hy_seed{s}.npz"))
        pm, px_all = z["m"], z["x"]
        assert np.array_equal(z["x_sid"], xdf["stay_id"].values)
        p = {r: pm[R[r]] for r in R}
        p_x = px_all[xrow]
        # ---- (i) static, calibrated on MIMIC fc (H labels)
        rec = {}
        for tag, (pe, ye) in (("mimic_test", (p["test"], yM["test"])), ("mcmed", (p_x, y_x))):
            r_ = {}
            sets, _q = RC.static_lac_sets(p["fc"], yM["fc"], pe, ALPHA); r_["static_lac"] = report(sets, pe, ye)
            sets, _q = RC.mondrian_static_sets(p["fc"], yM["fc"], pe, ALPHA); r_["static_mondrian_lac"] = report(sets, pe, ye)
            per["static_" + tag].append(r_)
            rec["static_" + tag] = r_
        # ---- (ii) local recalibration on MC-MED: 20% calibration part, 80% evaluation
        cal = x[f"cal_s{s}"].values.astype(bool)
        pc, yc, pe, ye = p_x[cal], y_x[cal], p_x[~cal], y_x[~cal]
        r_ = {"calibration_part": {"n": int(cal.sum()), "positives": int(yc.sum()), "class1_feasible": RC.feasibility(int(yc.sum()), ALPHA)},
              "evaluation_part": {"n": int((~cal).sum()), "positives": int(ye.sum())}}
        sets, _q = RC.static_lac_sets(pc, yc, pe, ALPHA); r_["static_lac_recalibrated"] = report(sets, pe, ye)
        sets, _q = RC.mondrian_static_sets(pc, yc, pe, ALPHA); r_["static_mondrian_lac_recalibrated"] = report(sets, pe, ye)
        per["local_recal_mcmed"].append(r_)
        rec["local_recal_mcmed"] = r_
        # ---- (iii) online across the site change (MC-MED in a random order) and the MIMIC-test reference
        perm = np.random.default_rng(s).permutation(len(p_x))
        for tag, (pe, ye) in (("online_mcmed", (p_x[perm], y_x[perm])), ("online_mimic_test", (p["test"], yM["test"]))):
            r_ = {}
            sets, q, lr = RC.eci_marginal_sets(p["cs"], yM["cs"], p["fc"], yM["fc"], pe, ye, ALPHA)
            r_["eci_sets"] = report(sets, pe, ye, blocks=True); r_["eci_sets"]["lr"] = float(lr)
            sets, q, lr, fell = RC.mondrian_eci_sets_run(p["cs"], yM["cs"], p["fc"], yM["fc"], pe, ye, ALPHA)
            r_["mondrian_eci"] = report(sets, pe, ye, q, blocks=True); r_["mondrian_eci"]["lr"] = float(lr); r_["mondrian_eci"]["guard_fell_back"] = bool(fell)
            sets, q = RC.mondrian_recal_sets(p["fc"], yM["fc"], pe, ye, ALPHA, 10000)
            r_["mondrian_recal_w10k"] = report(np.asarray(sets, bool), pe, ye, blocks=True)
            per[tag].append(r_)
            rec[tag] = r_
        res["seeds"][str(s)] = rec
        print("seed", s, {k: round(v["static_lac"]["metrics"]["coverage_marginal"], 4) for k, v in ((t, rec["static_" + t]) for t in ("mimic_test", "mcmed"))},
              "online mcmed cov", {m: round(rec["online_mcmed"][m]["metrics"]["coverage_marginal"], 4) for m in ("eci_sets", "mondrian_eci", "mondrian_recal_w10k")},
              round((time.time() - t0) / 60, 1), "min", flush=True)
    res["summary_over_seeds"] = {k: summarize(v) for k, v in per.items()}
    res["seconds"] = round(time.time() - t0, 1)
    C.dump(res, "phase3", "p3_5_conformal.json")
    print("done", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
