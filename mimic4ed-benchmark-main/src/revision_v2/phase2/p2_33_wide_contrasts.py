"""
Added sensitivity analysis (B5), step 2: the pre-specified contrasts C1 and C2 recomputed on the models selected from the wider tuning grids
(TUNING_BUDGET_WIDE.md; selections in p2_32_wide_grid_e2e.json and p2_32_wide_grid_classical.json).
Same machinery as p2_4_contrasts.py: seed-wise paired patient-cluster bootstrap (10,000 resamples, the same draws), seed-averaged difference, two-sided
bootstrap p, Holm over the same five contrasts with C3 to C5 carried over unchanged from the primary analysis (their models were not re-tuned; the raw
p-values come from p2_4_contrasts.json), and the significance rule (Holm-adjusted p < 0.05 and all five per-seed 95% intervals exclude zero).
Hypothesis stated before running (see TUNING_BUDGET_WIDE.md): each model moves by less than the C1 margin (0.0033) so C1 keeps its sign; a reversal is
possible because the primary recurrent configuration sat at a grid corner.
Reports: AUROC (seed mean, seed SD, bootstrap interval) of the three wide-grid models, C1 and C2 with the primary-analysis values beside them, and whether the
sign or significance status changed. Aggregates only; scores are read from the stored *_wide predictions.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
from p2_4_contrasts import B_MAIN, scores_for  # noqa: E402

WIDE = [("logreg", "h2_logreg_wide", [42]), ("xgboost_timing", "h2_xgboost_timing_wide", C.SEEDS), ("hybrid_e2e", "h2_hybrid_e2e_wide", C.SEEDS)]
CONTRASTS = [("C1", "hybrid_e2e", "xgboost_timing"), ("C2", "hybrid_e2e", "logreg")]


def main():
    prim = json.load(open(os.path.join(C.RES, "phase2", "p2_4_contrasts.json")))
    pc = {cid: prim["landmarks"]["triage" if cid == "C5" else "h2"]["contrasts"][cid] for cid in ("C1", "C2", "C3", "C4", "C5")}
    pm = prim["landmarks"]["h2"]["models"]
    df = P.load_cohort("h2", "primary")
    te = P.role(df, "test")
    y = te["y"].values.astype(int)
    boot = C.ClusterBoot(te["subject_id"].values, B=B_MAIN)
    S = {name: scores_for("h2", key, seeds, te) for name, key, seeds in WIDE}
    sc = {(n, s): C.Scorer(y, v) for n, d in S.items() for s, v in d.items()}
    point = {k: v.auroc() for k, v in sc.items()}
    draws = {k: np.empty(B_MAIN) for k in sc}
    for b, w in enumerate(boot.weights()):
        for k, v in sc.items():
            draws[k][b] = v.auroc(w)
    res = {"budget": "TUNING_BUDGET_WIDE.md", "bootstrap_resamples": B_MAIN, "n_test": int(len(y)), "positives": int(y.sum()), "models": {}, "contrasts": {}}
    for name, _key, seeds in WIDE:
        per = [point[(name, s)] for s in seeds]
        res["models"][name] = {"auroc_per_seed": per, "auroc_seed_mean": float(np.mean(per)), "auroc_seed_sd": float(np.std(per, ddof=1)) if len(per) > 1 else 0.0,
                               "auroc_bootstrap_ci95_of_seed_mean": C.pct_ci(np.mean([draws[(name, s)] for s in seeds], axis=0)),
                               "primary_analysis_auroc_seed_mean": pm[name]["auroc_seed_mean"],
                               "change_from_primary_analysis": float(np.mean(per) - pm[name]["auroc_seed_mean"])}
    raw = {}
    for cid, a, b in CONTRASTS:
        per_seed, deltas = {}, []
        for s in C.SEEDS:
            sb = 42 if b == "logreg" else s
            d = draws[(a, s)] - draws[(b, sb)]
            deltas.append(d)
            ci = C.pct_ci(d)
            per_seed[s] = {"delta": point[(a, s)] - point[(b, sb)], "ci95": ci, "excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}
        mean_d = np.mean(deltas, axis=0)
        raw[cid] = {"a": a, "b": b, "per_seed": per_seed, "delta_seed_mean": float(np.mean([v["delta"] for v in per_seed.values()])),
                    "delta_seed_sd": float(np.std([v["delta"] for v in per_seed.values()], ddof=1)),
                    "delta_bootstrap_ci95_of_seed_mean": C.pct_ci(mean_d), "p_boot_two_sided": C.boot_p_two_sided(mean_d),
                    "all_seed_cis_exclude_zero": all(v["excludes_zero"] for v in per_seed.values())}
    ids = ["C1", "C2", "C3", "C4", "C5"]
    p_all = [raw[c]["p_boot_two_sided"] if c in raw else pc[c]["p_boot_two_sided"] for c in ids]
    adj = dict(zip(ids, C.holm(p_all)))
    for cid in ("C1", "C2"):
        raw[cid]["holm_adjusted_p"] = adj[cid]
        raw[cid]["significant"] = bool(adj[cid] < 0.05 and raw[cid]["all_seed_cis_exclude_zero"])
        raw[cid]["primary_analysis"] = {"delta_seed_mean": pc[cid]["delta_seed_mean"], "holm_adjusted_p": pc[cid]["holm_adjusted_p"], "significant": pc[cid]["significant"]}
        raw[cid]["trees_minus_hybrid_magnitude"] = float(-raw[cid]["delta_seed_mean"]) if cid == "C1" else None   # unsigned form for use inside a sentence
        raw[cid]["sign_changed"] = bool(np.sign(raw[cid]["delta_seed_mean"]) != np.sign(pc[cid]["delta_seed_mean"]))
        raw[cid]["significance_status_changed"] = bool(raw[cid]["significant"] != pc[cid]["significant"])
    res["contrasts"] = raw
    res["c3_to_c5_carried_over_from_primary"] = True
    C.dump(res, "phase2", "p2_33_wide_contrasts.json")
    for n, m in res["models"].items():
        print(n, round(m["auroc_seed_mean"], 4), "sd", round(m["auroc_seed_sd"], 4), m["auroc_bootstrap_ci95_of_seed_mean"], "change", round(m["change_from_primary_analysis"], 4))
    for cid in ("C1", "C2"):
        c = raw[cid]
        print(cid, c["a"], "-", c["b"], round(c["delta_seed_mean"], 4), c["delta_bootstrap_ci95_of_seed_mean"], "holm", round(c["holm_adjusted_p"], 4),
              "sig", c["significant"], "| primary", round(c["primary_analysis"]["delta_seed_mean"], 4), c["primary_analysis"]["significant"],
              "| sign changed", c["sign_changed"], "status changed", c["significance_status_changed"])


if __name__ == "__main__":
    main()
