"""
Added analysis (pre-submission critique item B4, and the missing AUPRC values of the arrival rows of the shortcut table): a nested decomposition of
the end-of-stay discrimination within one model class. p2_20 compared logistic regressions on arrival information (Arr) and on arrival information with
workflow quantities (Arr+W) with Hybrid GRU-D (0.937), so the last step mixed vital-sign values with a change of model class. Here logistic regression is
also fitted with summaries of the vital-sign values of the retained ED rows (V: mean, minimum, maximum and last value per vital sign, median-imputed with
a missing indicator when a vital sign has no ED value), giving the nested sequence Arr -> Arr+W -> Arr+W+V, and Arr+V for the order-reversed step.
Hypothesis stated before running: Arr+W+V reaches an AUROC between Arr+W (0.911) and Hybrid GRU-D (0.937), and V adds a clear increment over Arr+W.
Arr, Arr+duration and Arr+W are refitted with the protocol of p2_20 (same frames, features, regularization grid and selection on validation AUROC); logistic
regression is deterministic, so their AUROCs must equal those of p2_20 (asserted). AUPRC is added for every model. 1,000 patient-cluster bootstrap
resamples, paired across models. Aggregates only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv2_common as C  # noqa: E402
import p1_2_shortcuts as S  # noqa: E402
import p2_20_arrival_increment as A20  # noqa: E402


def vital_summaries(split_name, stay_ids):
    values, obs, pad, delta, th = C.sequences(split_name, stay_ids)
    ed_obs = (obs[:, 1:, :] > 0) & (pad[:, 1:, None] > 0)
    v = values[:, 1:, :].astype(float)
    f = {}
    n_rows = ed_obs.shape[1]
    for i, name in enumerate(S.VITALS):
        m = ed_obs[:, :, i]
        x = np.where(m, v[:, :, i], np.nan)
        has = m.any(1)
        with np.errstate(all="ignore"):
            f[f"ed_mean_{name}"] = np.nanmean(x, 1)
            f[f"ed_min_{name}"] = np.nanmin(np.where(has[:, None], x, 0.0), 1)
            f[f"ed_max_{name}"] = np.nanmax(np.where(has[:, None], x, 0.0), 1)
        last_idx = n_rows - 1 - np.argmax(m[:, ::-1], axis=1)
        f[f"ed_last_{name}"] = np.where(has, v[np.arange(len(v)), last_idx, i], np.nan)
        f[f"ed_none_{name}"] = (~has).astype(float)
        for k in ("mean", "min", "max", "last"):
            f[f"ed_{k}_{name}"] = np.where(has, f[f"ed_{k}_{name}"], np.nan)
    return pd.DataFrame(f)


def main():
    fr = C.load_frames()
    fit, val, te = fr["fit"], fr["val"], fr["test"]
    names = (("fit", fit, "train_v2"), ("val", val, "train_v2"), ("test", te, "test_v2"))
    W = {k: S.build(d, n) for k, d, n in names}
    A = {k: A20.arrival(d, n) for k, d, n in names}
    V = {k: vital_summaries(n, d["stay_id"].values).set_index(d.index) for k, d, n in names}
    vcols = [c for c in V["fit"].columns if not c.startswith("ed_none_")]
    med = V["fit"][vcols].median()
    for k in V:
        V[k][vcols] = V[k][vcols].fillna(med)                  # medians from the fitting subset only
    wcols = S.GROUPS["A_only"]
    sets = {
        "Arr": lambda k: A[k],
        "Arr+duration": lambda k: pd.concat([A[k], W[k][["duration_h", "log1p_duration_h"]]], axis=1),
        "Arr+W": lambda k: pd.concat([A[k], W[k][wcols]], axis=1),
        "Arr+V": lambda k: pd.concat([A[k], V[k]], axis=1),
        "Arr+W+V": lambda k: pd.concat([A[k], W[k][wcols], V[k]], axis=1),
    }
    yf, yv, yt = (d["outcome_critical"].astype(int).values for d in (fit, val, te))
    boot = C.ClusterBoot(te["subject_id"].values, B=1000)
    prev = json.load(open(os.path.join(C.RES, "phase2", "p2_20_arrival_increment.json")))["models"]
    res = {"n_test": int(len(yt)), "positives": int(yt.sum()), "models": {}, "differences": {}}
    draws = {}
    for name, f in sets.items():
        sc, info = S.fit_eval(f("fit").values, yf, f("val").values, yv, f("test").values)
        pa, da = C.boot_metric(yt, sc, boot, "auroc")
        pp, dp = C.boot_metric(yt, sc, boot, "auprc")
        if name in prev:
            assert abs(pa - prev[name]["auroc"]) < 1e-9, f"{name}: AUROC differs from p2_20 ({pa} vs {prev[name]['auroc']}) -- STOP"
        draws[name] = (pa, da)
        res["models"][name] = {"n_features": int(f("fit").shape[1]), **info, "auroc": pa, "auroc_ci95": C.pct_ci(da), "auprc": pp, "auprc_ci95": C.pct_ci(dp),
                               "reproduces_p2_20": name in prev}
        print(name, round(pa, 4), C.pct_ci(da), "AUPRC", round(pp, 4), flush=True)
    for a, b in (("Arr+W+V", "Arr+W"), ("Arr+V", "Arr"), ("Arr+W+V", "Arr+V"), ("Arr+W", "Arr")):
        diff = draws[a][1] - draws[b][1]
        res["differences"][f"{a} minus {b}"] = {"delta": draws[a][0] - draws[b][0], "ci95": C.pct_ci(diff)}
        print(a, "minus", b, round(draws[a][0] - draws[b][0], 4), C.pct_ci(diff), flush=True)
    C.dump(res, "phase2", "p2_29_arrival_nested.json")


if __name__ == "__main__":
    main()
