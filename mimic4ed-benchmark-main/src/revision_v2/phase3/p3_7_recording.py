"""
Phase 3.7 -- recording practice and case mix of the two evaluation cohorts, computed with the same rules on the same kind of 2 h tensors (the paper's own rule for a
copied first row: at least three of heart rate, respiratory rate, oxygen saturation, systolic and diastolic pressure recorded in both the triage slot and the first
ED slot, and every comparable pair equal). Cohorts: MIMIC test, H-eligible stays; MC-MED, eligible visits. Aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as K  # noqa: E402
C = K.C

CMP = [1, 2, 3, 4, 5]


def stats(values, obs, pad, age, sex, acuity):
    n = len(pad)
    n_ed = pad[:, 1:].sum(axis=1)
    both = (obs[:, 0, :][:, CMP] > 0) & (obs[:, 1, :][:, CMP] > 0) & (pad[:, 1] > 0)[:, None]
    eq = np.isclose(values[:, 0, :][:, CMP], values[:, 1, :][:, CMP], rtol=0, atol=1e-6)
    flag = (both.sum(1) >= 3) & (eq | ~both).all(1)
    comparable = both.sum(1) >= 3
    genuine = (n_ed - flag.astype(float)) >= 1
    return {"n": int(n), "share_no_ed_rows_by_2h": float((n_ed == 0).mean()), "median_ed_rows": float(np.median(n_ed)),
            "share_first_ed_row_repeats_triage": float(flag.mean()), "share_first_row_comparable": float(comparable.mean()),
            "share_first_row_repeats_triage_among_comparable": float(flag[comparable].mean()) if comparable.any() else None,
            "share_with_a_non_copy_ed_measurement_by_2h": float(genuine.mean()),
            "age_median": float(np.median(age)), "age_q25": float(np.quantile(age, 0.25)), "age_q75": float(np.quantile(age, 0.75)),
            "female_share": float((np.asarray(sex) == 0).mean()),
            "esi_share": {str(int(k)): float(v) for k, v in pd.Series(acuity).value_counts(normalize=True).sort_index().items()},
            "esi_1_or_2_share": float((np.asarray(acuity) <= 2).mean())}


def main():
    mdf = K.mimic_cohort()
    mv, mo, mp, md, mth = K.mimic_arrays(mdf)
    m = ((mdf["split_role"] == "test") & mdf["elig_primary_H"].astype(bool)).values
    xdf, (xv, xo, xp, xd, xth) = K.mcmed_cohort()
    x = xdf["elig_primary"].values.astype(bool)
    res = {"mimic_test": stats(mv[m], mo[m], mp[m], mdf.loc[m, "age"].values, mdf.loc[m, "sex"].values, mdf.loc[m, "triage_acuity"].values),
           "mcmed": stats(xv[x], xo[x], xp[x], xdf.loc[x, "age"].values, xdf.loc[x, "sex"].values, xdf.loc[x, "triage_acuity"].values)}
    C.dump(res, "phase3", "p3_7_recording.json")
    for k, v in res.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "esi_share"})


if __name__ == "__main__":
    main()
