"""
Added analysis (pre-submission critique item B3): how much new physiological information exists at the 2 h landmark once the copy of the triage measurement
is set aside. For the stays eligible at the 2 h landmark: the share with at least one ED vital-sign row charted in [arrival, arrival + 2 h] that is not the
copy of triage, by period and by approximate calendar year, and the median number of such rows. The copy rule is that of p2_19: the first ED vital-sign row
of the stay counts as repeating triage when at least three of heart rate, respiratory rate, oxygen saturation, systolic and diastolic pressure are recorded
in both and all of them are equal (raw values).
Hypothesis stated before running: in the test period most eligible stays still have at least one non-copied ED row by 2 h (the de-duplicated refit kept a
gain of the 2 h trees over the arrival trees), but fewer than the 99.9% with any ED row. Counts and shares only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import m2_build_irregular_cohort as bic  # noqa: E402

VIT5 = ["heartrate", "resprate", "o2sat", "sbp", "dbp"]


def main():
    df = P.load_cohort("h2", "primary")[["stay_id", "split_role", "intime", "approx_real_year"]].copy()
    vs = pd.read_csv(os.path.join(bic.MIMIC_ED_PATH, "vitalsign.csv"), usecols=["stay_id", "charttime"] + VIT5)
    vs = vs[vs["stay_id"].isin(df["stay_id"])].copy()
    vs["charttime"] = pd.to_datetime(vs["charttime"])
    vs = vs.merge(df[["stay_id", "intime"]], on="stay_id")
    vs["delay_h"] = (vs["charttime"] - vs["intime"]).dt.total_seconds() / 3600.0
    vs = vs.sort_values(["stay_id", "charttime"], kind="mergesort")
    first = vs.groupby("stay_id", as_index=False).first()
    tri = pd.read_csv(os.path.join(bic.MIMIC_ED_PATH, "triage.csv"), usecols=["stay_id"] + VIT5)
    m = first.merge(tri, on="stay_id", suffixes=("_ed", "_tri"))
    both = np.column_stack([(m[f"{v}_ed"].notna() & m[f"{v}_tri"].notna()).values for v in VIT5])
    eq = np.column_stack([(m[f"{v}_ed"] == m[f"{v}_tri"]).values for v in VIT5])
    m["copy"] = (both.sum(1) >= 3) & (eq | ~both).all(1)
    m["copy_in_window"] = m["copy"] & (m["delay_h"] >= 0) & (m["delay_h"] <= 2.0)
    in_win = vs[(vs["delay_h"] >= 0) & (vs["delay_h"] <= 2.0)].groupby("stay_id").size().rename("rows_by_L")
    df = df.merge(in_win, left_on="stay_id", right_index=True, how="left").merge(m[["stay_id", "copy_in_window"]], on="stay_id", how="left")
    df["rows_by_L"] = df["rows_by_L"].fillna(0).astype(int)
    df["copy_in_window"] = df["copy_in_window"].fillna(False).astype(bool)
    df["genuine_by_L"] = df["rows_by_L"] - df["copy_in_window"].astype(int)
    df["period"] = np.where(df["split_role"] == "test", "test", "train")

    def summ(d):
        g = d["genuine_by_L"]
        return {"stays": int(len(d)), "any_ed_row_by_L_share": float((d["rows_by_L"] > 0).mean()),
                "copy_by_L_share": float(d["copy_in_window"].mean()), "genuine_row_by_L_share": float((g > 0).mean()),
                "genuine_rows_by_L_median": float(np.median(g)), "genuine_rows_by_L_median_among_stays_with_one": float(np.median(g[g > 0])) if (g > 0).any() else None}

    res = {"n_stays": int(len(df)), "by_period": {k: summ(d) for k, d in df.groupby("period")},
           "by_year": {str(int(k)): summ(d) for k, d in df.groupby("approx_real_year")}}
    for k, v in list(res["by_period"].items()) + list(res["by_year"].items()):
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    C.dump(res, "phase2", "p2_31_genuine_measurement_by_L.json")


if __name__ == "__main__":
    main()
