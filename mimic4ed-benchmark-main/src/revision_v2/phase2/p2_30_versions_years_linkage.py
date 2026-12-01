"""
Added analysis (pre-submission critique items B2 and B6).
B6, linkage across module versions: the cohort uses ED module 2.2 with hospital module 3.1. For the stays eligible at the 2 h landmark, the share whose
patient is in hosp/patients, the share of stays with a linked hadm_id whose admission is in hosp/admissions with the same subject_id, and, as a check that
both modules share the date shift of each patient, the agreement of the admission's ED registration time (admissions.edregtime) with edstays.intime.
B2, calendar-year resolution: approx_real_year = start(anchor_year_group) + (event year - anchor_year) (m2_hybrid_common._load_real_time_lookup). The
patient's real anchor year lies anywhere in its three-year group, so the real year of a stay lies in [assigned, assigned + 2]. Stays are tabulated by
assigned year with that implied range, by anchor-year group, and against the documented coverage of MIMIC-IV-ED (2011 to 2019).
Hypotheses stated before running: (B6) every linked admission is found, with edregtime equal to intime for nearly all; (B2) the 2009 and 2010 rows are
stays whose real year is 2011 or 2012 assigned two years early, and the 2020 rows come from patients whose anchor-year group is 2017-2019 or later.
Counts and shares only.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import m2_build_irregular_cohort as bic  # noqa: E402
import m2_hybrid_common as H  # noqa: E402

DOC_FIRST, DOC_LAST = 2011, 2019


def main():
    df = P.load_cohort("h2", "primary")[["stay_id", "subject_id", "split_role", "intime", "outtime", "approx_real_year"]].copy()
    ed = pd.read_csv(os.path.join(bic.MIMIC_ED_PATH, "edstays.csv"), usecols=["stay_id", "subject_id", "hadm_id", "intime"])
    ed = ed.rename(columns={"subject_id": "ed_subject_id", "intime": "ed_intime"})
    df = df.merge(ed, on="stay_id", how="left")
    assert (df["ed_subject_id"] == df["subject_id"]).all()
    pat = pd.read_csv(os.path.join(H.MIMIC4_DIR, "hosp", "patients.csv"), usecols=["subject_id", "anchor_year", "anchor_year_group"])
    adm = pd.read_csv(os.path.join(H.MIMIC4_DIR, "hosp", "admissions.csv"), usecols=["hadm_id", "subject_id", "admittime", "edregtime"])
    adm = adm.rename(columns={"subject_id": "adm_subject_id"})
    res = {"n_stays": int(len(df)), "documented_ed_coverage": [DOC_FIRST, DOC_LAST]}
    # ---- B6 linkage
    linked = df[df["hadm_id"].notna()].merge(adm, on="hadm_id", how="left")
    found = linked["adm_subject_id"].notna()
    same_subj = found & (linked["adm_subject_id"] == linked["subject_id"])
    edr = pd.to_datetime(linked["edregtime"])
    intime = pd.to_datetime(linked["ed_intime"])
    has_edr = same_subj & edr.notna()
    gap_min = (edr - intime).dt.total_seconds().abs() / 60.0
    res["linkage"] = {
        "patients_found_share": float(df["subject_id"].isin(pat["subject_id"]).mean()),
        "stays_with_hadm_id": int(len(linked)), "stays_with_hadm_id_share": float(len(linked) / len(df)),
        "admission_found_share": float(found.mean()), "admission_same_subject_share": float(same_subj.mean()),
        "admissions_with_edregtime": int(has_edr.sum()),
        "edregtime_equals_intime_share": float((gap_min[has_edr] < 1.0).mean()),
        "edregtime_within_1h_share": float((gap_min[has_edr] <= 60.0).mean()),
        "edregtime_gap_minutes_q50_q99": [float(np.percentile(gap_min[has_edr], 50)), float(np.percentile(gap_min[has_edr], 99))],
    }
    # ---- B2 calendar years
    d = df.merge(pat, on="subject_id", how="left")
    d["grp_start"] = d["anchor_year_group"].str.slice(0, 4).astype(int)
    d["offset"] = pd.to_datetime(d["intime"]).dt.year - d["anchor_year"]
    chk = d["grp_start"] + d["offset"]
    assert (chk == d["approx_real_year"]).all(), "recomputed year differs from approx_real_year -- STOP"
    d["lo"], d["hi"] = d["approx_real_year"], d["approx_real_year"] + 2
    by_year = {}
    for y, g in d.groupby("approx_real_year"):
        by_year[str(int(y))] = {"stays": int(len(g)), "implied_real_year_range": [int(y), int(y) + 2],
                                "anchor_year_group": {k: int(v) for k, v in g["anchor_year_group"].value_counts().items()},
                                "offset_counts": {str(int(k)): int(v) for k, v in g["offset"].value_counts().sort_index().items()}}
    res["by_assigned_year"] = by_year
    res["max_error_years"] = 2
    res["stays_assigned_before_doc_first"] = int((d["approx_real_year"] < DOC_FIRST).sum())
    res["stays_assigned_before_doc_first_but_range_reaches_it"] = int(((d["approx_real_year"] < DOC_FIRST) & (d["hi"] >= DOC_FIRST)).sum())
    res["stays_assigned_after_doc_last"] = int((d["approx_real_year"] > DOC_LAST).sum())
    res["stays_whose_whole_range_is_after_doc_last"] = int((d["lo"] > DOC_LAST).sum())
    res["stays_whose_whole_range_is_before_doc_first"] = int((d["hi"] < DOC_FIRST).sum())
    late = d[d["approx_real_year"] > DOC_LAST]
    res["after_doc_last_detail"] = {"anchor_year_group": {k: int(v) for k, v in late["anchor_year_group"].value_counts().items()},
                                    "offset_counts": {str(int(k)): int(v) for k, v in late["offset"].value_counts().sort_index().items()},
                                    "split_role": {k: int(v) for k, v in late["split_role"].value_counts().items()}}
    # the cut: training period = assigned year <= 2016; how far could the two periods overlap in real time?
    tr, te = d[d["split_role"] != "test"], d[d["split_role"] == "test"]
    res["period_assigned_year_range"] = {"train": [int(tr["approx_real_year"].min()), int(tr["approx_real_year"].max())],
                                         "test": [int(te["approx_real_year"].min()), int(te["approx_real_year"].max())]}
    first_test = int(te["approx_real_year"].min())
    res["train_stays_whose_range_reaches_first_test_year"] = int((tr["hi"] >= first_test).sum())
    res["train_stays_whose_range_reaches_first_test_year_share"] = float((tr["hi"] >= first_test).mean())
    for k, v in res.items():
        print(k, v if k != "by_assigned_year" else "")
    for y, r in by_year.items():
        print(y, r["stays"], r["implied_real_year_range"], r["anchor_year_group"], r["offset_counts"])
    C.dump(res, "phase2", "p2_30_versions_years_linkage.json")


if __name__ == "__main__":
    main()
