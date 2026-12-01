"""
Phase 3.0 -- MIMIC-IV side of the external-validation outcome H (EXTERNAL_VALIDATION_SPEC.md, D1, D1a).

H = direct ED-to-ICU admission with event time in (L, L + 24 h], L = arrival (ED intime) + 2 h; death is not part of H.
Rules written in the spec before any outcome analysis:
  rule T (recommended): in hosp/transfers, the first care unit after the ED row (non-ED, non-discharge rows ordered by intime, transfer_id) is an ICU unit
                        (unit list of icustays.first_careunit). Any non-ICU unit, or an unknown/empty unit, first means "not direct".
  rule F (fallback, reported next to T): the first ICU stay of the admission begins in [ED intime, ED outtime + 1 h]; ICU intimes before ED outtime and before
                        ED intime are counted.
  benchmark: outcome_icu_transfer_12h (first ICU stay, ICU intime minus ED outtime <= 12 h, no lower bound, intervening units not checked).
Event time of H: admissions.admittime of the linked admission (primary, matches the MC-MED admission-order time); ICU intime (secondary, arrival);
ED departure (sensitivity analysis).
Cohort: the paper's 2 h landmark eligible stays (lm_eligible: present at L, no ICU or death at or before L), then stays whose admission time is at or before L
are excluded for the primary version (the MC-MED rule "no admit time at or before L"). The paper's eligibility is stricter than the MC-MED one (it also drops
deaths and non-direct ICU stays at or before L); the number of stays that differ is reported.

Writes row-level labels to data/revision_v2/phase3/ (untracked, never printed) and aggregates only to results/revision_v2/phase3/p3_0_mimic_h.json.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rv2_common as C  # noqa: E402

ROOT = C.ROOT
OUTD = os.path.join(C.DATA, "revision_v2")
P3D = os.path.join(OUTD, "phase3")
HOSP = os.path.join(ROOT, "mimic4_full", "hosp")
ICU = os.path.join(ROOT, "mimic4_full", "icu")
HORIZON_H = 24.0


def q(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = pd.Series(x).dropna()
    return {str(k): float(np.quantile(x, k)) for k in qs} if len(x) else {}


def main():
    os.makedirs(P3D, exist_ok=True)
    h2 = pd.read_csv(os.path.join(OUTD, "h2_cohort.csv"), parse_dates=["intime", "outtime"])
    h2 = h2[h2["lm_eligible"]].copy()
    master = pd.read_csv(os.path.join(C.DATA, "master_dataset.csv"),
                         usecols=["stay_id", "hadm_id", "admittime", "intime_icu", "outcome_icu_transfer_12h"], parse_dates=["admittime", "intime_icu"])
    d = h2.merge(master, on="stay_id", how="left", validate="one_to_one")
    assert len(d) == len(h2)
    L = d["intime"] + pd.Timedelta(hours=2)
    Hh = L + pd.Timedelta(hours=HORIZON_H)

    # ---- ICU unit list and rule T
    icu = pd.read_csv(os.path.join(ICU, "icustays.csv"), usecols=["hadm_id", "first_careunit", "intime"], parse_dates=["intime"])
    units_literal = sorted(icu["first_careunit"].dropna().unique().tolist())
    # The literal list of icustays.first_careunit values also holds floor, step-down and PACU units (ICU stays logged under a floor unit), which would make
    # admissions to Medicine or Med/Surg "direct ICU". The spec itself says step-down and ward units make an admission not direct, so rule T uses the
    # intensive and coronary care units of that list (clarification logged as DEVIATIONS P2-56; the literal-list count is reported for transparency).
    icu_units = [u for u in units_literal if ("Intensive Care Unit" in u or "Coronary Care Unit" in u or "SICU" in u)]
    tr = pd.read_csv(os.path.join(HOSP, "transfers.csv.gz"), usecols=["hadm_id", "transfer_id", "eventtype", "careunit", "intime"], parse_dates=["intime"])
    tr = tr[tr["hadm_id"].isin(d["hadm_id"].dropna().unique())]
    n_hadm_with_transfers = int(tr["hadm_id"].nunique())
    inpt = tr[~tr["eventtype"].isin(["ED", "discharge"])].sort_values(["hadm_id", "intime", "transfer_id"])
    first = inpt.groupby("hadm_id", sort=False).head(1).set_index("hadm_id")
    unit_first = d["hadm_id"].map(first["careunit"])
    has_first_row = d["hadm_id"].isin(first.index)
    unknown_unit = has_first_row & unit_first.isna()
    direct_T = has_first_row & unit_first.isin(icu_units)
    direct_T_literal = has_first_row & unit_first.isin(units_literal)
    first_nonicu_known = has_first_row & unit_first.notna() & ~unit_first.isin(icu_units)

    # ---- first ICU stay of the admission (rule F, benchmark)
    icu1 = icu.sort_values("intime").groupby("hadm_id").head(1).set_index("hadm_id")["intime"]
    icu_in = d["hadm_id"].map(icu1)
    before_ed_out = icu_in.notna() & (icu_in < d["outtime"])
    before_ed_in = icu_in.notna() & (icu_in < d["intime"])
    direct_F = icu_in.notna() & (icu_in >= d["intime"]) & (icu_in <= d["outtime"] + pd.Timedelta(hours=1))
    bench = d["outcome_icu_transfer_12h"].astype(bool) & icu_in.notna()

    adm = d["admittime"]
    in_win = lambda t: t.notna() & (t > L) & (t <= Hh)  # noqa: E731
    adm_le_L = adm.notna() & (adm <= L)

    out = d[["stay_id", "subject_id", "split_role"]].copy()
    out["elig_primary_H"] = ~(direct_T & adm_le_L)
    out["H_T"] = (direct_T & in_win(adm)).astype(int)
    out["H_T_icu_arrival"] = (direct_T & in_win(icu_in)).astype(int)
    out["elig_primary_H_F"] = ~(direct_F & adm_le_L)
    out["H_F"] = (direct_F & in_win(adm)).astype(int)
    out["H_bench_icu_intime"] = (bench & in_win(icu_in)).astype(int)
    out["H_T_departure"] = (direct_T & in_win(d["outtime"])).astype(int)
    out["admit_minus_L_h"] = (adm - L).dt.total_seconds() / 3600.0
    out.to_csv(os.path.join(P3D, "mimic_h_labels.csv"), index=False)

    res = {"horizon_h": HORIZON_H, "icu_unit_list_first_careunit_literal": units_literal, "icu_units_used_rule_T": icu_units,
           "direct_icu_under_literal_list_not_used": int(direct_T_literal.sum()), "cohort_stays_paper_h2_eligible": int(len(d)),
           "hadm_missing": int(d["hadm_id"].isna().sum()), "hadm_with_transfer_rows": n_hadm_with_transfers,
           "rule_T": {"stays_with_a_first_inpatient_row": int(has_first_row.sum()), "first_unit_unknown_or_empty_not_direct": int(unknown_unit.sum()),
                      "first_unit_known_non_icu_not_direct": int(first_nonicu_known.sum()), "direct_icu": int(direct_T.sum())},
           "rule_F": {"direct_icu": int(direct_F.sum()), "icu_intime_before_ed_outtime": int(before_ed_out.sum()),
                      "icu_intime_before_ed_intime_excluded_inconsistent": int(before_ed_in.sum())},
           "benchmark_icu_transfer_12h_positives_in_cohort": int(d["outcome_icu_transfer_12h"].astype(bool).sum()),
           "direct_T_and_F_agree": int((direct_T == direct_F).sum()), "direct_T_not_F": int((direct_T & ~direct_F).sum()), "direct_F_not_T": int((direct_F & ~direct_T).sum()),
           "admit_le_L_among_direct_T_excluded_from_H_primary": int((direct_T & adm_le_L).sum()),
           "paper_primary_y_positives_in_cohort": int(d["y_primary"].sum()), "roles": {}}
    for r in ("fit", "val", "cs", "fc", "test", "ALL"):
        m = np.ones(len(d), bool) if r == "ALL" else (d["split_role"] == r).values
        e = out["elig_primary_H"].values & m
        res["roles"][r] = {"stays_paper_eligible": int(m.sum()), "stays_H_eligible": int(e.sum()),
                           "H_T_positives": int(out.loc[e, "H_T"].sum()), "H_T_prevalence": float(out.loc[e, "H_T"].mean()) if e.sum() else None,
                           "H_F_positives": int(out.loc[e & out["elig_primary_H_F"].values, "H_F"].sum()),
                           "H_T_icu_arrival_positives": int(out.loc[e, "H_T_icu_arrival"].sum()),
                           "H_benchmark_rule_positives": int(out.loc[e, "H_bench_icu_intime"].sum()),
                           "H_T_departure_positives": int(out.loc[m, "H_T_departure"].sum()),
                           "paper_primary_positives": int(d.loc[m, "y_primary"].sum())}
    pos = (out["H_T"] == 1).values
    res["comparability_H_T_positives_all_roles"] = {
        "n": int(pos.sum()), "hours_arrival_to_admit_order": q(((adm - d["intime"]).dt.total_seconds() / 3600.0)[pos]),
        "esi_share": {str(k): float(v) for k, v in d.loc[pos, "triage_acuity"].value_counts(normalize=True).sort_index().items()},
        "age_quantiles": q(d.loc[pos, "age"], (0.05, 0.25, 0.5, 0.75, 0.95))}
    dm = direct_T.values
    res["event_time_distributions_direct_T"] = {
        "admittime_minus_ed_outtime_h": q(((adm - d["outtime"]).dt.total_seconds() / 3600.0)[dm]),
        "icu_intime_minus_admittime_h": q(((icu_in - adm).dt.total_seconds() / 3600.0)[dm])}
    path = C.dump(res, "phase3", "p3_0_mimic_h.json")
    print("units literal/used:", len(units_literal), len(icu_units), "direct T/F/bench:", int(direct_T.sum()), int(direct_F.sum()), res["benchmark_icu_transfer_12h_positives_in_cohort"], flush=True)
    for r, v in res["roles"].items():
        print(r, v, flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
