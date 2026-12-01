"""
Phase 3.1 -- MC-MED cohort, outcome H and 2 h sequence tensors (EXTERNAL_VALIDATION_SPEC.md, D1, D1a, D3, D3a, D4).

Reads module2/data/visits.csv and module2/data/numerics.csv. Row-level derived files go to module2/data/mcmed_derived/ (git-ignored); only aggregates are
printed or written to results/revision_v2/phase3/p3_1_mcmed_cohort.json. No row is printed.

* L = Arrival_time + 2 h. Eligible (D4, counts reported in order): Departure_time and Arrival_time present, Departure_time after L, Triage_acuity present,
  Gender not "U" and present, ICU disposition with a missing admit time excluded (event time unknown), no ICU admit time at or before L.
* H (primary) = ED_dispo == "ICU" and Admit_time in (L, L + 24 h]. Death is not part of H.
  H_departure (sensitivity) = ED_dispo == "ICU" and Departure_time in (L, L + 24 h]; eligible: Departure_time after L only.
* Inputs: Chart rows of numerics.csv (HR, RR, SpO2, SBP, DBP, Temp in degrees Fahrenheit, Pain) with Arrival_time <= Time <= L, pivoted to charted sets on the exact
  timestamp; triage values from visits.csv (Triage_Temp is already degrees Celsius; no triage pain). Same cleaning (plausibility ranges) as the MIMIC pipeline and the
  repository's own sequence builder with 7 ED slots.
* 20% / 80% patient-level calibration/evaluation splits for five fixed seeds (D7 ii) are written as columns of the cohort file.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import rv2_common as C  # noqa: E402
from mcmed_harmonize import map_sex, parse_acuity, to_celsius  # noqa: E402
from phase2.p2_1_cohorts import build_h2_sequences  # noqa: E402
from helpers import remove_outliers  # noqa: E402
from m2_hybrid_common import VITALS_VALID_RANGE  # noqa: E402

M2 = os.path.abspath(os.path.join(C.ROOT, ".."))
VISITS = os.path.join(M2, "data", "visits.csv")
NUMERICS = os.path.join(M2, "data", "numerics.csv")
DERIVED = os.path.join(M2, "data", "mcmed_derived")
VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
MEASURE_TO_VITAL = {"Temp": "temperature", "HR": "heartrate", "RR": "resprate", "SpO2": "o2sat", "SBP": "sbp", "DBP": "dbp", "Pain": "pain"}
T_ED = 7
HORIZON_H = 24.0
SPLIT_SEEDS = C.SEEDS


def q(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    x = pd.Series(x).dropna()
    return {str(k): float(np.quantile(x, k)) for k in qs} if len(x) else {}


def main():
    t0 = time.time()
    os.makedirs(DERIVED, exist_ok=True)
    v = pd.read_csv(VISITS, low_memory=False)
    res = {"visits_rows": int(len(v)), "patients": int(v["MRN"].nunique())}
    for c in ("Arrival_time", "Departure_time", "Admit_time"):
        v[c] = pd.to_datetime(v[c], utc=True, errors="coerce").dt.tz_localize(None)
    v = v.rename(columns={"CSN": "stay_id", "Arrival_time": "intime", "Departure_time": "outtime"})
    L = v["intime"] + pd.Timedelta(hours=2)
    Hh = L + pd.Timedelta(hours=HORIZON_H)

    # ---- D3a variables
    v["sex_num"], n_sex_excl = map_sex(v["Gender"])
    v["acuity_num"], n_acu_excl = parse_acuity(v["Triage_acuity"])
    icu = v["ED_dispo"].eq("ICU")

    # ---- D4 exclusions in order
    ex = {}
    keep = pd.Series(True, index=v.index)

    def step(name, bad):
        nonlocal keep
        ex[name] = int((keep & bad).sum())
        keep &= ~bad

    step("age_under_18", v["Age"] < 18)
    step("arrival_or_departure_missing", v["intime"].isna() | v["outtime"].isna())
    step("departure_not_after_landmark", ~(v["outtime"] > L))
    step("triage_acuity_missing", v["acuity_num"].isna())
    step("gender_U_or_missing", v["sex_num"].isna())
    step("icu_disposition_without_admit_time", icu & v["Admit_time"].isna())
    step("icu_admit_time_at_or_before_landmark", icu & (v["Admit_time"] <= L))
    res["exclusions_in_order"] = ex
    res["n_present_at_landmark_before_other_exclusions"] = int((v["outtime"] > L).sum())
    res["sex_u_or_missing_total_in_file"] = n_sex_excl
    res["acuity_missing_total_in_file"] = n_acu_excl
    res["icu_dispositions_total"] = int(icu.sum())
    res["icu_admit_time_at_or_before_landmark_all_icu"] = int((icu & (v["Admit_time"] <= L)).sum())
    res["icu_admit_time_at_or_before_landmark_within_present_at_L"] = int((icu & (v["Admit_time"] <= L) & (v["outtime"] > L)).sum())

    # H_departure eligibility: present at L only (the one timestamp defined identically at both sites), plus the D3a variables
    elig_dep = (v["outtime"] > L) & v["acuity_num"].notna() & v["sex_num"].notna() & (v["Age"] >= 18)
    v["H"] = (icu & (v["Admit_time"] > L) & (v["Admit_time"] <= Hh)).astype(int)
    v["H_departure"] = (icu & (v["outtime"] > L) & (v["outtime"] <= Hh)).astype(int)
    v["elig_primary"] = keep
    v["elig_departure"] = elig_dep
    ice = v[keep]
    res["eligible_visits"] = int(len(ice))
    res["eligible_patients"] = int(ice["MRN"].nunique())
    res["H_positives"] = int(ice["H"].sum())
    res["H_prevalence"] = float(ice["H"].mean())
    res["icu_dispositions_eligible_with_admit_after_window"] = int((icu & keep & (v["Admit_time"] > Hh)).sum())
    res["H_departure"] = {"eligible_visits": int(elig_dep.sum()), "positives": int(v.loc[elig_dep, "H_departure"].sum()),
                          "prevalence": float(v.loc[elig_dep, "H_departure"].mean())}
    pos = ice[ice["H"] == 1]
    res["comparability_H_positives"] = {"n": int(len(pos)), "hours_arrival_to_admit_order": q((pos["Admit_time"] - pos["intime"]).dt.total_seconds() / 3600.0),
                                        "esi_share": {str(k): float(x) for k, x in pos["acuity_num"].value_counts(normalize=True).sort_index().items()},
                                        "age_quantiles": q(pos["Age"])}
    res["eligible_cohort_esi_share"] = {str(k): float(x) for k, x in ice["acuity_num"].value_counts(normalize=True).sort_index().items()}
    res["eligible_cohort_age_quantiles"] = q(ice["Age"])
    res["eligible_cohort_female_share_among_FM"] = float((ice["sex_num"] == 0).mean())

    # ---- 20% / 80% patient-level splits (calibration part / evaluation part), five seeds
    mrn = np.sort(ice["MRN"].unique())
    res["calibration_parts"] = {}
    for s in SPLIT_SEEDS:
        rng = np.random.default_rng(s)
        n_cal = int(round(0.20 * len(mrn)))
        cal_ids = set(rng.permutation(mrn)[:n_cal].tolist())
        v[f"cal_s{s}"] = v["MRN"].isin(cal_ids)
        m = keep & v[f"cal_s{s}"]
        res["calibration_parts"][str(s)] = {"patients": int(n_cal), "visits": int(m.sum()), "H_positives": int(v.loc[m, "H"].sum()),
                                            "H_prevalence": float(v.loc[m, "H"].mean()), "evaluation_visits": int((keep & ~v[f"cal_s{s}"]).sum()),
                                            "evaluation_H_positives": int(v.loc[keep & ~v[f"cal_s{s}"], "H"].sum())}

    # ---- triage frame (Triage_Temp is already degrees Celsius; there is no triage pain column)
    tri = pd.DataFrame({"stay_id": v["stay_id"], "triage_temperature": to_celsius(v["Triage_Temp"].values, "C"),
                        "triage_heartrate": v["Triage_HR"].astype(float), "triage_resprate": v["Triage_RR"].astype(float),
                        "triage_o2sat": v["Triage_SpO2"].astype(float), "triage_sbp": v["Triage_SBP"].astype(float),
                        "triage_dbp": v["Triage_DBP"].astype(float), "triage_pain": np.nan})
    res["triage_temperature_median_celsius_before_cleaning"] = float(np.nanmedian(tri["triage_temperature"].values))
    tri = remove_outliers(tri, VITALS_VALID_RANGE)

    # ---- charted sets of the eligible visits within [arrival, L]
    el_ids = set(ice["stay_id"].tolist()) | set(v.loc[elig_dep, "stay_id"].tolist())
    arr = v.set_index("stay_id")["intime"]
    parts = []
    n_rows = 0
    for ch in pd.read_csv(NUMERICS, chunksize=3_000_000, dtype={"Source": "category", "Measure": "category"}, low_memory=False):
        ch = ch[(ch["Source"] == "Chart") & ch["Measure"].isin(list(MEASURE_TO_VITAL)) & ch["CSN"].isin(el_ids)]
        if not len(ch):
            continue
        ch = ch.astype({"Source": "object", "Measure": "object"})
        ch["Time"] = pd.to_datetime(ch["Time"], utc=True, errors="coerce").dt.tz_localize(None)
        a = ch["CSN"].map(arr)
        ch = ch[(ch["Time"] >= a) & (ch["Time"] <= a + pd.Timedelta(hours=2))]
        n_rows += len(ch)
        parts.append(ch[["CSN", "Time", "Measure", "Value"]])
    d = pd.concat(parts, ignore_index=True)
    res["chart_rows_within_2h_of_eligible"] = int(n_rows)
    t_raw = d.loc[d["Measure"] == "Temp", "Value"].astype(float).values
    d.loc[d["Measure"] == "Temp", "Value"] = to_celsius(t_raw, "F")          # explicit unit; raises on a unit mismatch
    res["charted_temperature_median_celsius_after_conversion"] = float(np.nanmedian(d.loc[d["Measure"] == "Temp", "Value"].astype(float)))
    w = d.pivot_table(index=["CSN", "Time"], columns="Measure", values="Value", aggfunc="first").reset_index()
    w = w.rename(columns={"CSN": "stay_id", "Time": "charttime", **MEASURE_TO_VITAL})
    for c in VITALS:
        if c not in w.columns:
            w[c] = np.nan
    w = w[["stay_id", "charttime"] + VITALS]
    w = w.rename(columns={c: f"vs_{c}" for c in VITALS})
    w = remove_outliers(w, VITALS_VALID_RANGE)
    w = w.rename(columns={f"vs_{c}": c for c in VITALS})
    res["charted_sets_within_2h"] = {"sets": int(len(w)), "visits_with_a_set": int(w["stay_id"].nunique())}

    # ---- tensors for the primary-eligible visits (the departure-sensitivity cohort is a superset: build for the union)
    union = v[v["elig_primary"] | v["elig_departure"]].copy()
    # MC-MED dates are shifted into the years 2150 to 2350 and overflow a nanosecond timestamp; the builder only uses intervals from arrival, so every visit is
    # re-anchored to the same fixed date (all differences from arrival are preserved exactly).
    anchor = pd.Timestamp("2000-01-01")
    w["charttime"] = anchor + (w["charttime"] - w["stay_id"].map(arr))
    dfx = union[["stay_id"]].reset_index(drop=True)
    dfx["intime"] = anchor
    values, obs, pad, delta, t_hours, nrows_by_stay = build_h2_sequences(dfx, "mcmed", w, tri, T_ED)
    np.savez_compressed(os.path.join(DERIVED, "mcmed_h2_sequences.npz"), values=values, obs_mask=obs, pad_mask=pad, delta_hours=delta, t_hours=t_hours,
                        stay_id=dfx["stay_id"].values)
    res["tensors"] = {"rows": int(len(dfx)), "slots": int(pad.shape[1]), "max_t_hours": float(t_hours.max()), "max_t_hours_le_2": bool(t_hours.max() <= 2.0 + 1e-6),
                      "triage_slot_all_present": bool((pad[:, 0] == 1).all()), "stays_with_zero_ed_rows": int((pad[:, 1:].sum(axis=1) == 0).sum()),
                      "share_with_zero_ed_rows": float((pad[:, 1:].sum(axis=1) == 0).mean()),
                      "n_ed_rows_quantiles": q(pad[:, 1:].sum(axis=1), (0.5, 0.9, 0.99)),
                      "stays_truncated_more_than_T_ED_sets": int((nrows_by_stay > T_ED).sum())}
    for i, name in enumerate(VITALS):
        m = obs[:, :, i] > 0
        res["tensors"].setdefault("observed_share_by_vital", {})[name] = float(m[:, 1:].any(axis=1).mean())
    cols = ["stay_id", "MRN", "intime", "outtime", "Admit_time", "Age", "sex_num", "acuity_num", "ED_dispo", "elig_primary", "elig_departure", "H", "H_departure"] + \
           [f"cal_s{s}" for s in SPLIT_SEEDS]
    union[cols].rename(columns={"Age": "age", "sex_num": "sex", "acuity_num": "triage_acuity"}).to_csv(os.path.join(DERIVED, "mcmed_h2_cohort.csv"), index=False)
    res["seconds"] = round(time.time() - t0, 1)
    path = C.dump(res, "phase3", "p3_1_mcmed_cohort.json")
    print({k: res[k] for k in ("visits_rows", "exclusions_in_order", "eligible_visits", "H_positives", "H_prevalence", "H_departure")}, flush=True)
    print("temps C (triage, charted):", res["triage_temperature_median_celsius_before_cleaning"], res["charted_temperature_median_celsius_after_conversion"], flush=True)
    print(res["tensors"], flush=True)
    print("wrote", path, "seconds", res["seconds"])


if __name__ == "__main__":
    main()
