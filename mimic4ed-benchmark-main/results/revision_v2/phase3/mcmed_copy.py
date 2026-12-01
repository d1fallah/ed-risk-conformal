"""Aggregate-only: does the first charted vital-sign set of an MC-MED visit repeat the triage measurement (rule of the MIMIC audit: >= 3 of HR, RR, SpO2, SBP, DBP
comparable and all comparable equal)? And how many visits have a charted measurement by 2 h that is not a copy? No row is printed."""
import sys, numpy as np, pandas as pd
num_path, visits_path = sys.argv[1], sys.argv[2]
v = pd.read_csv(visits_path, usecols=["CSN", "Arrival_time", "Triage_HR", "Triage_RR", "Triage_SpO2", "Triage_SBP", "Triage_DBP", "Age"], low_memory=False)
v["arr"] = pd.to_datetime(v["Arrival_time"], utc=True, errors="coerce"); v = v.set_index("CSN")
M = {"HR": "Triage_HR", "RR": "Triage_RR", "SpO2": "Triage_SpO2", "SBP": "Triage_SBP", "DBP": "Triage_DBP"}
parts = []
for ch in pd.read_csv(num_path, chunksize=3_000_000, dtype={"Source": "category", "Measure": "category"}, low_memory=False):
    ch = ch[(ch["Source"] == "Chart") & ch["Measure"].isin(list(M))]
    if len(ch): parts.append(ch.astype({"Source": "object", "Measure": "object"}))
d = pd.concat(parts, ignore_index=True)
d["Time"] = pd.to_datetime(d["Time"], utc=True, errors="coerce")
d["h"] = (d["Time"] - d["CSN"].map(v["arr"])).dt.total_seconds() / 3600.0
w = d.pivot_table(index=["CSN", "Time"], columns="Measure", values="Value", aggfunc="first").reset_index()
w["h"] = (w["Time"] - w["CSN"].map(v["arr"])).dt.total_seconds() / 3600.0
w = w.sort_values(["CSN", "Time"], kind="mergesort")
first = w.groupby("CSN").head(1).set_index("CSN")
tri = v.loc[first.index, list(M.values())]
both = np.column_stack([(first[m].notna().values & tri[c].notna().values) for m, c in M.items()])
eq = np.column_stack([(first[m].values == tri[c].values) for m, c in M.items()])
comparable = both.sum(1) >= 3
copy = comparable & (eq | ~both).all(1)
print("visits with a charted set:", len(first), " comparable (>=3 vitals in both):", int(comparable.sum()))
print("first charted set repeats triage, share of comparable:", round(float(copy[comparable].mean()), 4))
# by-year-free overview: share by first-reading delay
dl = first["h"].values
print("first charted set delay h q10/25/50/75/90:", [round(float(x), 2) for x in np.quantile(dl, [.1, .25, .5, .75, .9])])
print("copy share among those with first set within 10 minutes:", round(float(copy[comparable & (dl <= 1/6)].mean()), 4), " later than 10 minutes:", round(float(copy[comparable & (dl > 1/6)].mean()), 4))
# non-copy charted sets by 2 h
first_idx = first.index[copy]
w["is_first_copy"] = w["CSN"].isin(first_idx) & (w.groupby("CSN").cumcount() == 0)
by2 = w[(w["h"] >= 0) & (w["h"] <= 2.0)]
genuine = by2[~by2["is_first_copy"]].groupby("CSN").size()
nv = len(v)
print("visits with >=1 charted set by 2 h:", round(by2["CSN"].nunique() / nv, 4), " with >=1 non-copy charted set by 2 h:", round(len(genuine) / nv, 4))
print("charted sets by 2 h per visit (among visits with any) median/IQR/p90:", by2.groupby("CSN").size().quantile([.5, .25, .75, .9]).tolist())
