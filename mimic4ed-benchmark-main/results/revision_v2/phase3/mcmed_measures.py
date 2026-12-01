"""Aggregate-only: per (Source, Measure) of the long-format numerics table: row counts, share of visits with the measure, value range/quantiles,
sampling gaps, and availability in the first 2 h after arrival (arrival from visits.csv, joined inside the script). No row is printed."""
import sys, numpy as np, pandas as pd
num_path, visits_path = sys.argv[1], sys.argv[2]
v = pd.read_csv(visits_path, usecols=["CSN", "Arrival_time", "Departure_time"], low_memory=False)
v["arr"] = pd.to_datetime(v["Arrival_time"], utc=True, errors="coerce"); v["dep"] = pd.to_datetime(v["Departure_time"], utc=True, errors="coerce")
v = v.set_index("CSN")[["arr", "dep"]]
n_visits = len(v)
parts = []
for ch in pd.read_csv(num_path, chunksize=3_000_000, dtype={"Source": "category", "Measure": "category"}, low_memory=False):
    ch["Time"] = pd.to_datetime(ch["Time"], utc=True, errors="coerce")
    ch = ch.join(v, on="CSN")
    ch["h"] = (ch["Time"] - ch["arr"]).dt.total_seconds() / 3600.0
    parts.append(ch[["CSN", "Source", "Measure", "Value", "h"]].astype({"Source": "object", "Measure": "object"}))
d = pd.concat(parts, ignore_index=True); del parts
print("rows", len(d), "visits in visits.csv", n_visits, "visits with any numeric", d["CSN"].nunique(), "rows without a matching visit", int(d["h"].isna().sum()))
print("time relative to arrival (h): q0.1/1/50/99/99.9 =", [round(float(x), 2) for x in d["h"].quantile([.001, .01, .5, .99, .999])])
print("share of rows before arrival (h<0):", round(float((d["h"] < 0).mean()), 4))
print("Source values:", d["Source"].value_counts().to_dict())
d = d.sort_values(["CSN", "Source", "Measure", "h"], kind="mergesort")
for (src, m), g in d.groupby(["Source", "Measure"]):
    gv = g["Value"]
    gap = g.groupby("CSN")["h"].diff().dropna() * 60
    in2 = g[(g["h"] >= 0) & (g["h"] <= 2.0)]
    cnt2 = in2.groupby("CSN").size()
    first = g[g["h"] >= 0].groupby("CSN")["h"].min()
    q = gv.quantile([.001, .01, .5, .99, .999]).round(3).tolist()
    print(f"[{src}] {m}: rows={len(g)} visits_with={g['CSN'].nunique()/n_visits:.3f} missing_value={gv.isna().mean():.4f} min={gv.min():.4g} max={gv.max():.4g} "
          f"q.1/1/50/99/99.9={q} gap_min_median/IQR={gap.median():.2f}/{gap.quantile(.25):.2f}-{gap.quantile(.75):.2f} "
          f"visits_with_reading_by_2h={in2['CSN'].nunique()/n_visits:.3f} readings_by_2h_median_among_those={cnt2.median():.0f} "
          f"first_reading_delay_h_median/IQR={first.median():.2f}/{first.quantile(.25):.2f}-{first.quantile(.75):.2f}")
