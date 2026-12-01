"""Aggregate-only schema of a large PhysioNet CSV: column names, dtypes, row count, missingness, numeric ranges, distinct counts, and value counts
only for low-cardinality columns (<= 60 distinct). No row is printed. Reads in chunks."""
import sys, numpy as np, pandas as pd
path = sys.argv[1]
CAP = 60
n = 0
miss = {}; mn = {}; mx = {}; dtypes = {}; distinct = {}; sample = {}
first = True
for ch in pd.read_csv(path, chunksize=2_000_000, low_memory=False):
    if first:
        cols = list(ch.columns); dtypes = {c: str(ch[c].dtype) for c in cols}
        for c in cols: miss[c] = 0; distinct[c] = set(); sample[c] = []
        first = False
    n += len(ch)
    for c in cols:
        miss[c] += int(ch[c].isna().sum())
        s = ch[c]
        if pd.api.types.is_numeric_dtype(s):
            if s.notna().any():
                mn[c] = min(mn.get(c, np.inf), float(s.min())); mx[c] = max(mx.get(c, -np.inf), float(s.max()))
            if len(sample[c]) < 3: sample[c].append(s.dropna().sample(min(len(s.dropna()), 200000), random_state=0).values)
        if distinct[c] is not None:
            distinct[c].update(s.dropna().unique()[:CAP + 1].tolist() if len(distinct[c]) <= CAP else [])
            if len(distinct[c]) > CAP: distinct[c] = None
print("rows", n, "columns", len(cols))
for c in cols:
    line = f"{c}: dtype={dtypes[c]} missing={miss[c]/n:.4f}"
    if c in mn:
        q = np.quantile(np.concatenate(sample[c]), [.01, .25, .5, .75, .99]) if sample[c] else []
        line += f" min={mn[c]:.4g} max={mx[c]:.4g} q01/25/50/75/99={[float(f'{v:.4g}') for v in q]}"
    d = distinct[c]
    line += " distinct>%d" % CAP if d is None else f" distinct={len(d)}"
    print(line)
