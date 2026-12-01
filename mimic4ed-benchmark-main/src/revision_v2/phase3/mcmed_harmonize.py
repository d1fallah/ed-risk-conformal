"""Harmonization functions for the MC-MED external validation (see
results/revision_v2/phase3/EXTERNAL_VALIDATION_SPEC.md, D3 and D3a).

Pure functions on arrays and series. They read no file and touch no data. Their unit tests use synthetic values only
(test_mcmed_harmonize.py) and must pass before any real-data pass.
"""
import re

import numpy as np
import pandas as pd

# Plausible range of a median body temperature in degrees Celsius. Used only as a guard against a unit mismatch
# (for example degrees Fahrenheit labelled as Celsius), never to clean individual values.
MEDIAN_CELSIUS_RANGE = (30.0, 43.0)

_ACUITY_PATTERN = re.compile(r"^([1-5])-\S")


def to_celsius(values, unit):
    """Convert temperatures to degrees Celsius with an explicit unit.

    unit "F": (x - 32) * 5/9. unit "C": returned unchanged. Any other unit raises ValueError.
    If the converted values have a median outside MEDIAN_CELSIUS_RANGE, raises ValueError (a unit mismatch).
    Unlike the repository's convert_temp_to_celcius, which converts every *_temperature column as if it were
    degrees Fahrenheit, this function never guesses the unit.
    """
    if unit not in ("F", "C"):
        raise ValueError(f"unit must be 'F' or 'C', got {unit!r}")
    x = np.asarray(values, dtype=float)
    out = (x - 32.0) * 5.0 / 9.0 if unit == "F" else x.copy()
    finite = out[np.isfinite(out)]
    if finite.size:
        med = float(np.median(finite))
        lo, hi = MEDIAN_CELSIUS_RANGE
        if not (lo <= med <= hi):
            raise ValueError(f"median {med:.2f} degrees Celsius after conversion from {unit!r} is outside {lo} to {hi}: probable unit mismatch")
    return out


def map_sex(series):
    """M -> 1.0, F -> 0.0. "U" and missing -> NaN, to be excluded and counted (never coded as 0).
    Any other value raises ValueError. Returns (mapped float Series, number of excluded rows)."""
    s = pd.Series(series)
    known = {"M": 1.0, "F": 0.0}
    unexpected = set(s.dropna().unique()) - set(known) - {"U"}
    if unexpected:
        raise ValueError(f"unexpected sex values: {sorted(map(str, unexpected))}")
    mapped = s.map(known).astype(float)
    return mapped, int(mapped.isna().sum())


def parse_acuity(series):
    """MC-MED Triage_acuity strings such as "3-Urgent" -> integer 1 to 5 as float. Missing -> NaN (excluded and counted).
    A string that does not start with a digit 1 to 5 followed by a dash and a label raises ValueError.
    Returns (float Series, number of excluded rows)."""
    s = pd.Series(series)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    for idx, v in s.items():
        if pd.isna(v):
            continue
        m = _ACUITY_PATTERN.match(str(v))
        if m is None:
            raise ValueError(f"unexpected acuity value: {v!r}")
        out.at[idx] = float(m.group(1))
    return out, int(out.isna().sum())
