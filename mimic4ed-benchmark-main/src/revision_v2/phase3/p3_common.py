"""
Phase 3 shared loaders and builders (EXTERNAL_VALIDATION_SPEC.md). MIMIC-side row-level data stay in mimic4ed-benchmark-main/data/revision_v2/phase3/ and MC-MED-derived
row-level data in module2/data/mcmed_derived/ (both git-ignored). Nothing here prints rows.

The models scored on MC-MED use the three static inputs that exist at both sites (age, sex, triage acuity); the comorbidity count is dropped (D2). Scalers are the frozen
MIMIC-IV ones: no MC-MED row is used for fitting, tuning, selection, scaling or thresholds.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "phase2"))
import rv2_common as C  # noqa: E402
import p2_common as P  # noqa: E402
import p2_2_classical as P2  # noqa: E402
import p2_3_neural as N  # noqa: E402
from m2_v2_common import get_vitals_scaler_v2, get_static_scaler_v2, VITALS_COLS, TemporalEncoderV2  # noqa: E402
from m2_hybrid_common import StaticEncoder, FusionHead, _minibatch_early_stop_loop, DEVICE  # noqa: E402

M2 = os.path.abspath(os.path.join(C.ROOT, ".."))
DER = os.path.join(M2, "data", "mcmed_derived")
P3D = os.path.join(C.DATA, "revision_v2", "phase3")
PRED_NC = os.path.join(P3D, "preds_nc")
os.makedirs(PRED_NC, exist_ok=True)
STATIC_NC = ["age", "sex", "triage_acuity"]


# ------------------------------------------------------------------------------------------------ cohorts
def mimic_cohort():
    """Paper's 2 h eligible stays (all split roles) with the H labels of p3_0. Row order = P.load_cohort order."""
    df = P.load_cohort("h2", "primary")
    lab = pd.read_csv(os.path.join(P3D, "mimic_h_labels.csv"))
    keep = ["stay_id", "elig_primary_H", "H_T", "H_T_departure", "H_F", "elig_primary_H_F", "H_T_icu_arrival", "H_bench_icu_intime"]
    out = df.merge(lab[keep], on="stay_id", how="left", validate="one_to_one")
    assert len(out) == len(df) and out["H_T"].notna().all()
    return out


def mimic_arrays(df):
    return P.h2_arrays(df)


def mcmed_cohort():
    """MC-MED cohort file (union of primary and departure-sensitivity eligible visits) with its tensors, row-aligned."""
    c = pd.read_csv(os.path.join(DER, "mcmed_h2_cohort.csv"), parse_dates=["intime", "outtime", "Admit_time"])
    with np.load(os.path.join(DER, "mcmed_h2_sequences.npz")) as z:
        assert np.array_equal(z["stay_id"], c["stay_id"].values), "MC-MED cohort and tensors are not row-aligned"
        arr = tuple(z[k] for k in ("values", "obs_mask", "pad_mask", "delta_hours", "t_hours"))
    return c, arr


# ------------------------------------------------------------------------------------------------ features
def feature_frame(values, obs, pad, th, age, sex, acuity, timing):
    X = P.aggregate_features(values, obs, pad)
    if timing:
        X = pd.concat([X, P.timing_features(values, obs, pad, th)], axis=1)
    S = pd.DataFrame({"age": np.asarray(age, float), "sex": np.asarray(sex, float), "triage_acuity": np.asarray(acuity, float)})
    return pd.concat([X.reset_index(drop=True), S], axis=1)


def static_scaled(age, sex, acuity):
    """First three columns of the frozen MIMIC static scaler (age, sex, triage acuity)."""
    sc = get_static_scaler_v2()
    assert sc["cols"][:3] == STATIC_NC, sc["cols"]
    mean, sd = np.asarray(sc["mean"][:3]), np.asarray(sc["sd"][:3])
    vals = np.column_stack([age, sex, acuity]).astype(np.float64)
    return np.nan_to_num((vals - mean) / sd, nan=0.0).astype(np.float32)


def seq_tensors(values, obs, pad, delta, S, y=None):
    sc = get_vitals_scaler_v2()
    mu = np.array([sc["mean"][c] for c in VITALS_COLS], dtype=np.float64)
    sd = np.array([sc["sd"][c] for c in VITALS_COLS], dtype=np.float64)
    X = np.where(obs.astype(bool), (values - mu) / sd, 0.0)
    T = {"X": torch.tensor(X, dtype=torch.float32, device=DEVICE), "M": torch.tensor(obs, dtype=torch.float32, device=DEVICE),
         "D": torch.tensor(delta, dtype=torch.float32, device=DEVICE), "P": torch.tensor(pad, dtype=torch.float32, device=DEVICE),
         "S": torch.tensor(S, dtype=torch.float32, device=DEVICE)}
    if y is not None:
        T["y"] = np.asarray(y, dtype=np.float32)
    return T


# ------------------------------------------------------------------------------------------------ Hybrid GRU-D without the comorbidity count
class E2E3(torch.nn.Module):
    """The primary Hybrid GRU-D (p2_3_neural.E2E) with three static inputs."""

    def __init__(self, hid, static_hidden, static_dropout, fusion_dropout):
        super().__init__()
        self.enc = TemporalEncoderV2(inp=7, hid=hid)
        self.head = FusionHead(temporal_dim=hid, static_encoder=StaticEncoder(in_dim=3, hidden=static_hidden, dropout=static_dropout), fusion_dropout=fusion_dropout)

    def forward(self, X, M, D, Pm, S):
        return self.head(self.enc(X, M, D, Pm), S)


def train_e2e3(Tfit, Tval, hid, lr, seed):
    torch.manual_seed(seed)
    model = E2E3(hid, N.E2E_STATIC_HIDDEN, N.E2E_STATIC_DROPOUT, N.FUSION_DROPOUT).to(DEVICE)
    hist = _minibatch_early_stop_loop(
        param_groups_fn=lambda: model.parameters(), forward_fn=lambda ts: model(ts[0], ts[1], ts[2], ts[3], ts[4]),
        X_fit_tensors=[Tfit[k] for k in ("X", "M", "D", "P", "S")], y_fit=Tfit["y"],
        X_val_tensors=[Tval[k] for k in ("X", "M", "D", "P", "S")], y_val=Tval["y"],
        seed=seed, lr=lr, weight_decay=N.WD, batch_size=N.BATCH, max_epochs=N.MAX_EPOCHS, patience=N.PATIENCE, train_modules=[model])
    model.eval()
    return model, len(hist)


def score_e2e3(model, T):
    fn = lambda X, M, D, Pm, S: torch.sigmoid(model(X, M, D, Pm, S))  # noqa: E731
    return N.batched(fn, T)
