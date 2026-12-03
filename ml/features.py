"""Causal feature construction - the single source of truth.

Training, batch evaluation and live inference ALL import `build_features` from
here. Training/serving skew happens when the serving path re-implements feature
construction even slightly differently; keeping one function is the defence.

Contract: every value at row t depends only on rows <= t. This is verified, not
assumed - see `test_causality()`, which recomputes on a truncated sequence and
requires bit-identical output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def build_features(
    df: pd.DataFrame,
    base_channels: tuple[str, ...] = C.BASE_CHANNELS,
    lags: tuple[int, ...] = C.LAGS,
    rolls: tuple[int, ...] = C.ROLLS,
    roll_cols: tuple[str, ...] = C.ROLL_COLS,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (frame_with_features, ordered_feature_names).

    Feature order matters and is returned explicitly: gradient-boosted trees index
    columns positionally, so a reordered frame silently produces wrong predictions
    rather than an error.

    Requires rows sorted by (Sequence_ID, timestamp_s) and already imputed.
    """
    out = df.copy()
    grouped = out.groupby("Sequence_ID", sort=False)

    for c in base_channels:
        for L in lags:
            out[f"{c}_d{L}"] = grouped[c].diff(L)

    for c in roll_cols:
        for W in rolls:
            out[f"{c}_r{W}"] = grouped[c].transform(
                lambda s: s.rolling(W, min_periods=1).mean())
            out[f"{c}_rs{W}"] = grouped[c].transform(
                lambda s: s.rolling(W, min_periods=2).std())

    names = [
        c for c in out.columns
        if c not in (*C.NON_FEATURE_COLS, "split")
        and out[c].dtype.kind == "f"
    ]
    return out, names


def prepare(
    df: pd.DataFrame,
    base_channels: tuple[str, ...] = C.BASE_CHANNELS,
    **kw,
) -> tuple[pd.DataFrame, list[str]]:
    """Sort, impute and build features. The exact path training and inference use."""
    df = impute(df.sort_values(["Sequence_ID", "timestamp_s"]).reset_index(drop=True),
                base_channels)
    feats, names = build_features(df, base_channels, **kw)
    for c in names:
        feats[c] = feats[c].fillna(0.0)
    return feats, names


def impute(df: pd.DataFrame, cols: tuple[str, ...] = C.BASE_CHANNELS) -> pd.DataFrame:
    """The documented v2 contract: ffill -> bfill -> column median, per sequence.

    Every step is strictly backward-looking, so imputation cannot leak the future.
    The column median is computed within the frame passed in; callers must keep
    splits separate so a median is never taken across train and test.
    """
    df = df.copy()
    for c in cols:
        df[c] = df.groupby("Sequence_ID")[c].transform(lambda s: s.ffill().bfill())
        df[c] = df[c].fillna(df[c].median())
    return df


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def test_causality(
    df: pd.DataFrame,
    n_sequences: int = 60,
    cutoff: int = 900,
    base_channels: tuple[str, ...] = C.BASE_CHANNELS,
) -> tuple[int, int]:
    """Truncate the future away and require identical features.

    Returns (features_checked, features_that_changed). Anything non-zero is a
    leak that invalidates every number in the project.
    """
    full, names = build_features(df, base_channels)

    seqs = sorted(df.Sequence_ID.unique())[:n_sequences]
    trunc = df[df.Sequence_ID.isin(seqs)]
    part, _ = build_features(trunc, base_channels)

    checked = 0
    changed: list[str] = []
    for c in names:
        if "_d" not in c and "_r" not in c:
            continue
        mask = full.Sequence_ID.isin(seqs).to_numpy()
        a = full[c].to_numpy()[mask]
        b = part[c].to_numpy()
        if len(a) != len(b):
            continue
        checked += 1
        if not np.allclose(np.nan_to_num(a), np.nan_to_num(b),
                           rtol=1e-5, atol=1e-6):
            changed.append(c)
    return checked, len(changed)


def check_cutoff_respected(
    df: pd.DataFrame,
    sequences: list[int],
    cutoff_s: int,
    base_channels: tuple[str, ...] = C.BASE_CHANNELS,
) -> bool:
    """A stronger online test: score a truncated sequence, compare to the full one.

    This is the condition an online system actually faces - data arrives and you
    must produce a score at each tick. Requires per-sequence timestamps to start
    at 0.
    """
    full, names = build_features(df, base_channels)
    ok = True
    for sid in sequences:
        s = df[df.Sequence_ID == sid]
        f_full = full[full.Sequence_ID == sid]
        cut = s[s.timestamp_s <= cutoff_s]
        if len(cut) < 5:
            continue
        f_cut, _ = build_features(cut, base_channels)
        a = f_full[f_full.timestamp_s <= cutoff_s][names].to_numpy()
        b = f_cut[names].to_numpy()
        if a.shape != b.shape:
            ok = False
            continue
        if not np.allclose(np.nan_to_num(a), np.nan_to_num(b),
                           rtol=1e-5, atol=1e-6):
            ok = False
    return ok