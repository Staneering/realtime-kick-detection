"""Event-level metrics. Detectors are judged the way drilling judges them.

Two rules that earlier work got wrong and that this module fixes:

1. False alarms are counted as ALERT EPISODES on normal operation, not rows.
   A 200 s transient is one alarm to a driller, not two hundred.

2. The headline false-alarm rate is `operational`: every alert outside a true
   kick window, divided by all elapsed time, INCLUDING alerts raised during
   label-2 transient rows. Counting only label-0 rows hides exactly the
   population this system exists to reject.

Confidence intervals come from a block bootstrap over sequences, never i.i.d. -
a kick sequence carries only ~9 independent observations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SeqRecord:
    seq: int
    is_kick: bool
    onset: int                 # index of first label==1, or -1
    event_end: int             # index of last label==1, or -1
    fire_in: int               # first fire strictly inside the kick window, or -1
    fire_any: int              # first fire anywhere in the sequence, or -1
    normal_seconds: int
    transient_seconds: int
    total_seconds: int
    n_alarms_normal: int
    n_alarms_transient: int

    @property
    def ttd_in(self) -> int:
        return self.fire_in - self.onset if self.fire_in >= 0 and self.onset >= 0 else -1

    @property
    def ttd_any(self) -> int:
        return self.fire_any - self.onset if self.fire_any >= 0 and self.onset >= 0 else -1


def count_episodes(fire: np.ndarray, refractory_s: float) -> int:
    """Collapse repeat fires within the refractory window into one alarm."""
    idx = np.flatnonzero(fire)
    if idx.size == 0:
        return 0
    return int(1 + np.sum(np.diff(idx) > refractory_s))


def build_records(
    labels: np.ndarray,
    scores: np.ndarray,
    seq_ids: np.ndarray,
    threshold: float,
    refractory_s: float = 60.0,
) -> list[SeqRecord]:
    out: list[SeqRecord] = []
    fire_all = scores > threshold
    for s in np.unique(seq_ids):
        m = seq_ids == s
        lab = labels[m]
        fired = fire_all[m]
        k = lab == 1
        onset = int(np.argmax(k)) if k.any() else -1
        end = int(len(lab) - 1 - np.argmax(k[::-1])) if k.any() else -1
        fire_any = np.flatnonzero(fired)
        fire_in = fire_any[(fire_any > onset) & (fire_any <= end)] if k.any() else np.array([], int)
        out.append(SeqRecord(
            seq=int(s), is_kick=bool(k.any()), onset=onset, event_end=end,
            fire_in=int(fire_in[0]) if fire_in.size else -1,
            fire_any=int(fire_any[0]) if fire_any.size else -1,
            normal_seconds=int((lab == 0).sum()),
            transient_seconds=int((lab == 2).sum()),
            total_seconds=int(len(lab)),
            n_alarms_normal=count_episodes(fired & (lab == 0), refractory_s),
            n_alarms_transient=count_episodes(fired & (lab == 2), refractory_s),
        ))
    return out


def summarize(recs: list[SeqRecord]) -> dict:
    kicks = [r for r in recs if r.is_kick]
    ttd_in = [r.ttd_in for r in kicks if r.ttd_in >= 0]
    ttd_any = [r.ttd_any for r in kicks if r.ttd_any >= 0]
    normal_h = sum(r.normal_seconds for r in recs) / 3600.0
    total_h = sum(r.total_seconds for r in recs) / 3600.0
    an = sum(r.n_alarms_normal for r in recs)
    at = sum(r.n_alarms_transient for r in recs)
    return {
        "n_sequences": len(recs),
        "n_kick_events": len(kicks),
        "event_recall": len(ttd_in) / max(len(kicks), 1),
        "missed_events": len(kicks) - len(ttd_in),
        "median_ttd_in_s": float(np.median(ttd_in)) if ttd_in else np.nan,
        "p90_ttd_in_s": float(np.percentile(ttd_in, 90)) if ttd_in else np.nan,
        "median_ttd_any_s": float(np.median(ttd_any)) if ttd_any else np.nan,
        "fired_early_frac": float(np.mean(np.array(ttd_any) <= 0)) if ttd_any else np.nan,
        "false_alarms_per_h_normal": an / max(normal_h, 1e-9),
        "false_alarms_per_h_operational": (an + at) / max(total_h, 1e-9),
        "n_alarms_normal": an,
        "n_alarms_transient": at,
        "normal_hours": normal_h,
        "total_hours": total_h,
    }


def discrimination_from_frame(df: pd.DataFrame, score_col: str,
                              threshold: float) -> dict:
    """Does it tell a kick from a transient? The metric the project is about.

    Share of kick windows that alarm, versus share of transient windows that
    alarm. The difference is the contribution.
    """
    lab = df.Event_Label.to_numpy()
    sid = df.Sequence_ID.to_numpy()
    fired = df[score_col].to_numpy() > threshold
    out = {}
    for tgt, key in ((1, "kick"), (2, "transient")):
        hits = tot = 0
        for s in np.unique(sid):
            m = (sid == s) & (lab == tgt)
            idx = np.flatnonzero(m)
            if idx.size:
                tot += 1
                hits += bool(fired[m].any())
        out[f"{key}_windows"] = tot
        out[f"{key}_fired"] = hits
        out[f"{key}_fire_rate"] = hits / max(tot, 1)
    out["gap"] = out["kick_fire_rate"] - out["transient_fire_rate"]
    return out


def bootstrap_ci(recs: list[SeqRecord], metric: str, n_boot: int = 1000,
                 seed: int = 0) -> tuple[float, float]:
    """Block bootstrap resampling SEQUENCES - the unit of independence."""
    rng = np.random.default_rng(seed)
    n = len(recs)
    if n == 0:
        return (np.nan, np.nan)
    vals = [summarize([recs[i] for i in rng.integers(0, n, n)])[metric]
            for _ in range(n_boot)]
    vals = np.array([v for v in vals if v == v], dtype=float)
    if vals.size == 0:
        return (np.nan, np.nan)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_frame(df: pd.DataFrame, score_col: str, threshold: float,
                   refractory_s: float = 60.0, n_boot: int = 1000) -> dict:
    recs = build_records(df.Event_Label.to_numpy(), df[score_col].to_numpy(),
                         df.Sequence_ID.to_numpy(), threshold, refractory_s)
    out = summarize(recs)
    for m in ("event_recall", "median_ttd_in_s", "false_alarms_per_h_operational"):
        out[f"{m}_ci"] = bootstrap_ci(recs, m, n_boot=n_boot)
    out.update({k: v for k, v in discrimination_from_frame(df, score_col, threshold).items()
                if k in ("kick_fire_rate", "transient_fire_rate", "gap")})
    return out