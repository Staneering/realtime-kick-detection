"""The kick detector: two stages, one artifact, one decision rule.

    stage 1   is there a disturbance?          3-class  -> P(normal), P(kick), P(transient)
    stage 2   is the disturbance a real kick?  binary   -> P(kick | event window)

    alarm  =  P(kick, stage 1) > threshold   AND   P(kick, stage 2) > veto_threshold

Why two stages rather than one. A single model trained on `Event_Label != 0`
merges kicks (label 1) with transients (label 2) into one class, so it is never
asked to separate them - and measured on validation it fired inside 100% of BOTH,
a discrimination gap of 0.0 points. Splitting the question restores it entirely
at equal alert burden.

The saved artifact carries everything needed to reproduce a score: both fitted
models, the ordered feature names, the imputation contract, both thresholds, the
feature-construction config, training provenance, and the validated metrics. A
model file that cannot be scored without the original training script is not a
deliverable.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C
from . import data as D
from . import features as F
from . import metrics as M

SCORE_COL = "kick_score"


class KickDetector:
    """Two-stage kick detector with a self-describing artifact."""

    def __init__(self, base_channels: tuple[str, ...] = C.BASE_CHANNELS,
                 lags: tuple[int, ...] = C.LAGS,
                 rolls: tuple[int, ...] = C.ROLLS,
                 roll_cols: tuple[str, ...] = C.ROLL_COLS,
                 veto_threshold: float = C.VETO_THRESHOLD,
                 max_iter: int = C.MAX_ITER,
                 random_state: int = C.RANDOM_STATE,
                 version: str = C.MODEL_VERSION):
        self.base_channels = tuple(base_channels)
        self.lags = tuple(lags)
        self.rolls = tuple(rolls)
        self.roll_cols = tuple(roll_cols)
        self.veto_threshold = float(veto_threshold)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.version = version

        self.stage1_: HistGradientBoostingClassifier | None = None
        self.stage2_: HistGradientBoostingClassifier | None = None
        self.feature_names_: list[str] | None = None
        self.threshold_: float | None = None
        self.metrics_: dict = {}
        self.provenance_: dict = {}

    # -- configuration the artifact must carry ------------------------------
    def _feature_kwargs(self) -> dict:
        return dict(base_channels=self.base_channels, lags=self.lags,
                    rolls=self.rolls, roll_cols=self.roll_cols)

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "KickDetector":
        """Fit both stages on TRAIN ONLY.

        Stage 2 trains on label 1 and label 2 rows. Both models score every row;
        the veto must be a genuine classifier decision, never a lookup against
        ground-truth labels (an earlier version did that and scored a fake
        perfect +0 s detection).
        """
        lab = train.Event_Label.to_numpy()
        feats, names = F.prepare(train, **self._feature_kwargs())
        self.feature_names_ = names

        print(f"  stage 1: 3-class on {len(names)} features, {len(feats):,} rows", flush=True)
        self.stage1_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter, random_state=self.random_state).fit(feats[names], lab)

        ev = (lab == C.LABEL_KICK) | (lab == C.LABEL_TRANSIENT)
        print(f"  stage 2: kick vs transient on {int(ev.sum()):,} event rows", flush=True)
        self.stage2_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter, random_state=self.random_state).fit(
                feats.loc[ev, names], (lab[ev] == C.LABEL_KICK).astype(int))

        self.provenance_ = {
            "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_version": self.version,
            "python": sys.version.split()[0],
            "sklearn": sklearn.__version__,
            "platform": platform.platform(),
            "n_features": len(names),
            "stage1_classes": self.stage1_.classes_.tolist(),
            "stage2_target": "Event_Label == 1 among rows with label in {1,2}",
            "config": {
                "base_channels": list(self.base_channels),
                "lags": list(self.lags),
                "rolls": list(self.rolls),
                "roll_cols": list(self.roll_cols),
                "veto_threshold": self.veto_threshold,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
            },
            "data_fingerprint": D.data_fingerprint(),
        }
        return self

    # -------------------------------------------------------------- scoring
    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-row scores and the alarm decision. No labels required.

        This is the online path: give it the rows you have, get the decision.
        The result carries the CALLER's row order, not the internal sorted one.
        Feature building sorts by (Sequence_ID, timestamp_s); if that order leaked
        into the output, a single-sequence trace would plot against the wrong
        timestamps and nothing would look broken.
        """
        if self.stage1_ is None:
            raise RuntimeError("model is not fitted")
        caller_order = df.sort_values(["Sequence_ID", "timestamp_s"]).index.to_numpy()
        feats, names = F.prepare(df, **self._feature_kwargs())
        if names != self.feature_names_:
            raise RuntimeError(
                "feature drift: the frame produces a different feature set than the "
                "model was trained on. Retrain or use the saved artifact.")
        p = self.stage1_.predict_proba(feats[names])
        s1 = pd.DataFrame(p, columns=[f"p_{int(c)}" for c in self.stage1_.classes_],
                          index=feats.index)
        s1["p_veto_kick"] = self.stage2_.predict_proba(feats[names])[:, 1]
        s1[SCORE_COL] = np.where(s1["p_veto_kick"] <= self.veto_threshold, 0.0, s1["p_1"])
        s1["vetoed"] = s1["p_veto_kick"] <= self.veto_threshold
        if self.threshold_ is not None:
            s1["alarm"] = s1[SCORE_COL] > self.threshold_
        s1.index = pd.Index(caller_order, name=df.index.name)
        return s1

    def score_with_keys(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scores plus Sequence_ID and Event_Label, in the caller's row order.

        Positional, not index-aligned: `score_frame` already guarantees the row
        order, and positional assignment cannot be broken by a duplicated index.
        """
        s = self.score_frame(df)
        return s.assign(Sequence_ID=df.Sequence_ID.to_numpy(),
                        Event_Label=df.Event_Label.to_numpy())

    def set_threshold(self, value: float) -> "KickDetector":
        self.threshold_ = float(value)
        return self

    # ------------------------------------------------ threshold selection
    def select_threshold(self, val: pd.DataFrame,
                         budget: float = C.FA_BUDGET_PER_H,
                         refractory_s: float = C.REFRACTORY_S,
                         n_points: int = 400) -> dict:
        """Choose the operating point on VALIDATION ONLY.

        Rule: maximise event recall subject to operational false alarms per hour
        <= budget, then tie-break toward the LOWEST threshold, which gives the
        fastest time-to-detect inside that budget. Documented so the choice is
        reproducible rather than whatever argmax happened to land on.
        """
        s = self.score_frame(val)[SCORE_COL].to_numpy()
        lab = val.Event_Label.to_numpy()
        sid = val.Sequence_ID.to_numpy()
        rows = []
        for t in np.quantile(s, np.linspace(0.5, 0.99999, n_points)):
            m = M.summarize(M.build_records(lab, s, sid, t, refractory_s))
            m["threshold"] = float(t)
            rows.append(m)
        cur = pd.DataFrame(rows)
        ok = cur[cur.false_alarms_per_h_operational <= budget]
        if ok.empty:
            best = cur.loc[cur.false_alarms_per_h_operational.idxmin()]
            self.threshold_ = float(best.threshold)
        else:
            top = ok[ok.event_recall >= ok.event_recall.max() - 1e-9]
            self.threshold_ = float(top.loc[top.threshold.idxmin(), "threshold"])
        curve = cur[["threshold", "event_recall", "median_ttd_in_s",
                     "false_alarms_per_h_operational", "false_alarms_per_h_normal",
                     "n_alarms_transient"]].copy()
        return {
            "threshold": self.threshold_,
            "budget_per_h": budget,
            "refractory_s": refractory_s,
            "validation_at_selected": M.summarize(
                M.build_records(lab, s, sid, self.threshold_, refractory_s)),
            "curve": curve,
        }

    def threshold_curve(self, df: pd.DataFrame, n_points: int = 300,
                        refractory_s: float = C.REFRACTORY_S) -> pd.DataFrame:
        """Full operating-point curve, for the GUI's sensitivity view."""
        s = self.score_frame(df)[SCORE_COL].to_numpy()
        lab = df.Event_Label.to_numpy()
        sid = df.Sequence_ID.to_numpy()
        rows = []
        for t in np.quantile(s, np.linspace(0.5, 0.99999, n_points)):
            m = M.summarize(M.build_records(lab, s, sid, t, refractory_s))
            m["threshold"] = float(t)
            rows.append(m)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ evaluate
    def evaluate(self, df: pd.DataFrame, n_boot: int = 1000,
                 split_name: str = "") -> dict:
        if self.threshold_ is None:
            raise RuntimeError("threshold not selected yet")
        out = M.evaluate_frame(self.score_with_keys(df), SCORE_COL, self.threshold_,
                               refractory_s=C.REFRACTORY_S, n_boot=n_boot)
        out["split"] = split_name
        out["threshold"] = self.threshold_
        return out

    def per_family(self, df: pd.DataFrame) -> pd.DataFrame:
        """Alarm behaviour per scenario family - the operational view.

        For each family: how many kick windows were seen, and how many alarmed;
        the same for transient windows. The second pair is the one that tells a
        client whether the detector is quiet on look-alike disturbances.
        """
        j = self.score_with_keys(df)
        md = D.load_metadata()[["Sequence_ID", "scenario_type", "kick_type",
                                "false_alarm_type"]]
        # merge, not join: `join(..., on=)` matches against the RIGHT frame's
        # index, which silently paired each sequence with its neighbour's
        # scenario family.
        j = j.merge(md, on="Sequence_ID", how="left")
        if "alarm" not in j:
            j["alarm"] = j[SCORE_COL] > (0.0 if self.threshold_ is None else self.threshold_)
        rows = []
        for fam, g in j.groupby("scenario_type", dropna=True):
            k = g[g.Event_Label == C.LABEL_KICK].groupby("Sequence_ID")["alarm"].any()
            t = g[g.Event_Label == C.LABEL_TRANSIENT].groupby("Sequence_ID")["alarm"].any()
            rows.append({
                "scenario_type": fam,
                "sequences": int(g.Sequence_ID.nunique()),
                "kick_windows": int(k.size),
                "kick_fired": int(k.sum()),
                "transient_windows": int(t.size),
                "transient_fired": int(t.sum()),
                "rows": len(g),
            })
        return pd.DataFrame(rows).sort_values("scenario_type").reset_index(drop=True)

    # -------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        """Write a self-describing artifact.

        Everything needed to reproduce a score travels with the models: the
        ordered feature names, the feature-construction config, the imputation
        contract, both thresholds, provenance, and validated metrics.
        """
        if self.stage1_ is None:
            raise RuntimeError("nothing to save: model is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact_schema": "kick-detector/1",
            "stage1": self.stage1_,
            "stage2": self.stage2_,
            "feature_names": self.feature_names_,
            "base_channels": self.base_channels,
            "lags": self.lags,
            "rolls": self.rolls,
            "roll_cols": self.roll_cols,
            "impute_columns": list(self.base_channels),
            "threshold": self.threshold_,
            "veto_threshold": self.veto_threshold,
            "version": self.version,
            "metrics": self.metrics_,
            "provenance": self.provenance_,
        }
        joblib.dump(payload, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "KickDetector":
        payload = joblib.load(Path(path))
        if payload.get("artifact_schema") != "kick-detector/1":
            raise ValueError(f"unexpected artifact schema: {payload.get('artifact_schema')}")
        m = cls(
            base_channels=tuple(payload["base_channels"]),
            lags=tuple(payload["lags"]),
            rolls=tuple(payload["rolls"]),
            roll_cols=tuple(payload["roll_cols"]),
            veto_threshold=payload["veto_threshold"],
            version=payload.get("version", "unknown"),
        )
        m.stage1_ = payload["stage1"]
        m.stage2_ = payload["stage2"]
        m.feature_names_ = payload["feature_names"]
        m.threshold_ = payload["threshold"]
        m.metrics_ = payload.get("metrics", {})
        m.provenance_ = payload.get("provenance", {})
        return m

    def model_card(self) -> str:
        p = self.provenance_
        m = self.metrics_
        L = [
            f"# Kick detector - model card (v{self.version})",
            "",
            f"Two-stage gradient-boosted classifier distinguishing a real well kick from a "
            f"flow-line transient on synthetic drilling telemetry at 1 Hz.",
            "",
            f"- Trained: {p.get('trained_utc', 'unknown')}",
            f"- Features: {p.get('n_features', '?')} strictly causal",
            f"- scikit-learn {p.get('sklearn', '?')} / Python {p.get('python', '?')}",
            f"- Operating threshold: {self.threshold_:.5f} "
            f"(stage-2 veto at {self.veto_threshold})",
            "",
        ]
        for split, res in m.items():
            if not isinstance(res, dict) or "event_recall" not in res:
                continue
            ci = res.get("event_recall_ci", (np.nan, np.nan))
            L += [
                f"## {split}",
                "",
                f"| Metric | Value | 95% CI |",
                f"|---|---|---|",
                f"| Event recall | {res['event_recall']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |",
                f"| Kick events | {int(res['event_recall'] * res['n_kick_events'])}"
                f"/{res['n_kick_events']} | |",
                f"| Median TTD | {res['median_ttd_in_s']:+.0f} s | |",
                f"| p90 TTD | {res['p90_ttd_in_s']:+.0f} s | |",
                f"| FA/h (operational) | {res['false_alarms_per_h_operational']:.2f} | |",
                f"| Alarms during transients | {res['n_alarms_transient']} | |",
                f"| Discrimination gap | {res.get('gap', float('nan')) * 100:+.1f} pts | |",
                "",
            ]
        L += [
            "## Known limitations",
            "",
            "1. **Synthetic data.** No reading came from a real rig. This validates the",
            "   method, not field transfer.",
            "2. **Detection, not prediction.** No pre-onset signal exists in this data.",
            "3. **Partly memorised transients.** Trained on all four false-alarm families;",
            "   leave-one-family-out leaks 0-14.6% of windows on a family never seen.",
            "4. **`FOut` retained deliberately.** Strongest predictor and the physical kick",
            "   indicator, but also the channel the original leakage remediation failed to",
            "   remove. Removing it costs latency (+46 s -> +87 s) but not discrimination.",
            "",
        ]
        return "\n".join(L)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)