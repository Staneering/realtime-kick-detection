"""Train the two-stage kick detector and persist a self-describing artifact.

Protocol - deliberately boring, because discipline is what makes a number mean
something:

    fit       both stages on TRAIN only
    select    the operating threshold on VALIDATION only
    score     TEST exactly once, with nothing tuned on it
    verify    reload the saved artifact and require identical predictions

The test labels ship in `output/private_test_labels.csv` and are read here for
the first time. Reading them a second time, or tuning against them, silently
converts the only unbiased estimate this project has into a validation score.

Run:  python -m ml.train
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import features as F
from . import metrics as M
from .model import SCORE_COL, KickDetector, _json_default

ARTIFACT = C.MODEL_DIR / "kick_detector_v1.joblib"
CARD = C.MODEL_DIR / "MODEL_CARD.md"
# Named for the split each table is actually computed on. Both used to say
# "train": the curve comes from select_threshold(va, ...) and the family table
# from per_family(te), so neither described the training split at all.
CURVE = C.ROOT / "output_v2" / "audit" / "validation_threshold_curve.csv"
FAM = C.ROOT / "output_v2" / "audit" / "test_per_family.csv"


def main() -> None:
    t0 = time.time()
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"artifacts -> {C.MODEL_DIR}\n")

    # ---------------------------------------------------------------- data
    print("[1/6] loading splits", flush=True)
    tr = D.load_split("train")
    va = D.load_split("validation")
    te = D.load_split("test")
    for n, d in (("train", tr), ("validation", va), ("test", te)):
        print(f"      {n:<11} {len(d):>9,} rows  {d.Sequence_ID.nunique():>4} sequences  "
              f"labels {dict(d.Event_Label.value_counts().sort_index())}")

    # ---------------------------------------------------------- causality
    print("\n[2/6] causality audit (truncate the future, require identical features)",
          flush=True)
    checked, changed = F.test_causality(tr, n_sequences=60, cutoff=900)
    print(f"      {checked} temporal features checked, {changed} changed under truncation")
    if changed:
        raise SystemExit("FAIL: a feature reads the future. Every number would be invalid.")
    ok_cut = F.check_cutoff_respected(tr, [int(s) for s in tr.Sequence_ID.unique()[:25]], 1200)
    print(f"      online replay test at t=1200 s: {'PASS' if ok_cut else 'FAIL'}")
    if not ok_cut:
        raise SystemExit("FAIL: online replay diverges from full-data scoring.")

    # ----------------------------------------------------------------- fit
    print("\n[3/6] fitting both stages on TRAIN only", flush=True)
    model = KickDetector().fit(tr)

    # ------------------------------------------------------------- select
    print("\n[4/6] selecting the operating threshold on VALIDATION only", flush=True)
    sel = model.select_threshold(va, budget=C.FA_BUDGET_PER_H)
    s = sel["validation_at_selected"]
    print(f"      threshold {sel['threshold']:.5f}  recall {s['event_recall']:.3f}  "
          f"TTD {s['median_ttd_in_s']:+.0f} s  FA/h {s['false_alarms_per_h_operational']:.2f}")
    sel["curve"].to_csv(CURVE, index=False)

    # ------------------------------------------------------------ evaluate
    print("\n[5/6] evaluating", flush=True)
    m = {}
    m["validation"] = model.evaluate(va, split_name="validation (threshold selection set)")
    m["test"] = model.evaluate(te, split_name="test (held out)")
    for split, res in m.items():
        print(f"      {split:<11} recall {res['event_recall']:.3f} "
              f"TTD {res['median_ttd_in_s']:+.0f} s (p90 {res['p90_ttd_in_s']:+.0f})  "
              f"FA/h {res['false_alarms_per_h_operational']:.2f}  "
              f"transient alarms {res['n_alarms_transient']}  "
              f"gap {res['gap'] * 100:+.1f} pts")
    model.metrics_ = m
    model.per_family(te).to_csv(FAM, index=False)

    # --------------------------------------------------------------- save
    print("\n[6/6] saving artifact and verifying round-trip", flush=True)
    model.save(ARTIFACT)
    print(f"      wrote {ARTIFACT.name}  "
          f"({ARTIFACT.stat().st_size / 1e6:.1f} MB, {len(model.feature_names_)} features)")

    reloaded = KickDetector.load(ARTIFACT)
    probe = va[va.Sequence_ID.isin(va.Sequence_ID.unique()[:40])]
    a = model.score_frame(probe)[SCORE_COL].to_numpy()
    b = reloaded.score_frame(probe)[SCORE_COL].to_numpy()
    same = bool(np.allclose(a, b, rtol=0, atol=0))
    thr_same = model.threshold_ == reloaded.threshold_
    names_same = model.feature_names_ == reloaded.feature_names_
    print(f"      round-trip: identical predictions {same}, threshold preserved {thr_same}, "
          f"feature order preserved {names_same}")
    if not (same and thr_same and names_same):
        raise SystemExit("FAIL: the saved artifact does not reproduce training scores.")

    (CARD := C.MODEL_DIR / "MODEL_CARD.md").write_text(model.model_card(), encoding="utf-8")
    (C.MODEL_DIR / "metrics.json").write_text(
        json.dumps(m, indent=2, default=_json_default), encoding="utf-8")
    print(f"      wrote {CARD.name} and metrics.json")
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()