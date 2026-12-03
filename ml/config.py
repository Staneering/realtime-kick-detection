"""Configuration for the kick detector.

Every constant that affects a model's output lives here, and is written INTO the
saved artifact. Nothing that influences a score may be hard-coded at the call site
- that is how training/serving skew happens.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(r"C:\Users\HomePC\Documents\kick_detection_competition")

# ---- data -----------------------------------------------------------------
DATA_V2 = ROOT / "output_v2" / "data"
ORIG_OUTPUT = (ROOT / "kick_detection_competition" /
               "kick_detection_competition" / "output")
MODEL_DIR = ROOT / "models"

ROWS_PER_SEQ = 1800
SAMPLE_RATE_HZ = 1.0

# ---- physical channels the model reads ------------------------------------
# Deliberately excludes BDepth (constant within a sequence, so it is a disguised
# sequence ID) and BTBR / FlowDiff (removed in v2 as duplicate channels).
BASE_CHANNELS: tuple[str, ...] = (
    "CircFlow", "FRate", "FPress", "DPPress", "CPress", "FIn", "FOut",
    "RoPen", "WoBit", "HLoad", "WBoPress", "MPS1", "MPS2", "MPS3", "STP",
)

# ---- causal feature construction ------------------------------------------
# Backward-looking only. No centred windows, no forward fill across an event
# boundary, no statistic fitted across splits. Verified bit-identical under
# truncation - see ml/tests/test_causality.py.
LAGS: tuple[int, ...] = (1, 5, 30)
ROLLS: tuple[int, ...] = (10, 30, 60)
ROLL_COLS: tuple[str, ...] = ("FOut", "FPress", "DPPress")

NON_FEATURE_COLS: tuple[str, ...] = ("Sequence_ID", "timestamp_s", "Event_Label")

# ---- decision rule ---------------------------------------------------------
# Stage 2 veto threshold: a disturbance whose P(kick) is at or below this is
# treated as a transient and suppressed. Fixed from Phase 2, never tuned on test.
VETO_THRESHOLD = 0.5

# Operating budget: operational false alarms per hour (every alert outside a true
# kick window, divided by all elapsed time, INCLUDING alerts during label-2 rows).
FA_BUDGET_PER_H = 1.0

# Alert de-duplication: one alarm per this window, so a 200 s transient is one
# alarm to a driller rather than two hundred.
REFRACTORY_S = 60.0

# ---- labels ----------------------------------------------------------------
LABEL_NORMAL, LABEL_KICK, LABEL_TRANSIENT = 0, 1, 2

LABEL_MEANING = {
    0: "normal drilling",
    1: "kick (real influx)",
    2: "transient (look-alike disturbance)",
}

# ---- training --------------------------------------------------------------
RANDOM_STATE = 0
MAX_ITER = 200
MODEL_VERSION = "1.0.0"