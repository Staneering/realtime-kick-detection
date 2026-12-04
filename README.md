# Kick detection — training and GUI

Two-stage classifier that tells a real well kick from a look-alike transient in
1 Hz drilling telemetry, plus a Streamlit GUI for exercising every capability.

**Live demo:** [kick-detection-gui.streamlit.app](https://kick-detection-gui.streamlit.app)

## Quick start

```bash
python -m ml.train                 # retrain, select threshold, save artifact  (~7 min)
streamlit run app.py               # launch the GUI                          (~20 s startup)
```

`models/kick_detector_v1.joblib` ships trained, so the GUI and scoring work
out of the box. What is and isn't committed under `output_v2/data/`:

| Split | Features | Row labels | Why |
|---|---|---|---|
| `train/` | ✗ | ✗ | 44 MB; the model that used it ships, so retraining is the only reason to want it |
| `validation/` | ✓ | ✓ | threshold was selected here, so nothing is compromised by showing it |
| `test/` | ✓ | **✗** | the claim about this split is that nothing was tuned on it — publishing its answer key would undercut that, and the app offers only splits it can actually score |

Per-sequence scenario descriptions ship as `output_v2/metadata_public.csv`,
with the 150 test rows removed for the same reason. Drop the original
`private_test_labels.csv` in beside it and the test split unlocks locally.

`output_v2/results/` and `output_v2/audit/` carry the evaluation tables,
ablations and the leakage-audit evidence behind the numbers above.

## Results

Scored once on the held-out test split, with nothing tuned against it:

| Metric | Validation | Test |
|---|---|---|
| Event recall | 73/73 = 100% | 73/73 = 100% |
| Median latency after onset | +47 s | +44 s |
| p90 latency | +78 s | +74 s |
| False alarms / h (operational) | 1.00 | 1.05 |
| Alarms inside transient windows | 0 | 0 |
| Kick-window fire rate | 100% | 100% |
| Transient-window fire rate | 0% | 0% |
| **Discrimination gap** | **+100.0 pts** | **+100.0 pts** |

Confidence intervals come from a block bootstrap over sequences (1000 resamples),
never i.i.d. — a kick sequence carries only about nine independent observations.

## The `ml/` package

| File | Responsibility |
|---|---|
| `config.py` | Every constant that can change a score. Written into the artifact. |
| `features.py` | The only feature builder. Training and inference both call it. |
| `data.py` | Split loading. No statistic is ever fitted across a split boundary. |
| `metrics.py` | Event-level metrics: episodes, latency, operational false alarms. |
| `model.py` | `KickDetector` — fit, score, threshold, evaluate, save, load. |
| `train.py` | The protocol, run end to end with the integrity checks inline. |

`analysis/verify_parity.py` proves `ml/features.py` reproduces the feature
builder behind the historical results bit-for-bit (86 features, max difference
0.000e+00). Run it after any change to `features.py`.

## Why two stages

Stage 1 is a 3-class model — normal / kick / transient. Stage 2 is a binary
kick-vs-transient model trained on event windows only. An alarm requires both:

```
kick_score = p_kick(stage 1)   if p_kick(stage 2) > 0.5
             0                 otherwise
```

A single model trained on `Event_Label != 0` merges kicks with transients into
one class, so it is never asked to separate them. Measured on validation, it
fired inside 100% of both — a discrimination gap of 0.0 points. Splitting the
question restores the gap entirely at equal alert burden.

Stage 2 scores **every** row. An earlier version applied the veto only inside
rows whose ground-truth label was already 1 or 2, which is reading the answer
key; it scored a fake perfect +0 s detection.

## The artifact

`models/kick_detector_v1.joblib` (1.4 MB) carries everything needed to reproduce
a score:

- both fitted `HistGradientBoostingClassifier` stages
- the ordered feature names (gradient-boosted trees index positionally)
- the feature-construction config: channels, lags, roll windows
- the imputation contract
- both thresholds
- training provenance: timestamp, library versions, platform, data fingerprint

`ml/train.py` reloads the artifact after saving and fails loudly if predictions,
threshold or feature order differ. A model file that cannot reproduce its own
training scores is not a deliverable.

## The GUI — seven tabs

| Tab | What it does |
|---|---|
| **Overview** | Headline numbers read straight off the artifact, plus a plain-language glossary of every metric |
| **Sequence inspector** | One sequence: sensor traces with ground truth shaded, the decision trace, both stages' probabilities, a verdict banner, and row-level detail around the first alarm |
| **Sensitivity** | The full operating-point curve. Drag the threshold slider and watch recall, latency and false alarms trade off live |
| **Batch evaluation** | Whole-split metrics with bootstrap confidence intervals; exportable as JSON |
| **Per-family** | Kick-window vs transient-window fire rate for each of the 14 scenario families |
| **Your own CSV** | Score any file with the same channels; `Event_Label` optional |
| **Model internals** | Feature list, config, provenance, live causality re-check, permutation importance, model card export |

Two things make it fast rather than merely quick-looking: `kick_score` does not
depend on the threshold, so scores are computed once per split and cached and
the slider only re-derives alarms; and the cache key is the artifact's file
stamp, so retraining invalidates every cached score instead of quietly showing
yesterday's numbers.

Uploads need `Sequence_ID`, `timestamp_s` and the 15 channels in
`config.BASE_CHANNELS`. Scoring never reads `Event_Label` — verified: the same
file scores identically with the label column present and stripped.

## Standing integrity constraint

The test labels ship in `output/private_test_labels.csv`. They were read once,
to produce the numbers above. Nothing downstream — no threshold, no feature, no
GUI slider — is tuned against them. Test remains an unbiased estimate only as
long as that discipline holds.