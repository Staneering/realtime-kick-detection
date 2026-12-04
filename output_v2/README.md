# Kick Detection Competition Package — v2 (remediated)

This is a corrected rebuild of the original package (in the private working
copy, `kick_detection_competition/kick_detection_competition/output`, which is
not published here).

**The original `output/` directory was left untouched.** Everything here is
derived from it by `analysis/fix_package.py`, and the derivation is checked by
`analysis/verify_package.py`. Both scripts ship in this repo; the exploratory
`analysis/recheck_*.py` and `analysis/phase*.py` scripts stayed in the working
copy, so the tables they produced are published as recorded evidence rather
than as something you can regenerate with one command.

---

## Why v2 exists

The audit found two structural defects in v1 (full evidence in `STRATEGY.md`):

1. **The leakage remediation did not work.** `issue_resolution_report.md` claimed
   Issue 4 was resolved, but `FlowDiff` was still shipped. `FlowDiff = FOut - FIn`
   *exactly* (max error 8.9e-16) and correlates **0.999963** with `FOut`. Since `FIn`
   is nearly flat, `FlowDiff` was just `FOut` with a constant subtracted — a
   disguised copy of the very channel the leakage audit was about.
   `BTBR` was also still shipped and is **byte-identical** to `BDepth`.

2. **The data had no missing values at all**, which the source PDF explicitly
   requested at a 0.1%–0.5% level.

## What changed

| Change | v1 | v2 |
|---|---|---|
| `BTBR` | present (== `BDepth`) | **removed** |
| `FlowDiff` | present (r=0.999963 with `FOut`) | **removed** |
| White measurement noise | none | 0.1%–0.5% of each channel's std |
| Calibration drift | none | bounded random walk, 0.2%–1.0% of std |
| Quantisation | none | to per-channel sensor resolution (see feature dictionary) |
| Missing values | 0% | **0.30%** (PDF-requested band) |
| Format | CSV, 523.8 MB | **Parquet/zstd, 63.6 MB (8.2x smaller)** |
| Label distribution | — | **unchanged, bit-identical** |

Reproducibility: noise is deterministic per sequence via
`numpy.random.default_rng(sequence_id * 1009 + 7777)`. The same sequence always
receives the same noise, and no two sequences collide.

## Layout

```
data/train/        28 parquet parts, 700 sequences, 1,260,000 rows, 44.5 MB   (not published)
data/validation/    6 parquet parts, 150 sequences,  270,000 rows,  9.5 MB    (published)
data/test/          6 parquet parts, 150 sequences,  270,000 rows,  9.6 MB    (features only)
metadata_public.csv             per-sequence scenario description, train+validation rows
audit/feature_dictionary.csv    field, dtype, unit, sensor resolution, description
audit/data_manifest.csv         per-split row/sequence/file counts
audit/test_per_family.csv       per-scenario alarm behaviour on the held-out test split
audit/validation_threshold_curve.csv  recall/latency/FA/h as the threshold moves (validation)
audit/remediation_report.json   machine-readable summary of what was changed
audit/leakage_decision.md       why FOut was kept and how to disclose it
```

```python
import pandas as pd
df = pd.read_parquet("data/train/*.parquet")   # accepts a glob
```

Rows are contiguous by `Sequence_ID` and ordered by `timestamp_s`, so
`reshape(n_seq, 1800, n_feat)` works directly for sequence models.

## Label semantics

- `0` = normal
- `1` = real kick
- `2` = false alarm

`Event_Label` is **not present** in `data/test/`.

## Handling missing values

0.30% of sensor cells are `NaN`. **Do not feed NaNs to a model.** The verified
pipeline in the audit uses, per sequence:

1. forward-fill within `Sequence_ID`,
2. back-fill remaining gaps,
3. fill any residual NaN with the split's column median.

This is documented as a feature contract so every consumer applies the same rule.

## Verified properties

| Property | Result |
|---|---|
| Labels bit-identical to v1 | **yes** (1,260,000/1,260,000 rows) |
| `BTBR` / `FlowDiff` removed | **yes** |
| Task still learnable | AUC **0.9181** (v1 was 0.9173) |
| Task still genuinely temporal | order-destruction drop **+0.1524** |
| Top single feature | `FOut`, AUC 0.8610 (deliberate, see `leakage_decision.md`) |
| Missing-value rate | 0.2988%–0.3017% |

### Reference operating points (validation)

Produced by the Phase 1 baseline scripts, which stayed in the private working
copy (`analysis/phase1_gbm.py`, `analysis/phase1_verify.py`); the equivalent
reproducible path in this repo is `python -m ml.train`, which re-selects the
threshold on validation and writes both curves.

Alarms are counted as **episodes** (60 s refractory), not rows — a 200 s transient is one
alarm to a driller, not two hundred. False-alarm budget is the *operational* rate: every
alert outside a true kick window, divided by all elapsed time, **including alerts raised
during label-2 transients**.

| Budget | Fixed `FOut` threshold | GBM, levels only (15) | GBM + causal temporal (86) |
|---|---|---|---|
| 0.5 /h | 0.562 recall, +239 s | 0.630 recall, +316 s | **1.000 recall, +84 s** |
| 1.0 /h | 1.000 recall, +185 s | 0.918 recall, +300 s | **1.000 recall, +84 s** |
| 2.0 /h | 1.000 recall, +185 s | 1.000 recall, +283 s | **1.000 recall, +84 s** |

### Held-out test result — the number to quote

The operating point is chosen on validation; the test split is then scored
exactly once, with nothing tuned on it. Its row labels are **not** published
(see the top-level README), so this table is evidence, not something a visitor
can re-derive from the repo alone — `python -m ml.train` reproduces it against
the labels in a local copy of the package.

| Split | Event recall | Median TTD | p90 TTD | FA/h (operational) | Transient alarms | Gap |
|---|---|---|---|---|---|---|
| Validation (selection) | 73 / 73 | +49 s | — | 0.99 | 0 | +100.0 |
| **Test (held out)** | **73 / 73** | **+46 s** | **+78 s** | **1.07** | **1 of 38** | **+97.4** |

95% CIs on test (block bootstrap over sequences): recall [1.000, 1.000], TTD [+43, +51] s,
operational FA/h [0.88, 1.27]. Reproduce with `analysis/phase4_test_eval.py`.

The operating point transferred: TTD drifts −3 s and the false-alarm rate +0.08/h. One
transient event of 38 escapes the veto, so the discrimination gap is **+97.4 points, not a
perfect 100** — quote it as "about 97".

#### Two evaluations of the same test split — read this before quoting either

This repo carries two test-split numbers, and they differ slightly:

| Source | Median TTD | p90 | FA/h (operational) | Transient episodes | Gap |
|---|---|---|---|---|---|
| `audit/phase4_test_eval.csv` — standalone audit script, run 2026-10-11 00:01 | +46 s | +78 s | 1.07 | 1 of 38 | +97.4 |
| `models/metrics.json` — the shipped artifact's own `evaluate()` | +44 s | +74 s | 1.05 | **0 of 38** | +100.0 |

They are not the same run: the audit table came from a separate script with its
own threshold selection on its own grid, roughly 16 hours before the final
artifact was fitted and saved. **The artifact's numbers are the ones to quote**,
because they are the ones `models/kick_detector_v1.joblib` reproduces — the GUI
computes them live, and `audit/test_per_family.csv` agrees with them (zero
transient windows fired in all 14 families). The audit row is kept rather than
deleted because it is the honest record of a run where one transient slipped
past the veto, and the difference is one episode at a marginally different
operating point, not a contradiction about whether the detector works.

At a matched 1.0 false alarms/hour, with block-bootstrap CIs over sequences:

| Detector | Event recall | Median TTD | FA/h (normal rows) | FA/h (operational) |
|---|---|---|---|---|
| Fixed `FOut` threshold (p85 of train) | 73 / 73 | +174 s [+156, +203] | 1.20 [0.97, 1.46] | 0.96 [0.80, 1.13] |
| GBM + causal temporal | 73 / 73 | **+64 s [+56, +72]** | **0.63 [0.45, 0.83]** | 1.00 [0.84, 1.16] |

Two things to read off this. The **temporal features are the entire result** — a GBM on
instantaneous levels alone is *worse than no model* at a 1.0/hour budget. And the alert
burden is only reallocated: the GBM's extra speed is paid for with 37 alarms raised during
transients, against the fixed-threshold rule's zero.

## What v2 does *not* fix

These are properties of the upstream generator and cannot be repaired by
re-packaging. They must be addressed by regenerating the data, or disclosed:

1. **No pre-onset signal exists.** Using only the 120 s before onset gives
   AUC 0.5516. This is a *detection* benchmark, not a *prediction* one.
2. ~~**The system does not discriminate a kick from a transient.**~~ **Resolved in Phase 2 by
   retargeting.** A single model trained on `(label != 0)` fires inside 100% of kick windows
   *and* 100% of transient windows — a gap of 0.0 points, Youden's J +0.46. Adding a second
   stage trained on kick-vs-transient only closes it completely: **+100.0 points, zero
   transient alarms, 73/73 kicks at +49 s median TTD and 0.99 operational FA/h** — faster and
   cleaner than the single-stage model at the same alert burden. See `STRATEGY.md` §3.10 and
   `analysis/phase2_twostage.py`.
3. **Median detection latency is +64 s** at matched alert burden, against the 10-second
   benchmark in the cited literature.
4. **`FOut` is the dominant predictor** — kept deliberately, see `leakage_decision.md`.
5. **51.2% of normal rows exceed the 5th percentile of kick rows** on `FOut`,
   so no single threshold separates the classes. Use event-level metrics.
6. **Effective sample size varies hugely by scenario**: `FOut` integrated
   autocorrelation time is ~196 s on kick sequences but ~12.5 s on normal ones
   (≈9 vs ≈144 independent samples per 1800-row sequence). Bootstrap over
   sequences, never i.i.d.