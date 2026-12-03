# Kick detector - model card (v1.0.0)

Two-stage gradient-boosted classifier distinguishing a real well kick from a flow-line transient on synthetic drilling telemetry at 1 Hz.

- Trained: 2026-10-11T15:13:54+00:00
- Features: 86 strictly causal
- scikit-learn 1.9.1 / Python 3.11.9
- Operating threshold: 0.94379 (stage-2 veto at 0.5)

## validation

| Metric | Value | 95% CI |
|---|---|---|
| Event recall | 1.000 | [1.000, 1.000] |
| Kick events | 73/73 | |
| Median TTD | +47 s | |
| p90 TTD | +78 s | |
| FA/h (operational) | 1.00 | |
| Alarms during transients | 0 | |
| Discrimination gap | +100.0 pts | |

## test

| Metric | Value | 95% CI |
|---|---|---|
| Event recall | 1.000 | [1.000, 1.000] |
| Kick events | 73/73 | |
| Median TTD | +44 s | |
| p90 TTD | +74 s | |
| FA/h (operational) | 1.05 | |
| Alarms during transients | 0 | |
| Discrimination gap | +100.0 pts | |

## Known limitations

1. **Synthetic data.** No reading came from a real rig. This validates the
   method, not field transfer.
2. **Detection, not prediction.** No pre-onset signal exists in this data.
3. **Partly memorised transients.** Trained on all four false-alarm families;
   leave-one-family-out leaks 0-14.6% of windows on a family never seen.
4. **`FOut` retained deliberately.** Strongest predictor and the physical kick
   indicator, but also the channel the original leakage remediation failed to
   remove. Removing it costs latency (+46 s -> +87 s) but not discrimination.
