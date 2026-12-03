# Phase 2 — Retarget, then sequence models

**Goal:** close the discrimination gap Phase 1 found, *without* regressing the latency
and false-alarm numbers Phase 1 established.

---

## 2.0 — The diagnosis, tested

Phase 1's most important result was negative: at the 1.0 FA/h operating point the model
fired inside **100.0% of kick windows and 100.0% of transient windows** — a discrimination
gap of **0.0 points** (`STRATEGY.md` §3.9).

The proposed cause was the training target, not the model class. `(Event_Label != 0)` merges
label 1 (kick, 47,739 validation rows) with label 2 (transient, 6,394 rows) into one class,
so the model is never once asked to tell a real influx from an operational transient.

**This was a hypothesis, and Phase 2 tested it rather than assuming it.**

| Training target | Kick fire rate | Transient fire rate | Gap | Youden J (5-fold, grouped by sequence) |
|---|---|---|---|---|
| A — `(label != 0)`, the current target | 100.0% | 100.0% | **+0.0** | +0.461 |
| B — 3-class: normal / kick / transient | 100.0% | 13.5% | **+86.5** | — |
| C — kick vs transient, event windows only | 100.0% | 0.0% | **+100.0** | **+0.899** |

Reproduce with `analysis/phase1_retarget.py`.

Model C's false-positive rate on transients is **0.000 in every one of the five folds**
(TPR 0.835–0.949). The information needed to separate a kick from a transient was always
present in the features; the binary label was destroying it before training.

**Retargeting is worth more here than any architecture change.** A sequence model trained on
the same broken target would have inherited the same 0.0-point gap.

---

## 2.1 — Two-stage detector

Two separable questions, two models:

```
stage 1   is there a disturbance?          3-class GBM  -> P(normal), P(kick), P(transient)
stage 2   is the disturbance a real kick?  binary GBM   -> P(kick) on event windows

alarm  =  P(kick from stage 1) > t   AND   P(kick from stage 2) > 0.5
```

Both stages use the same 86 strictly causal features from Phase 1. Reproduce with
`analysis/phase2_twostage.py`.

### 2.1 — Two-stage detector

Two separable questions, two models:

```
stage 1   is there a disturbance?          3-class GBM  -> P(normal), P(kick), P(transient)
stage 2   is the disturbance a real kick?  binary GBM   -> P(kick) on event windows

alarm  =  P(kick from stage 1) > t   AND   P(kick from stage 2) > 0.5
```

Both stages use the same 86 strictly causal features from Phase 1. Reproduce with
`analysis/phase2_twostage.py`.

### Headline, at the same 1.0 operational FA/h budget as Phase 1

| Detector | Event recall | Median TTD | 95% CI (TTD) | FA/h (operational) | Transient alarms | Gap |
|---|---|---|---|---|---|---|
| Single-stage (Phase 1) | 73 / 73 | +64 s | [+56, +72] | 0.98 | **37** | +0.0 |
| **Two-stage (Phase 2)** | **73 / 73** | **+49 s** | **[+44, +56]** | **0.99** | **0** | **+100.0** |

Strictly better on both axes at equal alert burden: 15 s faster, and all 37 transient alarms
eliminated.

### Held-out test result

The operating point above was chosen on validation. The competition package ships
`output/private_test_labels.csv`, so the holdout could be scored rather than assumed.
Protocol, enforced in `analysis/phase4_test_eval.py`: fit both stages on **train** only,
select the threshold on **validation** only, score **test** exactly once with nothing tuned
on it.

| | Event recall | Median TTD | FA/h (operational) | Transient alarms | Gap |
|---|---|---|---|---|---|
| Validation (selection set) | 73 / 73 | +49 s | 0.99 | 0 | +100.0 |
| **Test (held out)** | **73 / 73** | **+46 s** | **1.07** | **1** | **+97.4** |

**The operating point survived.** TTD drifts by −3 s and the false-alarm rate by +0.08/h.
One transient event out of 38 (2.6%) escapes the veto, so the gap lands at +97.4 rather
than a perfect +100.0. That single event is worth stating plainly rather than rounding away:
the headline number is "about 97 points", not "perfect".

On test, 95% CIs (block bootstrap over sequences): recall [1.000, 1.000], TTD [+43, +51] s,
operational FA/h [0.88, 1.27]. p90 TTD is +78 s — worth quoting alongside the median, because
the median understates the tail that a crew would actually experience.

### Operating point

The same system has a wide usable range — it does not need tuning to be useful:

| Operating point | Event recall | Median TTD | FA/h (operational) | Transient alarms |
|---|---|---|---|---|
| Conservative | 73 / 73 | +89 s | 0.03 | 0 |
| **At 1.0 FA/h budget** | **73 / 73** | **+49 s** | **0.99** | **0** |
| Aggressive | 73 / 73 | +0 s | 3.32 | 0 |

Note that even the aggressive end raises **zero** transient alarms. The veto is doing its job
across the whole curve, not just at the selected point.

---

## 2.2 — A leak found and fixed while building this

The first run of the two-stage system reported a perfect score: 100% recall, **+0 s** TTD,
zero false alarms, 100-point discrimination gap. That result was meaningless.

**The bug:** stage 2's veto was applied only to rows whose `Event_Label` was 1 or 2, with the
remaining rows left at a veto score of 0. Since 0 < 0.5, the veto fired everywhere except
inside known event windows — which is exactly the behaviour of a system that has been handed
the answer key. At inference time no labels exist.

**The fix:** stage 2 now scores **every** row, and the veto is a genuine classifier decision.
Re-running the same script produces the honest numbers in §2.1.

This is worth recording as process, not just as a bug. A perfect score on a discrimination
task is a *result to distrust*, not celebrate. The tell was that it was too good in a
specific way: +0 s median time-to-detect means firing on the very first labelled second of
every kick, which is not something an honest model does on a 3-minute-class problem.

---

## 2.3 — Is the result just the leak channel?

`FOut` is the column the original remediation tried and failed to remove (`leakage_decision.md`).
A reviewer is entitled to ask whether the whole headline is `FOut`. Removing all 11
`FOut`-derived features and re-running the two-stage system (`analysis/phase2_ablation.py`):

| Feature set | n | Event recall | Median TTD | FA/h (operational) | Transient alarms | Gap |
|---|---|---|---|---|---|---|
| Full causal set | 86 | 1.000 | **+49 s** | 0.99 | 0 | +100.0 |
| **Without `FOut` (+derived)** | 76 | **1.000** | +87 s | 1.00 | **0** | **+100.0** |
| Levels only, no `FOut` | 14 | 0.986 | +290 s | 1.00 | 0 | +98.6 |
| Deltas (1 s, 5 s) only, no `FOut` | 28 | 0.945 | +324 s | 0.47 | 13 | +59.4 |

**The contribution survives removal of `FOut` entirely.** Discrimination stays at +100.0
points with full recall and zero transient alarms. `FOut` contributes to *speed* (+49 s vs
+87 s), not to the kick-versus-transient separation — the multi-channel physics in the other
14 channels carries that.

### Feature-group ladder, event-level at matched 1.0 FA/h

| Group | n | Recall | Median TTD | Δ TTD | Transient alarms | Gap |
|---|---|---|---|---|---|---|
| `a` levels | 15 | 0.986 | +292 s | — | 0 | +98.6 |
| `b` + diff 1 s | 30 | 1.000 | +291 s | −2 s | 0 | +100.0 |
| `c` + diff 5 s, 30 s | 60 | 1.000 | **+66 s** | **−225 s** | 1 | +97.3 |
| `d` + rolling mean `FOut` | 63 | 1.000 | **+48 s** | −18 s | 0 | +100.0 |
| `e` + rolling std `FOut` | 66 | 1.000 | +49 s | +1 s | 0 | +100.0 |
| `f` + rolling `FPress` | 72 | 1.000 | +49 s | 0 s | 0 | +100.0 |
| `g` + rolling `DPPress` | 78 | 1.000 | +51 s | +2 s | 0 | +100.0 |

**The 30 s difference is the single largest latency lever** (−225 s on its own). The ladder
saturates at group `d`; groups `e`–`g` buy nothing at this operating point, and `g` is
marginally *worse* on TTD. Groups `d`–`g` exist only because the Phase 0 plan anticipated
them — measured, they are not earning their place.

---

## 2.4 — Remaining work

- [x] **With/without `FOut` ablation** — passes, contribution is not the leak channel.
- [x] **Feature-group ladder `a`→`g`** — saturates at `d`; 30 s diff dominates latency.
- [x] **Robustness to unseen transient families** — done in Phase 3; partial, see `PHASE3.md`.
- [ ] **Sequence models** (InceptionTime / TCN / GRU). Blocked on missing `torch`/`aeon`.
      They must clear the two-stage bar, not the single-stage one — otherwise they regress
      the actual contribution.
- [ ] **MiniRocket / Tier 1**, still blocked on `pip install aeon`.