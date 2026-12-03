# Phase 1 — Baselines

**Goal:** establish honest, event-level reference numbers *before* any model
complexity, so every later gain is measurable and defensible to a panel.

Phase 0 fixed the data. Phase 1 answers one question: **how much does each
modelling idea actually buy, measured the way drilling cares about?**

---

## Why baselines come first

Three facts from Phase 0 make this non-optional:

1. **AUC is the wrong headline here.** A fixed `FOut` threshold already reaches
   AUC 0.565. Any model that reports only AUC will look impressive while saying
   nothing useful about detection.
2. **Alert burden is the binding constraint**, not accuracy. At 0.99 the GBM
   collapses from 73/73 to 29/73 kicks — the operating window is narrow.
3. **Temporal features are doing most of the work**, and that is exactly the
   thing a naive tabular model misses.

The deliverable of Phase 1 is therefore not "a model". It is **a measurement
harness plus a ladder of reference points** that Phase 2 must climb.

---

## 1.0 — Evaluation harness *(the real deliverable)*

Everything else depends on this. Build it first, keep it deterministic, reuse it
unchanged through Phases 2–4.

- [ ] **Loader** — v2 Parquet, the documented imputation contract
      (ffill → bfill → column median, per sequence), group-aware throughout.
- [ ] **Event-level metrics module**
  - median and p90 **time-to-detect** (seconds after true onset)
  - **event-level recall** — fraction of kick events detected before event end
  - **false alarms per hour** of normal drilling
  - per-family breakdown across the 4 false-alarm families
      (OpTransient, PitFluctuation, PumpSurge, SensorSpike)
- [ ] **Operating-point sweep** — FA/h vs coverage curve, so detectors are always
      compared at *matched* false-alarm rate, never at default cuts.
- [ ] **Block bootstrap over sequences** for 95% CIs. Never i.i.d. — effective
      sample size is ~9 per kick sequence (Phase 0 §3.7).
- [ ] Unit tests: a synthetic detector with known TTD/FA-rate must score exactly.
- [ ] CLI: `python eval.py --model <name> --split val` → one metrics row.

**Done when:** two different detectors produce reproducible, CIs-annotated rows
that are directly comparable.

## 1.1 — Tier 0: no-model baselines *(the honesty floor)*

- [x] Fixed `FOut` threshold, swept across percentile range → the reference
      FA/h vs coverage curve. Measured: **+174 s median TTD at 0.96 operational FA/h**
      with 73/73 recall; **+185 s at a 0.5 FA/h budget with 56.2% recall**.
- [x] Also: simple `FlowDiff`-style rule, and per-channel best-single-feature.
- [x] Record in the harness as `tier0_fout_threshold`.

**This is the number every model must beat at matched alert burden.**

## 1.2 — Tier 2: GBM + temporal features *(highest value — do this before Tier 1)*

Measured on v2 already, all features strictly causal:

| Feature set | AUC |
|---|---|
| levels only (15) | 0.9184 |
| + diff(1s, 5s) — 45 feats | 0.9341 |
| + diff(1s, 5s, 30s) — 60 feats | 0.9662 |
| + rolling mean 10/30/60 s — 27 feats | **0.9718** |

**+0.053 AUC from temporal features alone** — larger than anything Phase 2 is
likely to add. Build the full causal feature set:

- [ ] `a` levels (baseline)
- [ ] `b` 1 s / 5 s / 30 s deltas
- [ ] `c` rolling mean, std, slope over 10 / 30 / 60 s
- [ ] `d` cross-channel physics residuals — expected `FOut` given `FRate`,
      `CircFlow`, `FDensity`; the *residual* is the physically meaningful part
- [ ] `e` cumulative volumetric flow difference — the real pit-gain proxy
      (instantaneous difference is not what pit gain measures)
- [ ] `f` per-sequence normalisation — removes the generator's `seq_offset`
      nuisance variable the model would otherwise waste capacity on
- [ ] `g` engineering / pump-stroke features — the generator's `period1` (45–120 s)
      and `period2` (180–480 s) are pump-stroke periodicity; encoding stroke
      count/phase is the drilling-standard feature family
- [ ] **Ablation ladder**: add `a`→`g` one group at a time, report the
      *event-level* delta, not just AUC

## 1.3 — Causality and leakage self-audit *(gate, not a formality)*

- [ ] Every feature **strictly backward-looking**. No centred rolling windows,
      no forward-fill-across-event, no interpolation that reads the future.
- [ ] Features computed **independently per split** — never fitted or scaled
      across train/val/test boundaries.
- [ ] Test: shift the val set's timeline by +1 s and confirm predictions degrade
      gracefully rather than depending on absolute time position.
- [ ] Confirm `BDepth` is excluded or explicitly justified (constant within
      sequence ⇒ a disguised sequence ID).

**A single centred rolling mean invalidates every number in the project.**

## 1.4 — Tier 1: MiniRocket *(blocked — install first)*

- [ ] `pip install aeon` — **currently missing**, as are `sktime` and `torch`
      (checked Phase 0). MiniRocket needs one of them.
- [ ] Window-length sweep: 60 / 180 / 600 / 1800 s.
- [ ] MiniRocket + ridge.

Rationale: near-deep-learning-equal accuracy at orders of magnitude less compute,
so it is the strongest *non-deep* reference. **Sequence this after 1.2** — Tier 2
is higher value and needs no new dependency.

---

## Deliverable

**One table**, the backbone of Chapter 4. All figures episode-based with a 60 s refractory
period; false-alarm rate is the *operational* one — every alert outside a true kick window
divided by all elapsed time, **including alerts raised during label-2 transients**.

| Tier | Method | Event recall @1.0 FA/h | Median TTD | FA/h (operational) | 95% CI |
|---|---|---|---|---|---|
| 0 | Fixed `FOut` threshold (p85) | 73 / 73 | +174 s | 0.96 | TTD [+156, +203], FA/h [0.80, 1.13] |
| 2 | GBM, levels only (15) | 67 / 73 | +300 s | 1.00 | — |
| 2 | **GBM + causal temporal (86)** | **73 / 73** | **+64 s** | 1.00 | TTD [+56, +72], FA/h [0.84, 1.16] |
| 1 | MiniRocket | — | blocked on `aeon` | — | — |

Plus the ablation ladder showing what each feature group bought — **still outstanding**.

---

## Findings

**What Phase 1 established.**

1. **Causality audit passes.** All 63 backward-looking temporal features are bit-identical
   when the future is truncated away. No feature peeks. (`phase1_verify.py`)
2. **The temporal features are the entire model result.** A GBM on the 15 instantaneous
   channel levels is *worse than no model at all* at a 1.0 FA/h budget — 67/73 at +300 s,
   against the threshold rule's 73/73 at +174 s. Diff and rolling features are what turn it
   into a clear win.
3. **Detection latency improves 2.7×** at matched recall and matched alert burden:
   +174 s → +64 s median TTD.
4. **False alarms on clean drilling halve**: 0.63/h vs 1.20/h for the fixed-`FOut` rule.

**What Phase 1 did not establish — and this is the project's central claim.**

5. **The system does not discriminate a kick from a transient.** At the 1.0 FA/h operating
   point it fires inside **100.0% of kick windows and 100.0% of transient windows** — a
   discrimination gap of **0.0 points**. Alarms per hour of transient time:

   | Family | Transient h | Alarms | Per hour |
   |---|---|---|---|
   | `OpTransient` | 0.49 | 9 | 18.4 |
   | `PitFluctuation` | 0.66 | 10 | 15.1 |
   | `PumpSurge` | 0.47 | 10 | 21.1 |
   | `SensorSpike` | 0.15 | 8 | 52.9 |
   | **Total** | **1.78** | **37** | **20.8** |

   Event-window-only discrimination, threshold tuned on that distinction and validated by
   5-fold grouping over sequences: **Youden's J = +0.46** (TPR 0.90, FPR 0.43).

   The root cause is the training target, not the model class: `(Event_Label != 0)` merges
   label 1 (kick) with label 2 (transient), so the model is never once asked to separate
   them. The fixed-`FOut` rule raises **zero** transient alarms, so the alert burden is
   *reallocated* from normal rows to transients rather than reduced overall.

6. **A metric bug was found and fixed mid-phase.** The harness counted false alarms only on
   `Event_Label == 0` rows, which excluded the label-2 transient windows entirely — so the
   first pass reported "0 alarms in all four false-alarm families." That was blindness to
   exactly the population the project exists to reject. `harness.py` now reports
   `false_alarms_per_h_total`; the old figure is retained as a lower bound.

**Gate outcome: PASS on Phase 1's own terms, FAIL on the project's.** The baselines are
solid and reproducible. But Phase 2's first job is retargeting, not architecture.

> **Resolved 2026-10-10.** Finding 5 was diagnosed as a target-design problem and tested in
> Phase 2 — it was correct. Retraining with a separate kick-vs-transient stage closes the gap
> from **+0.0 to +100.0 points**, eliminates all 37 transient alarms, and *also* cuts median
> TTD from +64 s to +49 s at the same alert burden. See `PHASE2.md`.

---

## Explicit non-goals

Out of scope for Phase 1 — do **not** let these leak in:

- **No deep models.** InceptionTime / TCN / GRU are Phase 2.
- **No anomaly detection.** Phase 3.
- **No serving, dashboard, or alert path.** Phase 4.
- **Do not tune to maximise AUC.** Tune for event recall at a fixed FA budget —
  otherwise the model will be optimised for a metric nobody in drilling uses.

---

## Gate to Phase 2

- [x] Tier 2 beats Tier 0 at **matched** false-alarm rate, on event-level metrics
- [x] CIs reported (block bootstrap over sequences, 1000 resamples)
- [x] All features pass the causality audit (63/63)
- [x] Harness is reusable and deterministic
- [ ] **Ablation ladder `a`→`g` complete**, including the with/without-`FOut` run
- [ ] **A metric that measures the claimed contribution** — transient rejection, per family

---

## Known risks entering this phase

1. **MiniRocket is blocked** on a missing dependency (`aeon`, `sktime`, `torch` all
   absent). Fall back to documenting it as unavailable rather than silently dropping Tier 1.
2. **~3-minute detection lag will not improve here.** Phase 0 §3.3 showed no pre-onset
   signal exists. *Partially retired:* Phase 1 did achieve a latency win, but a 2.7× cut
   from +174 s to +64 s is an engineering improvement on a weak baseline, not a latency
   result. Do not let Phase 2 be sold as fixing latency.
3. **~~The operating window is narrow~~** — retired. At episode-based counting the recall
   curve is flat across a 0.5–10 FA/h budget; the apparent narrowness was an artifact of
   counting alarm rows. Hysteresis is still needed for serving, but it is not a detection
   constraint.
4. **`FOut` remains the dominant single feature** (AUC 0.861). Tier 2's gains must be shown
   *with and without* `FOut`, or a reviewer will attribute all of it to the leak.
5. **The central claim is not met** (finding 5 above). Phase 2 must not present latency and
   normal-drilling false-alarm gains as if they were transient discrimination. They are
   different quantities and only one of them is claimed in the proposal.