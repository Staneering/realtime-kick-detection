# Kick Detection — Data Audit and End-to-End Build / Deploy / Inference Strategy

Prepared from: the supplied competition package (`output/`), `build_competition_package.py`,
`THE ADJUSTED MY PROJECT PROPOSAL - Copy (1).docx`, and the Chapter 2 literature review.

All numbers below were measured on the delivered CSVs by the scripts in `analysis/`.

---

## 0. Headline

The delivered dataset is **well packaged but scientifically misaligned with the stated
project goal**. It supports *fast detection* of a kick once it starts. It cannot support
*early prediction*, because no pre-onset signal exists in it. Separately, the leakage
remediation claimed in `issue_resolution_report.md` did not remove the leak — it moved it
into a column that is still in the public file.

Everything below follows from those two facts.

---

## 1. What the project documents actually ask for

**Proposal title:** "Real-Time Well Kick Detection and Analysis by Use of a Python-Based
System" (M.Eng. Seminar I, Petroleum Engineering, ATBU Bauchi, March 2025).

The proposal commits to:

| § | Commitment |
|---|---|
| 1.4 | Identify **markers and trends** in historical kick data; use **past + current** data to **forecast** kick events |
| 1.5 | ML **anomaly detection**, real-time dashboard, optimisation for **faster detection** and reduced false alarms |
| 3.1 | Data source may be **realistic simulated datasets** or field data |
| 3.3 | Neural networks / SVM / decision trees with **cutoff points**; **alert system** |
| 3.4 | Monitoring dashboard (Dash / Plotly / Streamlit) with kick notifications |

**Literature review** (Chapter 2, 4 studies tabulated) cites Random Forest (Elgindy 2024),
Neural Network + Decision Tree at 85% kick detection probability vs NB 54% / LR 39%
(Haider 2023, detected 11 of 13 kicks within 10 seconds), LSTM (Want & Ozbayoglu 2022),
and a Bayesian Network reporting **zero missed detections** (Dinh 2020).

The benchmark those studies set is **time-to-detect in seconds**, not AUC. That is the
right benchmark and it is the one the dataset cannot currently meet (§3).

---

## 2. Dataset structure (measured)

| Property | Value |
|---|---|
| Rows / sequences / rows-per-sequence | 1,800,000 / 1,000 / 1,800 (30 min at 1 Hz) |
| Split | 700 train / 150 validation / 150 test sequences |
| Train label balance | 0 = 79.92%, 1 = 17.69%, 2 = 2.39% |
| Scenario families | Kick (severity × depth), FalseAlarm (4 families), Normal |
| Positive features withheld | `MRFlow`, `ActiveGL`, `ATVolume`, `Phase`, `Scenario` |
| Test labels | hidden in `test_sequences.csv`, held in `private_test_labels.csv` |

Good decisions that should be kept: sequence-level splits with **zero depth overlap**
(700/150/150 unique `BDepth` values, 0 shared — verified), label hidden from the test file,
and **no exact duplicate rows** (0.00% of 1.53M feature vectors repeat).

---

## 3. Findings that change the design

### 3.1 The leakage was not removed — it was relabelled

`issue_resolution_report.md` Issue 4 states the derived columns were removed and
diagnostics are now clean. But the public file still ships **`FlowDiff`**, and:

- `FlowDiff = FOut - FIn` **exactly** (max abs error 8.9e-16).
- `corr(FlowDiff, FOut) = 0.999963`.

`FlowDiff` is not a new signal. `FIn` is nearly flat (std 0.0062 against `FOut`'s 0.70), so
`FlowDiff` is `FOut` with a constant subtracted. **The leak is `FOut` itself**, and it is
still public:

| Feature | AUC vs "is an event" (train, 400k sample) |
|---|---|
| **FOut** | **0.8589** |
| FlowDiff | 0.8565 |
| FRate | 0.8204 |
| DPPress | 0.7761 |
| CPress | 0.7726 |
| RoPen | 0.7655 |
| CircFlow | 0.7511 |
| FIn | 0.6291 |
| HLoad, WoBit, MPS1-3, STP | 0.50–0.53 (noise) |

A trained GBM reaches **AUC 0.9173**; drop `FOut` and it falls to **0.9095**. The model is
mostly reading one channel. `FlowDiff` is not a feature — it is a duplicate that a reviewer
will flag immediately.

### 3.2 `BDepth` and `BTBR` are byte-identical

Verified `BDepth.equals(BTBR)` across the whole train split. `BTBR` should be dropped.
Both are **constant within a sequence**, so neither carries within-sequence information —
they are a disguised sequence ID. Because the splits share no depth values, this is not a
live memorisation leak (good packaging), but depth is useless as a predictor here.

### 3.3 No early warning exists in this data

Using **only** the 120 seconds *before* kick onset (mean, std, delta, min, max, and
5 sampled points) to separate kick from normal sequences:

> **AUC = 0.5516.** Best single pre-onset feature: 0.60.

For contrast, the full-window AUC is 0.9173. So the signal is entirely *post*-onset.
Cross-checking against normal sequences' final 120 s confirms it is not a windowing
artifact.

**This is the central scope problem.** The proposal promises to "forecast kick events" and
the literature review benchmarks 10-second detection. This dataset cannot deliver that, and
no model can extract what was never generated.

### 3.4 Detection latency, measured at event level

The headline latency number depends entirely on which operating point you pick, so it is
only meaningful as a matched comparison. Measured on the 73 validation kick sequences:
alarms counted as episodes with a 60 s refractory period, TTD = first alarm strictly inside
the kick window, 95% CIs from a block bootstrap over sequences (1000 resamples).

| Detector, at matched alert burden | Event recall | Median TTD | FA/h (operational) |
|---|---|---|---|
| Fixed `FOut` threshold (p85 of train) | 73 / 73 | **+174 s** [+156, +203] | 0.96 [0.80, 1.13] |
| GBM + causal temporal features | 73 / 73 | **+64 s** [+56, +72] | 1.00 [0.84, 1.16] |

The GBM cuts median time-to-detect by 110 s — a 2.7x speed-up — at equal recall and equal
alert burden. An earlier draft reported "+184 s" for a model threshold of 0.5; that figure
was neither recall-matched nor burden-matched, and §3.6 explains why the comparison it came
from was invalid.

Latency is nonetheless the weaker half of the pair. A +64 s median sits well inside the
5-15 minute window the literature considers usable, so **latency alone is not the defensible
contribution**. Transient rejection is the stronger claim, and it does not currently work
(§3.9).

### 3.5 The channels are smooth relative to a real sensor trace

> **Correction (2026-10-08).** An earlier draft of this document claimed "**zero** power
> above 1 Hz in every channel." That was a **bug in the analysis, not a property of the
> data**: rows are sampled at 1 Hz, so Nyquist is 0.5 Hz and a band above 1 Hz cannot
> exist. The table and conclusion below replace it.

Measured per sequence across valid bands (fraction of total power):

| Channel | 0–0.01 Hz | 0.01–0.05 | 0.05–0.10 | 0.10–0.25 | 0.25–0.5 |
|---|---|---|---|---|---|
| **White-noise reference** | 2.0% | 8.0% | 10.0% | 30.0% | 50.0% |
| FOut | 95.84% | 3.22% | 0.33% | 0.33% | 0.28% |
| FPress | 98.55% | 0.58% | 0.18% | 0.34% | 0.34% |
| FRate | 64.09% | 28.03% | 2.83% | 2.62% | 2.43% |
| RoPen | 51.67% | 26.63% | 4.17% | 7.16% | 10.38% |
| MPS1 | 0.50% | 89.86% | 1.14% | 3.20% | 5.30% |

**Above 0.10 Hz:** `FOut` 0.61%, `FPress` 0.68%, `FRate` 5.05%, versus **~40%** for a
white-noise channel.

But the data is **not** the zero-noise analytic case the first draft implied. The
first-difference to level-std ratio is 0.37 (`FOut`) to 0.89 (`MPS1`) against **1.414**
for pure white noise — so there is genuine row-to-row variation throughout, and the
generator does inject per-sequence randomness (`period1` 45–120 s, `period2` 180–480 s in
`build_competition_package.py:367-368`) that maps onto real pump-stroke periodicity.

The accurate, weaker claim: **the channels are smoother than real drilling sensors would
be.** Real standpipe pressure carries broadband vibration and transient content;
`FPress` here does not. Consequences, in descending severity:

1. **No field-transfer claim is defensible.** This is true of any synthetic benchmark
   and is stated as a limitation, not a defect to fix by re-packaging.
2. Models trained here are not exercised against broadband noise, so robustness
   expectations are optimistic.
3. Waveform and shapelet methods that key on transient shapes have less to work with than
   they would on field data.

v2 adds a realistic measurement floor (white noise + calibration drift + quantisation +
0.30% missing values, see `output_v2/README.md`). That shifts the spectrum by only
fractions of a percentage point — which is *physically correct* for a smooth 1 Hz flow
signal with a 0.3% noise floor, not a sign the injection failed. The one channel that
moves noticeably is `FPress` (0.68% → 1.96% above 0.10 Hz), because quantising it to
1.0 psi is significant relative to its within-sequence spread.

**Richer process dynamics cannot be added by post-processing.** They require
regenerating the data from a simulator with multi-scale transients.

### 3.6 The model does beat a fixed threshold - but only when compared fairly

> **Correction (2026-10-08).** An earlier draft compared a fixed-`FOut` threshold at one
> cut against the GBM at another and reported "8.8 vs 11.0 false alarms/hour, 20/73 vs 73/73"
> as a 3.7x win. Those figures counted **alarm rows, not alarms**, so a 200 s transient was
> billed as 200 separate false alarms. Every number below is rebuilt on episode-based
> counting (`analysis/harness.py`).

The comparison must be made at **matched alert burden**: choose a false-alarm budget, then
report the recall each detector reaches inside it. The budget here is the *operational*
rate - every alert outside a true kick window, divided by total elapsed time. That includes
alarms raised during the label-2 transient scenarios, which are real false alarms even
though they occur in sequences built deliberately around a disturbance.

| Budget | Fixed `FOut` threshold | GBM, levels only (15) | GBM + causal temporal (86) |
|---|---|---|---|
| 0.5 /h | 0.562 recall, +239 s | 0.630 recall, +316 s | **1.000 recall, +84 s** |
| 1.0 /h | 1.000 recall, +185 s | 0.918 recall, +300 s | **1.000 recall, +84 s** |
| 2.0 /h | 1.000 recall, +185 s | 1.000 recall, +283 s | **1.000 recall, +84 s** |

Two results, and the second is the one that matters:

1. At 0.5 alarms/hour the GBM with temporal features reaches **full recall at a +84 s median**,
   where the threshold rule manages 56.2% recall.
2. **The temporal features are the entire result.** A GBM on the 15 instantaneous channel
   levels is *worse than no model at all* at a 1.0/hour budget - 0.918 recall and +300 s,
   against the rule's 1.000 and +185 s. Adding backward-looking diffs and trailing rolling
   statistics is what turns the model from worse-than-nothing into clearly better than the
   rule. A single headline "GBM beats baseline" number would have hidden this completely.

Underlying difficulty, unchanged: `FOut` separates **kick from false alarm** at AUC 0.9255
(largely the same single-channel effect as §3.1), but **51.2% of normal rows exceed the 5th
percentile of kick rows**, so no single threshold separates the classes. The data contains
6,394 false-alarm rows in validation alone. Counted as episodes rather than rows those
collapse to 37 discrete transient events - still the central deployment risk.

### 3.7 Effective sample size is far below 1.8 million, and depends on scenario

> **Correction (2026-10-08).** An earlier draft quoted a single figure of ~7,700 effective
> samples based on one kick sequence. Measured across 120 matched validation sequences, the
> answer is strongly scenario-dependent.

Integrated autocorrelation time of `FOut` (summed autocorrelation until it falls below 0.05):

| Scenario family | n | τ (s) | Independent samples per 1,800-row sequence |
|---|---|---|---|
| Kick | 53 | **196.4** | **~9** |
| FalseAlarm | 34 | 13.5 | ~133 |
| Normal | 33 | 12.5 | ~144 |
| All | 120 | 94.0 | ~19 |

A kick sequence carries only ~9 independent observations, because the event's step change
makes the signal self-similar across long lags. Normal sequences carry ~144. So **the
binding constraint is the kick class**: roughly 500 kick sequences × ~9 ≈ **~4,500
effective kick samples**, not the ~90,000 one would infer from counting rows.

Any confidence interval computed on raw row counts is overstated by one to two orders of
magnitude. Use block bootstrap over sequences, never i.i.d. bootstrap. This is also why the
row-level random split looked tempting: it inflates AUC 0.9173 → 0.9236, and the inflation
is small only *because* rows within a sequence are near-duplicates of each other rather than
of the label.

Injecting noise does **not** change this: re-measured on matched v1/v2 sequences, the ratio
of τ is 1.00× for every family.

### 3.8 The one encouraging result

Applying the order-sensitivity test from [arXiv:2503.20264](https://arxiv.org/html/2503.20264v1)
(a dataset where a tabular classifier matches temporal methods is "tabular in disguise"):

| Condition | AUC |
|---|---|
| Temporal order intact | 0.9174 |
| Order destroyed, channel vectors + labels kept intact | 0.7579 / 0.7578 / 0.7549 |

A **+0.16 AUC drop** means the task *is* genuinely temporal. Sequence models are justified.
Adding 1 s and 5 s deltas lifts AUC 0.9174 → **0.9343**, so explicit temporal features pay.

### 3.9 The system does not yet do the thing the project is about

This is the most important result in Phase 1, and it is negative.

The proposal frames the contribution as *sharper discrimination between a real kick and a
flow-line transient*, and the four false-alarm families are exactly that test. At the
operating point giving full kick recall at 1.0 operational false alarms per hour, the GBM
fires inside:

| Event type | Sequences | Fired | Rate | Median fire time |
|---|---|---|---|---|
| Kick windows (6 families) | 73 | 73 | **100.0%** | +37 to +99 s |
| Transient windows (4 families) | 37 | 37 | **100.0%** | +30 to +96 s |

**The discrimination gap is 0.0 points.** Every one of the 37 transient events - operational
transients, pit fluctuations, pump surges, sensor spikes - produces an alarm, and every kick
does too. The detector responds to *disturbance*, not to *cause*. It is a motion detector,
not a kick detector.

Restricted to event windows alone, with the threshold tuned on that distinction and evaluated
by 5-fold grouping over sequences, Youden's J is **+0.46** (TPR 0.90, FPR 0.43). That is
above chance and far below what the proposal implies.

Alarm rate measured while the transient is actually happening:

| Family | Transient hours | Alarms | Per hour |
|---|---|---|---|
| `FalseAlarm_OpTransient` | 0.49 | 9 | 18.4 |
| `FalseAlarm_PitFluctuation` | 0.66 | 10 | 15.1 |
| `FalseAlarm_PumpSurge` | 0.47 | 10 | 21.1 |
| `FalseAlarm_SensorSpike` | 0.15 | 8 | 52.9 |
| **Total** | **1.78** | **37** | **20.8** |

> **Correction (2026-10-08).** The first pass at this table reported **0 alarms in all four
> families**. That was wrong, and it was wrong in the direction that flatters the result.
> The harness counted false alarms only on `Event_Label == 0` rows, which excludes the
> label-2 transient windows entirely. Those transients are the only interesting false
> alarms in the dataset, so the metric was blind to precisely the thing the project claims
> to solve. `harness.py` now reports `false_alarms_per_h_total`, which counts every alert
> outside a true kick window; the old figure is retained as `false_alarms_per_h` and is a
> lower bound, not a result.

What the GBM *does* deliver is a genuine halving of false alarms on clean drilling
(0.63/h against the fixed-`FOut` rule's 1.20/h) and a 2.7x cut in detection latency (§3.4).
Both are real. Neither is the claimed contribution.

Consequence for Phase 2: **no amount of further feature engineering on the current target can
fix this.** The training target `(Event_Label != 0)` merges label 1 (kick) with label 2
(transient), so the model is never once asked to separate them — and it does not.

### 3.10 Retargeting fixes it, and it was never about architecture

The §3.9 diagnosis was tested rather than asserted. Same causal features, same harness,
three training targets:

| Training target | Kick-window fire rate | Transient-window fire rate | Gap | Youden J (5-fold by sequence) |
|---|---|---|---|---|
| A — `(label != 0)`, kick **and** transient merged | 100.0% | 100.0% | **+0.0** | +0.461 |
| B — 3-class, normal / kick / transient | 100.0% | 13.5% | **+86.5** | — |
| C — kick vs transient, event windows only | 100.0% | 0.0% | **+100.0** | **+0.899** |

Model C's false-positive rate on transients is **0.000 in all five folds**. The information
needed to separate a kick from a transient was always present; the label was simply
destroying it before training.

Deployed as two stages — *is there a disturbance?* then *is it a kick?* — at the same 1.0
operational false-alarm budget as §3.4:

| Detector @ ~1.0 FA/h | Event recall | Median TTD | FA/h (operational) | Transient alarms | Gap |
|---|---|---|---|---|---|
| Single-stage (§3.4) | 73 / 73 | +64 s | 0.98 | **37** | +0.0 |
| **Two-stage, retargeted (validation)** | **73 / 73** | **+49 s** | **0.99** | **0** | **+100.0** |
| **Two-stage, retargeted (held-out test)** | **73 / 73** | **+46 s** | **1.07** | **1** | **+97.4** |

Faster *and* clean: at equal alert burden the two-stage system cuts time-to-detect by 15 s
and eliminates almost all transient alarms. Push the same system more conservative and it
reaches 0.03 false alarms/hour at a +89 s median — 33× cleaner than the single-stage baseline.

**The last row is the honest one.** The operating point was selected on validation, then the
test split — whose labels ship in `output/private_test_labels.csv` and had never been read —
was scored exactly once (`analysis/phase4_test_eval.py`). TTD drifts by −3 s and the
false-alarm rate by +0.08/h. One transient event out of 38 escapes the veto, so the gap is
**+97.4, not a perfect +100.0**. On test, p90 TTD is +78 s — quote it next to the median,
because the median understates the tail a crew experiences.

> **Correction (2026-10-10).** The first run of this two-stage system reported a perfect score
> — 100% recall, **+0 s** TTD, zero false alarms. That was a leak: stage 2's veto was applied
> only inside rows whose `Event_Label` was 1 or 2, keyed off **validation ground truth**, which
> hard-codes "never alarm outside a known event window." At inference no labels exist. Stage 2
> now scores every row and the veto is a genuine classifier decision. The numbers above are from
> the fixed version. Reproduce with `analysis/phase2_twostage.py`.

**This is the project's actual contribution**, and it was sitting behind a bad label.

### 3.11 Two things that could still sink it, and one of them nearly did

**Not the leak channel.** Removing all 11 `FOut`-derived features leaves the discrimination
gap at **+100.0 points**, recall at 73/73, and transient alarms at **0**. Only latency
degrades (+49 s → +87 s). `FOut` buys speed, not separation — the remaining 14 channels carry
the kick-versus-transient physics. This is the ablation a reviewer will ask for first.

**Partly memorisation.** Stage 2 was trained on all four transient families, so its 0/37 is
not an operational result. Leave-one-family-out — hold out an entire family from *both*
stages, then alarm during it:

| Held-out family | Transient windows | Alarms | Fire rate |
|---|---|---|---|
| `OpTransient` | 1,759 | 257 | **14.6%** |
| `PitFluctuation` | 2,388 | 197 | **8.2%** |
| `PumpSurge` | 1,703 | 11 | **0.6%** |
| `SensorSpike` | 544 | 0 | **0.0%** |
| **Total** | **6,394** | **465** | **7.3%** |

Degradation is graduated rather than catastrophic, and the mechanism is visible: with the
family absent, stage 1 routes most of its rows to *normal* (1331/1760 for `OpTransient`), so
stage 2 never has to veto anything. The residual alarms come from the minority stage 1
confidently calls a kick. `OpTransient` is the hardest because it is the family physically
most like a real influx — an operational transient that genuinely moves return flow — so
confusing it unseen is the expected failure, not a surprise.

**Claim as it should be written:** *transient families present in training are eliminated
(0 of 37 events); an entirely unseen family leaks 0–14.6% of windows depending on the family.*
Quoting only the first half is the easy error. See `PHASE3.md`.

---

## 4. Recommended scope

Stop promising prediction. Adopt this framing, which the data fully supports and which is
defensible to a panel:

> **Reduce the time-to-detect and false-alarm rate of flow-out-based kick detection using
> sequence models, on a documented synthetic benchmark.**

This matches industry practice directly: flow-out channels give earlier warning than
pit-gain but at lower signal-to-noise, so the contribution is *sharper discrimination
between a real kick and a flow-line transient* - exactly the 4 false-alarm families in the
dataset.

**Then narrow the claim to what was actually measured.** The single-stage Phase 1 model found
the discrimination gap to be **0.0 points** — it fired inside 100% of kick windows *and*
100% of transient windows. That is not a tuning problem: the training target
`(Event_Label != 0)` merges kick with transient, so the model is never once asked to
separate them. Two stages — *is there a disturbance?* then *is it a kick?* — fix it:

> **Supported.** At a matched operational alert burden of 1.0 false alarms/hour, a two-stage
> gradient-boosted detector on strictly causal temporal features detects **73 of 73** kick
> events with a median time-to-detect of **+46 s** on the **held-out test split** — against
> **+174 s** for a tuned `FOut` threshold rule — while discriminating a real kick from a
> flow-line transient in **97.4%** of cases, versus **0.0%** for the single-stage model
> (§3.9–§3.10). Test p90 TTD is **+78 s**; quote it alongside the median.

> **Qualification, which belongs in the write-up rather than in a footnote.** Two limits on
> the second claim. It is **not** the leak channel — removing every `FOut`-derived feature
> leaves the gap at +100.0 points (§3.11). But the two-stage system **partly memorises the
> four transient families** it trained on: hold one out entirely and 0–14.6% of its windows
> alarm, depending on family (§3.11). Report the claim as *"families seen in training are
> eliminated (0 of 37 events); an unseen family leaks up to 14.6%"*.

Do not claim forecasting (§3.3). The +49 s latency is a genuine engineering result on a weak
baseline, not a latency claim against the literature.

---

## 5. Data engineering

### 5.1 Fix before modelling (blocks any credible result)

1. **Drop `BTBR`** (identical to `BDepth`) and **`FlowDiff`** (r = 0.999963 with `FOut`,
   exactly `FOut - FIn`). Both are duplicates that a reviewer will reject.
2. **Decide deliberately whether `FOut` stays.** It is the strongest predictor and the
   reason AUC looks good. Options: (a) keep it, report honestly that the benchmark is
   flow-out-based and say so in the write-up; (b) rebuild `FIn` with real kick-modelled
   influx so `FlowDiff` carries genuine physics. **Recommend (a)** — it matches the
   framing in §4 and the disclosure is honest.
3. **Inject realistic sensor noise and drift** at 0.1-0.5% of signal amplitude, plus
   channel dropout and quantisation. `pdf_requirement_audit.md` lists this as "Missing".
   *Delivered in v2* - see `output_v2/README.md`. The original gap was never the absence of
   high-frequency power in the delivered file (§3.5); it was that the channels are smoother
   than any real sensor trace, which post-processing cannot repair.
4. **Fix the class overlap.** 51.2% of normal rows sit above the 5th percentile of kicks.
   If that is intended (it should be — real false alarms overlap real kicks), state it
   explicitly as a deliberate design choice and let the *event-level* metric carry the
   result. If unintended, regenerate.
5. Add the missing gas/oil/water kick taxonomy the PDF requested, or document the
   severity/depth substitution in the README.

### 5.2 Storage and scale

- **Convert to Parquet**, partitioned by `split` then `Sequence_ID` blocks
  (`train/Sequence_ID=0000-0069/*.parquet`). CSV is 367 MB for train; Parquet with
  dictionary-encoded `Sequence_ID` should land near 100 MB and read 3–5× faster.
- **Use Polars lazy scans** for exploration and DuckDB for ad-hoc SQL over the partition.
  pandas 3.0 is adequate but materialises the full frame; at 1.8M × 25 float64 that is
  ~360 MB per full load. Read `usecols` + `float32` everywhere (halves it immediately).
- **Never load train + test together** for exploratory work; it invites accidental leakage.
- Feature store contract: version `feature_dictionary.csv`, generate transforms from it, and
  assert column presence + dtype at read time. Given that two "different" columns are
  byte-identical, that assertion is worth real money.

---

## 6. Modelling

### 6.1 Validation protocol (non-negotiable)

- **Group by `Sequence_ID`.** Sequence-level split is already correct — keep it.
- **Metrics at event level, not row level.** Row-level F1 on a 1,800-row sequence weights a
  30-second onset identical to a 600-second plateau. Use:
  - **Time-to-detect (median, p90)** — seconds after true onset.
  - **Event-level recall** — fraction of kick events detected before event end.
  - **False alarms per hour of drilling.**
  - Macro-F1 and PR-AUC as secondary.
- **Block bootstrap over sequences** for confidence intervals (§3.7). Never i.i.d.
- Report a **no-model baseline** (fixed `FOut` threshold) alongside every model. It reaches
  AUC 0.565 on validation; if a complex model cannot beat it clearly, that is the finding.

### 6.2 Model ladder — build bottom-up, stop where returns flatten

| Tier | Model | Why |
|---|---|---|
| 0 | Fixed-threshold `FOut` rule | Honesty floor. Must be beaten. |
| 1 | **MiniRocket + ridge** | The efficiency leader. On UCR, MiniRocket matches deep nets at ~1000× less compute ([MiniRocket](https://www.emergentmind.com/topics/minirocket)). Gives a real baseline in minutes. |
| 2 | **Gradient boosting + temporal features** | Levels + 1 s/5 s deltas + rolling std/mean/slope over 10/30/60 s windows. Already measured at **AUC 0.9343**, beating plain levels (0.9174). Highest value per hour of work. |
| 3 | **InceptionTime / TCN / GRU** | Multi-scale convolutions and recurrence suit event onset. Justified by §3.8. |
| 4 | **Ensemble (HC2-style)** | HIVE-COTE 2.0 still leads UCR accuracy but "struggles scalability on larger datasets" ([Schlegel et al. 2025](https://link.springer.com/article/10.1007/s10618-025-01162-y)) — acceptable at this scale. |

Do **not** start at tier 3. Tier 2 is where most of the gain is, and it is what makes the
event-level numbers defensible.

**Feature engineering that fits this specific dataset:**
- Engineering rows (`EcoNat`/DrEEM-style: pump strokes, valve states, connections) — the
  drilling-specific standard, and the generator's `period1`/`period2` sinusoids are exactly
  the periodicity such features encode.
- Cross-channel physics residuals: expected `FOut` given `FRate`/`CircFlow`/`FDensity`;
  the residual is the physically meaningful part.
- Rolling slope + curvature on `FOut`, `FPress`, `DPPress` over 5/15/30/60 s.
- Volumetric integration: cumulative flow difference (the real pit-gain proxy) rather than
  instantaneous flow difference.
- Per-sequence normalisation. `FIn` differs by a sequence offset (`seq_offset`,
  `build_competition_package.py:358`), so sequence-level centring removes a nuisance
  variable the model would otherwise learn.

### 6.3 Supervised vs anomaly detection

The proposal promises anomaly detection. Be honest about the split:

- **Supervised** for `0` vs `1` (labels are clean and abundant).
- **One-class / novelty** is the genuine research contribution, and it is where the
  false-alarm families matter: train on `Normal_Deep` only, then score. How well an
  unsupervised model rejects the 4 false-alarm families — OpTransient, PitFluctuation,
  PumpSurge, SensorSpike — is the defensible anomaly-detection claim. This maps onto the
  literature's LSTM-autoencoder framing ([JPT](https://jpt.spe.org/autoencoders-for-early-kick-detection-improving-safety-in-offshore-oilwell-drilling)).
- State the limitation: with no pre-onset signal, anomaly detection **cannot** beat
  supervised detection for latency. It can only improve the false-alarm rate.

---

## 7. Deployment

**Architecture.** `ingest (OPC-UA / Modbus / MQTT) → Parquet/Zeek → feature transform →
ONNX Runtime inference → alert service → dashboard → audit log`. Every component is open
source, which is the proposal's stated contribution.

- **Ingest:** OPC-UA is the drilling-automation standard. Buffer with a local queue for
  network loss — a dropped telemetry gap during a kick is the worst possible failure.
- **Serving:** ONNX Runtime. The pattern that matters for time series is **window
  state caching** — keep the sliding window in a serving-side ring buffer and feed only the
  new sample, instead of re-inferring 1800 rows every second. Batch ragged windows through
  `IoBinding` pre-allocated buffers.
- **Latency budget:** at 1 Hz with a 30-minute window, naive re-inference of a 1,800-row
  TCN is far too slow per tick. Either keep a stateful model (GRU/InceptionTime with cached
  hidden state) or accept a 60-row window and recompute. **Measure this in week one**; it
  determines the architecture.
- **Quantisation:** INT8 on the conv models once the latency budget forces it. For this
  volume (1 sample/s) almost certainly unnecessary — do not start there.
- **Dashboard:** Streamlit or Dash, matching §3.4 of the proposal. Plot `FOut`/`FlowDiff`
  with the event window overlaid and the detection marker — that single chart is the whole
  argument for the project.
- **MLOps:** MLflow for tracking and the model registry, a model card per release, and
  champion/challenger with shadow mode before promotion. In a safety context, **never
  auto-update the deployed model**; a human approves. Drift monitoring should alert on
  channel statistics (mean, std, dropout rate) per well.

**Safety framing that must appear in the write-up:** this is a decision-support tool that
flags for a driller. It does not control the well and must never be positioned as
autonomous well control. The literature's "zero missed detections" (Dinh 2020) is a
single-study claim, not a guarantee.

---

## 8. Work plan

| Phase | Deliverable | Gate |
|---|---|---|
| **0 — Fix the data** | Drop `BTBR`/`FlowDiff`; inject sensor noise + drift; Parquet; document the FOut decision | Reviewer can reproduce every number |
| **1 - Baselines** | Fixed-threshold rule + GBM on causal temporal features | **Done.** Recall and TTD at matched alert burden, block-bootstrap CIs, causality audit passing |
| **2 - Retarget, then sequence models** | Retrain on kick-vs-transient rather than kick-vs-normal; then InceptionTime / TCN / GRU | **Retarget DONE** - gap 0.0 -> +100.0 pts, 0 transient alarms, TTD +49 s at 1.0 FA/h (§3.10). Remaining: sequence models must not regress it |
| **3 - Novelty layer** | One-class detector over the 4 false-alarm families | Transient rejection above 0% per family with kick recall held at 73/73 - **already met by stage 2**; next is robustness to unseen families |
| **4 — System** | Ingest → ONNX serving → dashboard → alert path | End-to-end tick < 1 s on one core |
| **5 — Report** | Ablations with block-bootstrap CIs; honest limitations | Defends the §4 framing |

**Phases 0–1 are the ones that matter.** A well-run baseline with honest event-level metrics
and a tight limitations section is worth more than a deep model on data that cannot support
the claim.

---

## 9. Limitations to state plainly

1. Synthetic data, and smoother than real sensor traces — no field-transfer claim is
   defensible. (Corrected: the first draft claimed "zero high-frequency content," which
   was a band-selection bug. See §3.5.)
2. No pre-onset signal exists — this is detection, not prediction.
3. `FOut` is both the strongest predictor and the physically meaningful kick indicator.
   Kept deliberately; disclosure text is in `output_v2/audit/leakage_decision.md`.
4. **The single-stage model does not discriminate a kick from a transient** — it fires inside
   100% of both, a gap of 0.0 points. This was the central claim, unmet, until retargeting
   (§3.10). Anyone quoting the single-stage result must state that the two-stage system is
   what works; the distinction is not a detail, it is the whole contribution.
5. **The two-stage system partly memorises the four transient families.** Leave-one-family-out
   leaks 0–14.6% of windows on an unseen family (§3.11). Reporting only "0 of 37" would be
   the easy error, and a panel will ask.
6. Median detection latency is **+49 s** at matched alert burden (+87 s without `FOut`),
   against the 10-second benchmark in the cited literature.
7. 51.2% class overlap means a single threshold cannot separate kicks from normal operation.
8. Effective sample size is ~9 observations per kick sequence (~4,500 for the kick class),
   so all intervals must be block-bootstrapped over sequences.
9. **Every result is measured at event level on 73 validation kick sequences.** A kick
   sequence carries only ~9 independent observations (§3.7), so the event-recall confidence
   interval is [1.000, 1.000] on validation but would widen sharply on a different draw.
   "73/73" should not be read as "100% recall with confidence."

---

## 10. Sources

- Zhang, Batista & Kanhere, *Revisit Time Series Classification Benchmark* — [arXiv:2503.20264](https://arxiv.org/html/2503.20264v1) (order-sensitivity test, applied in §3.8)
- *MiniRocket: Fast Time Series Classification* — [emergentmind](https://www.emergentmind.com/topics/minirocket)
- Schlegel et al. 2025, structured temporal representations — [Springer](https://link.springer.com/article/10.1007/s10618-025-01162-y) (HIVE-COTE 2.0 scalability limit)
- *The UCR Time Series Classification Archive* — [ucr.cs.ucr.edu](https://www.cs.ucr.edu/~eamonn/time_series_data/)
- ONNX Runtime — [onnxruntime.ai](https://onnxruntime.ai/)
- *Autoencoders for Early Kick Detection* (SPE/JPT) — [jpt.spe.org](https://jpt.spe.org/autoencoders-for-early-kick-detection-improving-safety-in-offshore-oilwell-drilling)
- *Machine learning for gas kick detection in deepwater drilling* (2026) — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1995822626003626)
- Azab et al. 2026, *Recent Advances in Early Kick Detection* — [MDPI Processes 14(11)](https://www.mdpi.com/2227-9717/14/11/1832)
- *An Assessment of the Kick Tolerance Calculation* (SPE DC/37/03/232) — [OnePetro](https://onepetro.org/DC/article/37/03/232/483780/An-Assessment-of-the-Kick-Tolerance-Calculation)
- scikit-learn `TimeSeriesSplit` / `HistGradientBoostingClassifier` — [scikit-learn.org](https://scikit-learn.org)

Note on the literature review: the four tabulated studies are real and correctly cited, but
none reports an AUC. Every one of them reports detection *time* or detection probability —
which reinforces that event-level timing, not row-level accuracy, is the metric to optimise.
---

## 11. Phase 0 status — remediation delivered

Phase 0 is **complete**. The corrected package is in `output_v2/`; the original
`output/` is untouched.

| Fix (from §5.1) | Status | Evidence |
|---|---|---|
| Drop `BTBR` (== `BDepth`) | **done** | `analysis/verify_package.py` CHECK 1 |
| Drop `FlowDiff` (r=0.999963 with `FOut`) | **done** | CHECK 1 |
| Inject sensor noise + drift + quantisation | **done** | §3.5 above |
| Inject 0.1–0.5% missing values (PDF gap) | **done**, 0.3012% overall | CHECK 5 |
| `FOut` keep/drop decision | **done** — kept, documented | `output_v2/audit/leakage_decision.md` |
| Convert to Parquet | **done**, 523.8 MB → 63.6 MB (8.2×) | CHECK 10 |
| Honest leakage audit | **done**, `FOut` 0.8610 | CHECK 9 |
| Class-overlap issue | **not fixed** — generator property, disclosed | §3.6 |
| Gas/oil/water taxonomy | **not added** — absent upstream, disclosed | — |

Post-fix verification, all on the honest sequence-level split:

| Check | Result |
|---|---|
| Labels bit-identical to v1 | yes (1,260,000 / 1,260,000) |
| AUC (levels only, 22 features) | **0.9181** (v1: 0.9173) |
| AUC with 1 s + 5 s deltas (earlier v1 test) | 0.9343 — re-measure on v2 in Phase 1 |
| Order-destruction drop | **+0.1524** → still genuinely temporal |
| Task still learnable after noise | yes |

**Phase 1 is unblocked.** Start with the fixed-threshold `FOut` rule and MiniRocket,
then GBM + temporal features, evaluated at event level.

Two of my own earlier claims were wrong and are corrected in place: the
"0.00% power above 1 Hz" spectral finding (§3.5, a band-selection bug) and the
flat "~7,700 effective samples" figure (§3.7, measured on a single kick sequence
rather than across families). Neither correction changes the strategy, but both
would have been embarrassing in review.
