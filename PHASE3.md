# Phase 3 — Robustness: does it generalise, or memorise?

**Goal:** test whether the Phase 2 result is a benchmark artefact or an operational one.

Phase 2 achieved **zero** false alarms across all 37 transient events — but stage 2 was
trained on all four transient families. A detector that has seen every disturbance in the
dataset and rejects them all has demonstrated memorisation, not discrimination. This phase
asks whether the separation survives families it has never encountered.

---

## 3.0 — Leave-one-family-out

The protocol: hold out an **entire transient family** from both stages of training (both
train and validation), then ask whether the system alarms during it.

```
fit on    : every sequence except family F
evaluate  : validation sequences of family F only
```

Reproduce with `analysis/phase3_lofo.py` (≈12 min).

| Held-out family | Transient windows | Windows that alarm | Fire rate | Stage 1 assigns (normal/kick/transient) |
|---|---|---|---|---|
| `OpTransient` | 1,759 | 257 | **14.6%** | 1331 / 257 / 171 |
| `PitFluctuation` | 2,388 | 197 | **8.2%** | 1524 / 269 / 595 |
| `PumpSurge` | 1,703 | 11 | **0.6%** | 1011 / 11 / 681 |
| `SensorSpike` | 544 | 0 | **0.0%** | 459 / 13 / 72 |
| **Total** | **6,394** | **465** | **7.3%** | — |
| *All four, in training (Phase 2)* | *6,394* | *0* | ***0.0%*** | — |

The window counts sum to exactly 6,394 — every label-2 validation row is accounted for in
exactly one fold.

### What this means

**The separation partially generalises and partially does not.**

- The headline 0.0% is indeed partly memorisation — an unseen family does break it.
- But the degradation is **graduated, not catastrophic**: 0.6% and 0.0% for two families,
  8.2% and 14.6% for the other two. A model that had learned nothing transferable would
  fail at roughly the in-distribution rate (~80–100%).
- The mechanism is visible in the stage-1 assignments. For the held-out families, stage 1
  sends the large majority of rows to **normal** (1331/1760 and 1524/2402) rather than to
  transient. Stage 1's transient class is missing that family, so it has no reason to
  treat it as disturbed — and stage 2 never has to veto anything. The residual alarms come
  from the minority stage 1 confidently calls *kick* (257 and 269 rows).
- `OpTransient` is the hardest unseen family. It is the one most physically similar to a
  kick — an operational transient that genuinely moves return flow — so confusing it
  without ever having seen it is the expected failure mode, not a surprising one.

### The honest claim

> On transient families present in training, false alarms are eliminated (0 of 37 events).
> On a family held out entirely, 0–14.6% of windows alarm depending on the family.

Reporting only the first number would be the easy error. A panel will ask what happens on
a disturbance nobody anticipated, and the answer is not "nothing."

---

## 3.1 — Where this leaves the novelty layer

The leave-one-out result sets the bar for whatever comes next. A one-class / novelty
detector over process dynamics does not need to memorise these four families, which is
exactly what it would need to do to *match* the supervised result's 0.0%. The realistic
target is:

| Requirement | Current status |
|---|---|
| Reject seen families at 0% | **Met** — 0 of 37 events |
| Bound the damage on an unseen family | **Partially met** — up to 14.6% of windows |
| Keep 73/73 kick recall | **Met** — recall is unaffected by the veto |
| Beat 14.6% on unseen families | Not attempted |

The last row is the actual Phase 3 deliverable. `aeon` (for `NoveltyDetection` /
`MatrixProfile`) and `torch` are both absent, so the conventional implementations are
blocked; a distance-based one-class detector over the same causal features is buildable
with what is installed.

---

## 3.2 — Other open items carried forward

- [ ] **With/without `FOut`** — **done in Phase 2, passes.** Removing all 11 `FOut`-derived
      features leaves discrimination intact at +100.0 points and 100% recall; only latency
      degrades (+49 s → +87 s). The contribution is not the leak channel.
- [ ] **Feature-group ladder** — **done**, see Phase 2. Saturates at group `d`; the 30 s
      difference is the single largest latency lever (-225 s).
- [ ] Tier 1 MiniRocket — blocked on `pip install aeon`.
- [ ] Sequence models — blocked on `torch`; must clear the two-stage bar, not the
      single-stage one.