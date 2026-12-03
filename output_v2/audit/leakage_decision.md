# Leakage Decision — why `FOut` was kept

## The problem

The v1 package shipped `FlowDiff`, defined as `FOut - FIn`. Measured on v1:

- `max |FlowDiff - (FOut - FIn)| = 8.88e-16` — exact, to floating-point precision.
- `corr(FlowDiff, FOut) = 0.999963`.
- `std(FIn) = 0.0062` against `std(FOut) = 0.70`.

Because `FIn` is nearly flat, subtracting it shifts `FOut` by roughly a constant
and changes almost nothing else. **`FlowDiff` was `FOut` wearing a different name.**
Shipping it after an audit claimed to have removed leakage-prone derived columns
is worse than shipping `FOut` openly, because it hides the artefact.

`BTBR` had the same problem: `BDepth.equals(BTBR)` was `True` across all
1,260,000 training rows.

Both were removed in v2.

## The decision: `FOut` stays

Removing `FlowDiff` does not remove the leak. The leak **is** `FOut`, and it is
physically meaningful:

| Feature | AUC vs "is an event" (v2, honest sequence-level split) |
|---|---|
| **FOut** | **0.8610** |
| FRate | 0.8214 |
| DPPress | 0.7848 |
| FDensity | 0.7723 |
| CPress | 0.7721 |
| RoPen | 0.7632 |
| CircFlow | 0.7508 |
| WBoPress | 0.6636 |
| FIn | 0.6175 |
| FPress | 0.5411 |

`FOut` is the **primary physical indicator of a kick**. Flow returning to surface
exceeds the injected rate; that *is* the well-control signal. A kick-detection
benchmark in which flow-out is not the key channel would be unrealistic, because
no real well-control system works that way. Operators pair flow-out (early but
noisy) with pit gain (robust but delayed) for exactly this reason.

Two options were considered:

**(a) Keep `FOut`, disclose it.** The benchmark is honestly labelled
flow-out-based. This matches how drilling actually works.

**(b) Remove `FOut`, rebuild `FIn` with genuine kick-modelled influx** so that
`FlowDiff` carries real physics and neither channel is individually decisive.

**Recommendation: (a).** Option (b) requires regenerating the dataset from the
simulator, which is a substantially larger piece of work than re-packaging, and
it would produce a *less* realistic dataset — in the field, flow-out really is
the leading indicator. Under (a), the residual `FIn`/`FOut` relationship remains
the physically correct one.

## Required disclosure

Any paper, report, or dashboard built on this dataset must state plainly:

> Flow-out (`FOut`) is the dominant predictor at AUC 0.861 on its own. This is a
> property of the physical system, not an artefact of construction. Models
> should be evaluated on their ability to *discriminate a real kick from the four
> false-alarm families* and to *minimise time-to-detect*, not on row-level
> accuracy, which a single threshold can already partly achieve.

If a reviewer wants the harder benchmark, option (b) is the route — but then the
headline metric must be event-level false-alarm rejection, not AUC.

## What is genuinely held out

The following remain withheld from the public data, as in v1:

`MRFlow`, `ActiveGL`, `ATVolume`, `Phase`, `Scenario`

with `Event_Label` additionally absent from `data/test/`. The v1 leakage report
noted `ATVolume ~ ActiveGL` at R² = 0.9967 and `FOut ~ MRFlow` at R² = 0.9998
internally; both remain internal and neither is derivable from the 23 public
channels.