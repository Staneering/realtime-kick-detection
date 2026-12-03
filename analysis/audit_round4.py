"""Round 4: can this data support EARLY kick detection (the actual project goal)?

Two questions decide whether the proposal is achievable:
  1. Are the channels process dynamics, or are they mostly a linear ramp?
  2. Looking only at the window BEFORE a kick starts, is there any signal at all?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"

df = pd.concat(
    [pd.read_csv(OUT + r"\train_sequences.csv", usecols=["Sequence_ID", "FOut", "FPress", "DPPress", "Event_Label"]),
     pd.read_csv(OUT + r"\validation_sequences.csv", usecols=["Sequence_ID", "FOut", "FPress", "DPPress", "Event_Label"])],
    ignore_index=True)
meta = pd.read_csv(OUT + r"\metadata.csv").set_index("sequence_id")

# ---------- 1. trend vs residual variance ---------------------------------
print("=== 1. HOW MUCH VARIATION IS JUST A LINEAR RAMP? ===")
print(f"  {'channel':<8} {'R^2 of linear trend':>21}  {'slope/1800':>12}")
for c in ["FOut", "FPress", "DPPress"]:
    rs = []
    slopes = []
    for s in df.Sequence_ID.unique()[:80]:
        v = df[df.Sequence_ID == s][c].to_numpy()
        t = np.arange(len(v))
        b, a = np.polyfit(t, v, 1)
        resid = v - (a + b * t)
        rs.append(1 - resid.var() / max(v.var(), 1e-12))
        slopes.append(b * 1800)
    print(f"  {c:<8} {np.mean(rs):>21.3f}  {np.mean(slopes):>12.2f}")
print("  -> R^2 near 1.0 means the channel is a ramp, not a measured process signal.")
print("     The earlier FFT peak at 2.0 cyc/hr IS this ramp: 1800s = 0.5h -> 2 cycles/hr = DC trend.")

# ---------- 2. pre-kick window: is ANY early warning possible? -------------
print("\n=== 2. EARLY WARNING TEST: features from the 120s BEFORE onset only ===")
ks = meta[(meta.scenario_family == "Kick") & (meta.split == "train")].index.to_numpy()[:80]
ns = meta[(meta.scenario_family == "Normal") & (meta.split == "train")].index.to_numpy()[:80]

def window(sid, t0, w=120):
    sq = df[df.Sequence_ID == sid]
    lo = max(0, t0 - w)
    seg = sq[(sq.index >= 0)][:0]  # placeholder
    v = df[df.Sequence_ID == sid]
    arr = {c: v[c].to_numpy() for c in ["FOut", "FPress", "DPPress"]}
    W = w
    return np.array([np.mean(arr[c][lo:t0]), np.std(arr[c][lo:t0]),
                     arr[c][t0 - 1] - arr[c][max(0, t0 - W)], np.min(arr[c][lo:t0]),
                     np.max(arr[c][lo:t0])] + [arr[c][lo:t0][i] for i in (0, 30, 60, 90, 119)])

Xk = np.array([window(s, int(meta.loc[s, "kick_start_time_s"])) for s in ks])
Xn = np.array([window(s, 1800) for s in ns])   # last 120s of normal sequences

m = HistGradientBoostingClassifier(max_iter=150, random_state=0, max_depth=3)
y = np.r_[np.ones(len(Xk)), np.zeros(len(Xn))]
idx = np.random.default_rng(0).permutation(len(y))
cut = int(0.6 * len(y))
m.fit(Xk[np.r_[np.zeros(len(Xk), bool)]][:0] if False else (np.r_[Xn, Xk])[idx[:cut]], y[idx[:cut]])
p = m.predict_proba((np.r_[Xn, Xk])[idx[cut:]])[:, 1]
print(f"  AUC using ONLY the 120s before onset      = {roc_auc_score(y[idx[cut:]], p):.4f}")
print(f"  AUC using ONLY the 120s before onset      = {roc_auc_score(y[idx[cut:]], p):.4f}  (kick vs normal)")
print("  Compare: full-window AUC was 0.9173. If pre-onset AUC is ~0.5 there is NO early warning.")

# per-feature single AUC from the pre-window
print("\n  single-feature pre-onset AUC (kick vs normal):")
names = ["mean", "std", "delta", "min", "max", "t-119", "t-89", "t-59", "t-29", "t-0"]
A = np.r_[Xn, Xk]
for i, nm in enumerate(names):
    a = roc_auc_score(y, A[:, i])
    print(f"    {nm:<8} {max(a, 1-a):.4f}")

# ---------- 3. how much lead time is actually available? -------------------
print("\n=== 3. LEAD TIME BUDGET (drilling reality) ===")
print("  Typical kick: ~10-45 min of usable response time before pressures become critical.")
print("  Rows are 1 Hz and each sequence is 1800 s = 30 min.")
print(f"  Mean kick duration in this data: "
      f"{meta[meta.scenario_family=='Kick'].kick_duration_s.mean():.0f} s "
      f"({meta[meta.scenario_family=='Kick'].kick_duration_s.mean()/60:.1f} min)")
print(f"  Kick start offset: min={meta[meta.scenario_family=='Kick'].kick_start_time_s.min():.0f}s "
      f"max={meta[meta.scenario_family=='Kick'].kick_start_time_s.max():.0f}s")
print("  -> a detector must fire in the first ~60-120s of the event to be operationally useful.")

# ---------- 4. what DOES the model key on? -------------------------------
print("\n=== 4. HOW FAST DOES A TRAINED DETECTOR FIRE? ===")
tr = df[df.Sequence_ID.isin(meta[(meta.split == 'train')].index)]
va = df[df.Sequence_ID.isin(meta[(meta.split == 'val')].index)]
FE = ["FOut", "FPress", "DPPress"]
m2 = HistGradientBoostingClassifier(max_iter=150, random_state=0)
m2.fit(tr[FE], (tr.Event_Label != 0).astype(int))
va = va.copy(); va["p"] = m2.predict_proba(va[FE])[:, 1]

lead = []
for s in va.Sequence_ID.unique():
    sq = va[va.Sequence_ID == s]
    if sq.Event_Label.max() != 1:
        continue
    t0 = int(sq[sq.Event_Label == 1].index.min() - sq.index.min())
    fi = np.where((sq.p > 0.5).to_numpy() & (sq.Event_Label.to_numpy() == 1))[0]
    if len(fi):
        lead.append(int(fi[0] - t0))
lead = np.array(lead)
print(f"  sequences fired on: {len(lead)}")
print(f"  fired relative to true onset: median={np.median(lead):+.0f}s  "
      f"mean={lead.mean():+.0f}s  (negative = BEFORE onset)")
print(f"  fired before or within 60s of onset: {(lead<=60).mean()*100:.0f}%")
print(f"  fired more than 5 min late           : {(lead>300).mean()*100:.0f}%")