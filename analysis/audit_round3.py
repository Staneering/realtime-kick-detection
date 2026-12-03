"""Round 3: is this dataset temporal at all?

Applies the permutation test from arXiv:2503.20264 to the competition data:
if a model that ignores row order does just as well, the task is tabular in
disguise and sequence models are the wrong tool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"
FEAT = ["CircFlow", "FRate", "FPress", "DPPress", "CPress", "FIn", "FOut",
        "HLoad", "WBoPress", "RoPen", "WoBit", "MPS1", "MPS2", "MPS3", "STP"]

df = pd.concat(
    [pd.read_csv(OUT + r"\train_sequences.csv", usecols=["Sequence_ID", *FEAT, "Event_Label"]),
     pd.read_csv(OUT + r"\validation_sequences.csv", usecols=["Sequence_ID", *FEAT, "Event_Label"])],
    ignore_index=True)
ntr = 700 * 1800
tr = df.iloc[:ntr]; va = df.iloc[ntr:]
ytr = (tr.Event_Label.to_numpy() != 0).astype(int)
yva = (va.Event_Label.to_numpy() != 0).astype(int)

def fit_score(Xtr, Xva, tag):
    m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    m.fit(Xtr, ytr)
    a = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
    print(f"  {tag:<52} AUC = {a:.4f}")
    return a

print("=== ORDER-SENSITIVITY TEST (per-sequence row shuffle) ===")
base = fit_score(tr[FEAT].to_numpy(), va[FEAT].to_numpy(), "baseline, temporal order intact")

for seed in (1, 2):
    rng = np.random.default_rng(seed)
    ptr = rng.permutation(tr[FEAT].to_numpy()); pva = rng.permutation(va[FEAT].to_numpy())
    fit_score(ptr, pva, f"rows shuffled WITHIN sequence (seed {seed})")

# ---- features that encode an event only through *time* (deltas) -----------
print("\n=== DO TIME-DERIVED FEATURES ADD ANYTHING? ===")
def deltas(d, cols=FEAT):
    out = d[cols].copy()
    for c in cols:
        out[c + "_d1"] = d[c].diff()
        out[c + "_d5"] = d[c].diff(5)
    return out.reset_index(drop=True)

Dtr = deltas(tr); Dva = deltas(va)
df_cols = list(Dtr.columns)
m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
m.fit(Dtr[df_cols].to_numpy(), ytr)
print(f"  levels + 1s/5s deltas ({(len(df_cols))} features)  AUC = "
      f"{roc_auc_score(yva, m.predict_proba(Dva[df_cols])[:, 1]):.4f}")
print(f"  levels only ({len(FEAT)} features)                  AUC = {base:.4f}")

# ---- how good is a *single scalar* lookup, no model at all? ---------------
print("\n=== NO-MODEL BASELINES (val set) ===")
F_va = va.FOut.to_numpy()
for q in (95, 97, 99):
    thr = np.percentile(tr.FOut.to_numpy(), q)
    print(f"  FOut > p{q} (thr={thr:.4f}): AUC = {roc_auc_score(yva, F_va > thr):.4f}")
best = max(roc_auc_score(yva, F_va > np.percentile(tr.FOut.to_numpy(), q)) for q in range(90, 100))
print(f"  BEST single-threshold FOut rule:      AUC = {best:.4f}")
print("  (a trained GBM on 15 features should beat this substantially; if not,")
print("   the 'model' is just re-discovering one threshold)")

# ---- per-sequence windowing: event-level F1 instead of row-level ---------
print("\n=== EVENT-LEVEL EVALUATION (the metric that actually matters) ===")
thr = np.percentile(tr.FOut.to_numpy(), 97)
vlab = va.Event_Label.to_numpy()
sid = va.Sequence_ID.to_numpy()
pred = F_va > thr

tp = ((pred == 1) & (vlab == 1)).sum(); fp = ((pred == 1) & (vlab != 1)).sum()
fn = ((pred != 1) & (vlab == 1)).sum()
prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
print(f"  row-level: precision={prec:.4f} recall={rec:.4f} F1={2*prec*rec/max(prec+rec,1e-9):.4f}")

seq_hit = seq_tot = 0
for s in np.unique(sid):
    m_ = sid == s
    if (vlab[m_] == 1).sum() > 0:
        seq_tot += 1
        if (pred[m_] & (vlab[m_] == 1)).any():
            seq_hit += 1
print(f"  sequence-level: {seq_hit}/{seq_tot} kick sequences detected "
      f"({seq_hit/max(seq_tot,1)*100:.1f}%)")

# time-to-detect, for detected sequences
ttds = []
for s in np.unique(sid):
    m_ = sid == s
    l = vlab[m_]; p = pred[m_]
    hit = np.where(p & (l == 1))[0]
    tru = np.where(l == 1)[0]
    if len(hit) and len(tru):
        ttds.append(int(tru[0] - hit[0]))
if ttds:
    ttds = np.array(ttds)
    print(f"  TIME TO DETECT (rows/seconds AFTER true onset): mean={ttds.mean():.1f}s "
          f"median={np.median(ttds):.1f}s  min={ttds.min()}s  n={len(ttds)}")
    print(f"  early-detected (<=60s): {(ttds<=60).sum()} ({np.mean(ttds<=60)*100:.1f}%)   "
          f"LATE (>300s): {(ttds>300).sum()} ({np.mean(ttds>300)*100:.1f}%)")
else:
    print("  no sequences detected — threshold rule is useless")

# ---- false alarm burden ---------------------------------------------------
print("\n=== FALSE-ALARM RATE (the safety-critical number) ===")
n0 = (vlab == 0).sum(); n2 = (vlab == 2).sum()
fp_on_normal = ((pred == 1) & (vlab == 0)).sum()
hours = n0 / 3600
print(f"  normal hours in val      : {hours:,.0f} h")
print(f"  false alerts on normal   : {fp_on_normal:,}")
print(f"  FALSE ALARMS PER HOUR    : {fp_on_normal/max(hours,1e-9):.1f}")
print(f"  (false alarms mislabelled as kicks: {n2:,} rows = {n2/max(hours,1e-9):.1f}/h in the data itself)")