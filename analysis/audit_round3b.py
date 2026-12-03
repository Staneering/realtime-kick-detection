"""Round 3 (corrected): order-sensitivity with the multi-variate vector kept intact.

To test whether TEMPORAL information matters, we must destroy the ordering while
preserving each timestep's cross-channel vector (and its label). Shuffling only
the feature matrix would break the X-y pairing and measure nothing.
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
tr = df.iloc[:ntr].reset_index(drop=True)
va = df.iloc[ntr:].reset_index(drop=True)
ytr = (tr.Event_Label.to_numpy() != 0).astype(int)
yva = (va.Event_Label.to_numpy() != 0).astype(int)


def shuffle_within_seq(d, seed):
    """Permute row order inside each sequence, applying ONE permutation to all
    channels and the label together -> each timestep vector survives, order dies."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(d))
    for s in np.unique(d.Sequence_ID.to_numpy()):
        m = np.where(d.Sequence_ID.to_numpy() == s)[0]
        idx[m] = rng.permutation(m)
    return d.iloc[idx].reset_index(drop=True)


def fit_score(Xtr, Xva, tag):
    m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    m.fit(Xtr, ytr)
    a = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
    print(f"  {tag:<56} AUC = {a:.4f}")
    return a


print("=== ORDER-SENSITIVITY TEST (channel vectors + labels kept intact) ===")
base = fit_score(tr[FEAT].to_numpy(), va[FEAT].to_numpy(), "temporal order intact")
scores = []
for seed in (1, 2, 3):
    s1, s2 = shuffle_within_seq(tr, seed), shuffle_within_seq(va, seed)
    scores.append(fit_score(s1[FEAT].to_numpy(), s2[FEAT].to_numpy(),
                            f"time order destroyed (seed {seed})"))
drop = base - float(np.mean(scores))
print(f"\n  mean drop when order is destroyed: {drop:+.4f}")
print("  VERDICT: task IS genuinely temporal" if drop > 0.05 else
      "  VERDICT: order barely matters -> treat as TABULAR, skip sequence models")

# ---- does a TREE model exploit sequence identity via BDepth? --------------
print("\n=== IS THE MODEL USING SEQUENCE IDENTITY (BDepth lookup)? ===")
B = ["BDepth", "BTBR"]
fit_score(tr[[*FEAT, *B]].to_numpy(), va[[*FEAT, *B]].to_numpy(), "with BDepth + BTBR")
fit_score(tr[FEAT].to_numpy(), va[FEAT].to_numpy(), "without depth columns")
print("  (BDepth is constant within a sequence, so any gain = sequence memorisation)")

# ---- how much do time-derived features add? ------------------------------
print("\n=== VALUE OF TIME-DERIVED FEATURES ===")
def deltas(d):
    out = d[FEAT].copy()
    for c in FEAT:
        out[c + "_d1"] = d[c].diff()
        out[c + "_d5"] = d[c].diff(5)
    return out

Dtr, Dva = deltas(tr), deltas(va)
cols = list(Dtr.columns)
m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
m.fit(Dtr[cols].to_numpy(), ytr)
d_auc = roc_auc_score(yva, m.predict_proba(Dva[cols].to_numpy())[:, 1])
print(f"  levels only ({len(FEAT)} feats)                     AUC = {base:.4f}")
print(f"  levels + 1s/5s deltas ({len(cols)} feats)            AUC = {d_auc:.4f}   (+{d_auc-base:.4f})")

print("\n=== IS THIS THE SAME JOB AS THE PROPOSAL? ===")
print("  Proposal asks for EARLY kick detection -> the metric is time-to-detect.")
print("  Row-level AUC says: 'once a kick is underway you can tell'.")
print("  It says nothing about whether you can tell in time to act.")