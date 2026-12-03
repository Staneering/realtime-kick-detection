"""Round 2: quantify leakage, memorization shortcuts, and the real detection ceiling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"

USE = ["Sequence_ID", "BDepth", "BTBR", "CircFlow", "FRate", "FPress", "DPPress",
       "CPress", "FIn", "FOut", "FlowDiff", "HLoad", "WBoPress", "RoPen", "WoBit",
       "MPS1", "MPS2", "MPS3", "STP", "Event_Label"]

tr = pd.read_csv(OUT + r"\train_sequences.csv", usecols=USE)
va = pd.read_csv(OUT + r"\validation_sequences.csv", usecols=USE)
meta = pd.read_csv(OUT + r"\metadata.csv")
meta = meta.set_index("sequence_id")

tr["split"] = "train"; va["split"] = "val"
df = pd.concat([tr, va], ignore_index=True)
del tr, va
print("train+val rows:", df.shape)

# ---------- A. is BDepth a memorization key across splits? ------------------
print("\n=== A. BDepth AS A MEMORIZATION KEY ===")
d_tr = set(df[df.split == "train"].BDepth.unique())
d_va = set(df[df.split == "val"].BDepth.unique())
print(f"  unique BDepth in train: {len(d_tr)}")
print(f"  unique BDepth in val  : {len(d_va)}")
print(f"  OVERLAP train&val     : {len(d_tr & d_va)}  ({len(d_tr & d_va)/max(1,len(d_va))*100:.1f}% of val)")
print(f"  -> a tree can look up 'which sequence is this' from depth and memorise its label"
      if len(d_tr & d_va) == 0 else "  -> depth values DO overlap; memorization shortcut is live")
print(f"  BDepth is constant within a sequence -> it is a sequence ID in disguise")

# ---------- B. FFT: deterministic sinusoids? (simulator artifact) -----------
print("\n=== B. SPECTRAL CONTENT (is the signal synthetic sinusoids?) ===")
s1 = df[df.Sequence_ID == 1]
for f in ["FOut", "FPress", "DPPress", "RoPen", "FRate"]:
    v = s1[f].to_numpy()
    v = v - v.mean()
    sp = np.abs(np.fft.rfft(v))
    sp[0] = 0
    top = np.argsort(sp)[::-1][:4]
    freqs = [round(float(k / 1800 * 3600), 3) for k in top]  # cycles/hour
    power = [round(float(sp[k] ** 2 / (sp ** 2).sum()), 3) for k in top]
    print(f"  {f:<8} top 4 freqs (cyc/hr) = {freqs}  power share = {power}")

# ---------- C. model ceiling: correct split vs leaky split -----------------
print("\n=== C. DETECTION CEILING AND SPLIT-LEAKAGE INFLATION ===")
feat = ["CircFlow", "FRate", "FPress", "DPPress", "CPress", "FIn", "FOut",
        "HLoad", "WBoPress", "RoPen", "WoBit", "MPS1", "MPS2", "MPS3", "STP"]
Xtr = df[df.split == "train"][feat].to_numpy(); ytr = (df[df.split == "train"].Event_Label.to_numpy() != 0).astype(int)
Xva = df[df.split == "val"][feat].to_numpy();     yva = (df[df.split == "val"].Event_Label.to_numpy() != 0).astype(int)

m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
m.fit(Xtr, ytr)
p = m.predict_proba(Xva)[:, 1]
print(f"  [HONEST: sequence-level split]      AUC = {roc_auc_score(yva, p):.4f}")

rng = np.random.default_rng(0)
perm = rng.permutation(len(df))
cut = int(0.8 * len(df))
Xl, yl = df[feat].to_numpy(), (df.Event_Label.to_numpy() != 0).astype(int)
m2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
m2.fit(Xl[perm[:cut]], yl[perm[:cut]])
p2 = m2.predict_proba(Xl[perm[cut:]])[:, 1]
print(f"  [LEAKY: row-level random split]     AUC = {roc_auc_score(yl[perm[cut:]], p2):.4f}")

# drop duplicated channels entirely -> how much of that AUC was FOut?
feat2 = [c for c in feat if c != "FOut"]
m3 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
m3.fit(df[df.split == "train"][feat2], ytr)
p3 = m3.predict_proba(df[df.split == "val"][feat2])[:, 1]
print(f"  [HONEST, FOut removed]               AUC = {roc_auc_score(yva, p3):.4f}")

# ---------- D. single most predictive feature alone -------------------------
print("\n=== D. PURE EVENT-STATUS LOOKUP (no learning needed) ===")
thr = np.percentile(df[df.split == "train"].FOut.to_numpy(), 97)
print(f"  rule: 'alert if FOut > {thr:.4f}' (a fixed threshold, zero tuning)")
print(f"  val AUC = {roc_auc_score(yva, (Xva[:, feat.index('FOut')] > thr)):.4f}")

# ---------- E. 3-class: kick vs false alarm --------------------------------
print("\n=== E. KICK (1) vs FALSE ALARM (2) ===")
ev = df[df.Event_Label != 0]
a = ev[ev.Event_Label == 1].FOut.to_numpy()
b = ev[ev.Event_Label == 2].FOut.to_numpy()
print(f"  FOut mean: kick={a.mean():.4f}  falsealarm={b.mean():.4f}")
print(f"  AUC(FOut separates kick from false alarm) = {roc_auc_score((ev.Event_Label.to_numpy()==1).astype(int), ev.FOut.to_numpy()):.4f}")
for f in ["FRate", "DPPress", "CPress", "RoPen", "WBoPress"]:
    aa = ev[ev.Event_Label == 1][f].to_numpy(); bb = ev[ev.Event_Label == 2][f].to_numpy()
    au = roc_auc_score((ev.Event_Label.to_numpy() == 1).astype(int), ev[f].to_numpy())
    print(f"  {f:<9} kick={aa.mean():10.3f}  FA={bb.mean():10.3f}   AUC={max(au,1-au):.4f}")

# ---------- F. exact duplicate rows across sequences -----------------------
print("\n=== F. EXACT DUPLICATE ROWS (simulator artifact) ===")
key = df[feat].round(6).astype(str).agg("|".join, axis=1)
print(f"  unique feature vectors: {key.nunique():,} of {len(df):,} rows"
      f"  -> {(1-key.nunique()/len(df))*100:.1f}% duplicated")
lab_by_key = pd.DataFrame({"k": key, "l": df.Event_Label}).groupby("k").l.nunique()
print(f"  feature vectors carrying >1 distinct label: {(lab_by_key>1).sum():,}")

# ---------- G. label shape: contiguous windows? ----------------------------
print("\n=== G. LABEL STRUCTURE (sequence 1 & a kick sequence) ===")
for s in [1] + meta[(meta.scenario_family=="Kick") & (meta.split=="train")].index[:2].tolist():
    sq = df[df.Sequence_ID == s]
    runs, cur, prev = [], 0, None
    for L in sq.Event_Label.to_numpy():
        if L != prev:
            if prev is not None: runs.append((prev, cur))
            prev, cur = L, 1
        else:
            cur += 1
    runs.append((prev, cur))
    print(f"  seq {s:>4}: label runs = {runs[:8]}{' ...' if len(runs) > 8 else ''}  (total {len(runs)} runs)")