"""Forensic audit of the public competition package.

Answers: what can a model actually learn, and from where?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"
TRAIN = OUT + r"\train_sequences.csv"

READ = ["timestamp_s", "Sequence_ID", "BDepth", "BTBR", "CircFlow", "FRate",
        "FPress", "DPPress", "CPress", "FIn", "FOut", "FlowDiff", "HLoad",
        "WBoPress", "RoPen", "WoBit", "MPS1", "MPS2", "MPS3", "STP",
        "Event_Label"]

df = pd.read_csv(TRAIN, usecols=READ)
print("loaded", df.shape)

lab = df["Event_Label"].to_numpy()
seq = df["Sequence_ID"].to_numpy()
feats = [c for c in READ if c not in ("timestamp_s", "Sequence_ID", "Event_Label")]

print("\n=== LABEL DISTRIBUTION (train) ===")
u, c = np.unique(lab, return_counts=True)
for uu, cc in zip(u, c):
    print(f"  label {uu}: {cc:>9,}  ({cc/len(lab)*100:5.2f}%)")

# ---------------- 1. leak check: is FlowDiff exactly FOut - FIn? -------------
fd_calc = df["FOut"].to_numpy() - df["FIn"].to_numpy()
fd_pub = df["FlowDiff"].to_numpy()
print("\n=== 1. FLOWDIFF IDENTITY CHECK ===")
print("  max |FlowDiff - (FOut - FIn)| =", np.abs(fd_pub - fd_calc).max())
print("  corr(FlowDiff, FOut) =", np.corrcoef(fd_pub, df["FOut"])[0, 1].round(6))
print("  corr(FlowDiff, FIn)  =", np.corrcoef(fd_pub, df["FIn"])[0, 1].round(6))

# ---------------- 2. per-feature AUC vs kick binary --------------------------
rng = np.random.default_rng(0)
idx = rng.choice(len(lab), size=400_000, replace=False)
y_kick = (lab[idx] != 0).astype(int)

print("\n=== 2. SINGLE-FEATURE AUC (subsample 400k) vs 'is an event' ===")
rows = []
for f in feats:
    v = df[f].to_numpy()[idx]
    if np.nanstd(v) == 0:
        rows.append((f, np.nan, np.nanstd(v), "CONSTANT"))
        continue
    a = roc_auc_score(y_kick, v)
    a = max(a, 1 - a)
    rows.append((f, a, np.nanstd(v), ""))
rows.sort(key=lambda r: (-(r[1] if r[1] == r[1] else -1)))
print(f"  {'feature':<10} {'AUC':>7}  {'std':>12}")
for f, a, s, note in rows:
    aa = f"{a:.4f}" if a == a else "  n/a"
    print(f"  {f:<10} {aa:>7}  {s:>12.6g}  {note}")

# ---------------- 3. autocorrelation / effective sample size -----------------
print("\n=== 3. TEMPORAL AUTOCORRELATION (sequence 1, lag in seconds) ===")
one = df[df["Sequence_ID"] == 1]
for f in ["FOut", "FIn", "FlowDiff", "FPress", "HLoad", "RoPen"]:
    v = one[f].to_numpy()
    v = v - v.mean()
    denom = np.dot(v, v)
    ac = [float(np.dot(v[:-k], v[k:]) / denom) if denom > 0 else np.nan
          for k in (1, 5, 30, 120, 600)]
    print(f"  {f:<9} lag1={ac[0]:+.3f} lag5={ac[1]:+.3f} lag30={ac[2]:+.3f} "
          f"lag120={ac[3]:+.3f} lag600={ac[4]:+.3f}")

# integrated autocorrelation time -> effective sample size
v = one["FOut"].to_numpy(); v = v - v.mean(); denom = np.dot(v, v)
n = 1800
tau = 0.5
for k in range(1, 400):
    r = np.dot(v[:-k], v[k:]) / denom
    if r < 0.05:
        break
    tau += r
print(f"\n  FOut: integrated autocorr time ~ {tau:.1f} s")
print(f"  effective independent samples per 1800-row sequence ~ {n/tau:.1f} (not 1800)")
print(f"  effective independent samples across 1000 sequences  ~ {1000*n/tau:,.0f} (not 1.8M)")

# ---------------- 4. duplicate / near-duplicate columns ---------------------
print("\n=== 4. REDUNDANT COLUMN PAIRS (|r| > 0.99) ===")
cols = feats
cm = df[cols].corr().abs().to_numpy()
names = list(cols)
seen = set()
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if cm[i, j] > 0.99:
            print(f"  {names[i]:<9} ~ {names[j]:<9}  |r| = {cm[i,j]:.6f}")

# BDepth vs BTBR identity
bd, bt = df["BDepth"].to_numpy(), df["BTBR"].to_numpy()
print(f"\n  BDepth == BTBR exactly? {np.array_equal(bd, bt)}")
print(f"  BDepth range: {bd.min():.2f} .. {bd.max():.2f}")
print(f"  BTBR   range: {bt.min():.2f} .. {bt.max():.2f}")

# ---------------- 5. how constant is depth within a sequence? --------------
print("\n=== 5. PER-SEQUENCE FEATURE CONSTANCY (first 30 sequences) ===")
g = df.groupby("Sequence_ID")
nun = g.nunique().mean()
for f in feats:
    frac = nun[f] / 1800 * 100
    flag = "  <-- effectively constant in-sequence" if frac < 5 else ""
    print(f"  {f:<10} mean unique vals/seq = {nun[f]:8.1f}  ({frac:5.2f}% of rows){flag}")

# ---------------- 6. ONSET DETECTABILITY ----------------------------------
print("\n=== 6. SIGNAL AT EVENT ONSET (kick vs normal, 60s window) ===")
meta = pd.read_csv(OUT + r"\metadata.csv")
kicks = meta[(meta.scenario_family == "Kick") & (meta.split == "train")]["sequence_id"].to_numpy()[:60]
onset = meta.set_index("sequence_id")["kick_start_time_s"].to_dict()

pre, dur, post = [], [], []
for s in kicks:
    sq = df[df.Sequence_ID == s]
    t0 = int(onset[s]); d = int(meta.set_index("sequence_id")["kick_duration_s"].get(s, 0))
    arr = sq["FlowDiff"].to_numpy()
    lo = max(0, t0 - 60)
    pre.append(arr[lo:t0])
    post.append(arr[t0:t0 + 60])
    dur.append(arr[t0:t0 + min(d, 60)])

pre_m, post_m = np.concatenate(pre), np.concatenate(post)
print(f"  FlowDiff 60s BEFORE onset: mean={pre_m.mean():+.5f}  std={pre_m.std():.5f}")
print(f"  FlowDiff  0-60s AFTER    : mean={post_m.mean():+.5f}  std={post_m.std():.5f}")
print(f"  separation (mean shift / pre-std) = {(post_m.mean()-pre_m.mean())/pre_m.std():.2f} sigma")
print(f"  fraction of post-onset rows > pre-95th pct ({(np.percentile(pre_m,95)):+.5f}) = "
      f"{(post_m > np.percentile(pre_m, 95)).mean()*100:.1f}%")