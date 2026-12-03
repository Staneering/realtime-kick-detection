"""Deep structural audit of the kick-detection competition dataset.

Answers: is the public feature set actually leakage-free, what is the real
temporal structure, and what is achievable with a sequence-level split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"

print("=" * 78)
print("1. LOADING train_sequences.csv")
print("=" * 78)
df = pd.read_csv(
    rf"{OUT}\train_sequences.csv",
    dtype={"Sequence_ID": np.int32, "Event_Label": np.int8},
)
print(f"shape={df.shape}")
print(f"memory={df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print(f"sequences={df.Sequence_ID.nunique()}")

meta = pd.read_csv(rf"{OUT}\metadata.csv")
print(f"metadata rows={len(meta)}, splits={meta.split.value_counts().to_dict()}")

print()
print("=" * 78)
print("2. LABEL DISTRIBUTION")
print("=" * 78)
lab = df.Event_Label
print(lab.value_counts().sort_index())
print(f"kick share   = {(lab == 1).mean():.4%}")
print(f"false share  = {(lab == 2).mean():.4%}")
print(f"event share  = {(lab != 0).mean():.4%}")

# Per-sequence label composition: are events contiguous single runs?
print()
print("--- per-sequence event structure ---")
g = df.groupby("Sequence_ID", sort=False)
nuniq = g.Event_Label.nunique()
print(f"sequences with >1 distinct label: {(nuniq > 1).sum()} / {len(nuniq)}")

# Are events a single contiguous block? count label transitions within a sequence
trans = df.sort_values(["Sequence_ID", "timestamp_s"]).groupby("Sequence_ID").Event_Label.apply(
    lambda s: int((s.diff().fillna(0) != 0).sum())
)
print(f"label transitions per sequence: mean={trans.mean():.2f} max={trans.max()}")
print(trans.value_counts().head(10))

print()
print("=" * 78)
print("3. LEAKAGE: single-feature AUC  (random row split -- optimistic)")
print("=" * 78)
feats = [c for c in df.columns if c not in ("Event_Label", "Sequence_ID", "timestamp_s")]
y = (df.Event_Label == 1).astype(int)  # kick vs not
rows = []
for c in feats:
    v = df[c].to_numpy()
    if np.all(np.isnan(v)) or np.nanstd(v) == 0:
        rows.append((c, np.nan, np.nan, "CONSTANT"))
        continue
    try:
        auc = roc_auc_score(y, v)
    except Exception:
        auc = np.nan
    rows.append((c, auc, np.nanstd(v), ""))
r = pd.DataFrame(rows, columns=["feature", "auc_kick_vs_rest", "std", "note"]).sort_values(
    "auc_kick_vs_rest", ascending=False
)
print(r.to_string(index=False))

print()
print("=" * 78)
print("4. LEAKAGE: correlation matrix of the top channels")
print("=" * 78)
key = ["FIn", "FOut", "FlowDiff", "CircFlow", "FRate", "FPress", "DPPress", "CPress", "WBoPress"]
print(df[key].corr().round(4).to_string())

print()
print("--- is FlowDiff just a shifted FOut? ---")
fd = df.FlowDiff
fo = df.FOut
print(f"corr(FlowDiff, FOut) = {fd.corr(fo):.6f}")
print(f"mean(FOut - FlowDiff) = {(fo - fd).mean():.6f}   std = {(fo - fd).std():.6f}")
print("  -> if ~0.953 with tiny std, FlowDiff == FOut - const, i.e. no new information")

print()
print("=" * 78)
print("5. AUTOCORRELATION -- effective sample size")
print("=" * 78)
sig = df[df.Sequence_ID == df.Sequence_ID.iloc[0]].sort_values("timestamp_s")
print(f"using sequence {sig.Sequence_ID.iloc[0]}, n={len(sig)}")
ac = {}
for c in ["FIn", "FOut", "FlowDiff", "FPress", "WBoPress", "FRate", "BDepth"]:
    s = sig[c].to_numpy()
    s = s - s.mean()
    denom = np.dot(s, s)
    ac[c] = [float(np.dot(s[: len(s) - k], s[k:]) / denom) for k in range(0, 121)]
    nz = [k for k, v in enumerate(ac[c]) if v < 0.05]
    print(f"  {c:10s} lag1={ac[c][1]:+.4f}  lag10={ac[c][10]:+.4f}  lag60={ac[c][60]:+.4f}  "
          f"first lag with |ac|<0.05: {nz[0] if nz else '>120'}")

print()
print("--- integrated autocorrelation time (in samples) for FlowDiff ---")
s = sig.FlowDiff.to_numpy()
s = s - s.mean()
denom = np.dot(s, s)
maxlag = 400
full = np.array([float(np.dot(s[: len(s) - k], s[k:]) / denom) for k in range(maxlag)])
tau = 1.0 + 2.0 * full[1:].sum()
tau = max(tau, 1.0)
print(f"tau_int = {tau:.1f} samples ({tau:.1f} s)")
print(f"effective independent samples in ONE 1800-row sequence ~ {1800 / tau:.1f}")
print(f"=> across 700 train sequences, effective n ~ {700 * 1800 / tau:.0f}, NOT {len(df)}")

print()
print("=" * 78)
print("6. CONSTANT / DEGENERATE CHANNELS")
print("=" * 78)
st = df[feats].std()
nz = st[st == 0]
print(f"constant channels: {list(nz.index)}")
print("\nlow-variance channels (std < 1e-3):")
print(st[st < 1e-3].to_string())

print()
print("--- BDepth within sequence 1 ---")
print(sig[["timestamp_s", "BDepth", "BTBR", "RoPen"]].head(3).to_string(index=False))
print("unique BDepth in seq 1:", sig.BDepth.nunique())

print()
print("=" * 78)
print("7. SEQUENCE-LEVEL SPLIT SANITY: can the model cheat via sequence identity?")
print("=" * 78)
# Do scenarios partition cleanly? If BDepth/Normal patterns identify the scenario,
# and scenarios are shared across splits, a model can memorize "this looks like
# LargeKick_Deep" rather than learning kick physics.
print("scenario x split (from metadata):")
print(pd.crosstab(meta.scenario_type, meta.split).to_string())

print()
print("--- overlap check: do train/test sequences share scenario types? ---")
tr = set(meta[meta.split == "train"].scenario_type)
te = set(meta[meta.split == "test"].scenario_type)
va = set(meta[meta.split == "validation"].scenario_type)
print(f"test scenarios not in train: {te - tr}")
print(f"val scenarios not in train: {va - tr}")

print()
print("=" * 78)
print("8. EVENT ONSET: how much 'normal' lead-in exists before a kick?")
print("=" * 78)
kseq = meta[(meta.kick_present == True) & (meta.kick_start_time_s.notna())]
print(f"kick sequences in train/val/test: {len(kseq)}")
print("kick_start_time_s distribution:")
print(kseq.kick_start_time_s.describe().to_string())
print(f"\nmin lead-in before kick onset: {kseq.kick_start_time_s.min()} s")
print(f"max kick_duration_s: {kseq.kick_duration_s.max()} s")

print()
print("=" * 78)
print("9. FALSE-ALARM vs KICK separability (this is the hard part)")
print("=" * 78)
sub = df[df.Event_Label != 0].copy()
X = sub[feats].to_numpy()
y = (sub.Event_Label == 1).astype(int).to_numpy()
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

sc = StandardScaler().fit(X)
Xs = sc.transform(X)
groups = sub.Sequence_ID.to_numpy()
gkf = GroupKFold(n_splits=4)
aucs = []
for trn, tst in gkf.split(Xs, y, groups):
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xs[trn], y[trn])
    aucs.append(roc_auc_score(y[tst], clf.predict_proba(Xs[tst])[:, 1]))
print(f"LR (kick vs false-alarm, grouped CV) AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
print("  (this is the number that actually matters for well control: can we tell")
print("   a real kick from an operational false alarm?)")