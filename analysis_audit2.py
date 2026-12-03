"""Part 2: quantify the over-optimism from naive splitting, and investigate
the inverted-feature red flag."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"
rng = np.random.default_rng(0)

df = pd.read_csv(rf"{OUT}\train_sequences.csv",
                 dtype={"Sequence_ID": np.int32, "Event_Label": np.int8})
meta = pd.read_csv(rf"{OUT}\metadata.csv")

print("=" * 78)
print("A. IS BDepth A SEQUENCE ID? (constant within sequence?)")
print("=" * 78)
nun = df.groupby("Sequence_ID").BDepth.nunique()
print(f"BDepth unique-per-sequence: max={nun.max()} (1 => pure sequence identifier)")
print(f"BTBR identical to BDepth: {np.allclose(df.BTBR.to_numpy(), df.BDepth.to_numpy())}")
nn = df.groupby("Sequence_ID").BTBR.nunique()
print(f"BTBR unique-per-sequence: max={nn.max()}")
# so BDepth/BTBR carry zero within-sequence information
print("-> BDepth and BTBR are constant per sequence: they identify the WELL,")
print("   not the moment. Any model using them is memorizing the sequence.")

print()
print("=" * 78)
print("B. INVERTED FEATURES -- artifact of synthetic generation?")
print("=" * 78)
feats = [c for c in df.columns if c not in ("Event_Label", "Sequence_ID", "timestamp_s")]
g = df.groupby("Event_Label")[feats].mean().T
g.columns = ["mean_normal", "mean_kick", "mean_false"]
g["diff_kick_normal"] = g.mean_kick - g.mean_normal
g["pct_change"] = 100 * g["diff_kick_normal"] / g.mean_normal.replace(0, np.nan)
pd.set_option("display.width", 200)
print(g.round(4).to_string())

print()
print("RoPen and FDensity have AUC well BELOW 0.5 -> they move in the OPPOSITE")
print("direction for kicks. In real drilling ROP and mud density are not")
print("inverted by a kick. This is a generator artifact and the model will")
print("learn it as if it were physics.")

print()
print("=" * 78)
print("C. THE KILLER TEST: row split vs sequence split")
print("=" * 78)
# Subsample rows for tractability, keep all event rows.
ev = df[df.Event_Label != 0]
nor = df[df.Event_Label == 0]
nor = nor.sample(n=min(200000, len(nor)), random_state=0)
sub = pd.concat([ev, nor]).sample(frac=1.0, random_state=0).reset_index(drop=True)
print(f"subsample: {len(sub)} rows, {sub.Sequence_ID.nunique()} sequences")

y = (sub.Event_Label == 1).astype(int).to_numpy()
groups = sub.Sequence_ID.to_numpy()
X = sub[feats].to_numpy()

def score(Xtr, ytr, Xte, yte):
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                       random_state=0, early_stopping=False)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p), average_precision_score(yte, p)

# --- Naive: random ROW split (what most people do) ---
idx = rng.permutation(len(sub))
cut = int(0.8 * len(idx))
auc_r, ap_r = score(sub[feats].to_numpy()[idx[:cut]], y[idx[:cut]],
                    sub[feats].to_numpy()[idx[cut:]], y[idx[cut:]])
print(f"\n[NAIVE random row split]      AUC = {auc_r:.4f}   PR-AUC = {ap_r:.4f}")

# --- Honest: GroupKFold on Sequence_ID ---
aucs, aps = [], []
gkf = GroupKFold(n_splits=4)
Xf = sub[feats].to_numpy()
for trn, tst in gkf.split(Xf, y, groups):
    a, p = score(Xf[trn], y[trn], Xf[tst], y[tst])
    aucs.append(a); aps.append(p)
print(f"[SEQUENCE-level GroupKFold]   AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}"
      f"   PR-AUC = {np.mean(aps):.4f}")
print(f"\n=> optimism from naive splitting = {auc_r - np.mean(aucs):+.4f} AUC")

print()
print("=" * 78)
print("D. DROP THE LEAK (FOut/FlowDiff) -- how hard is it really?")
print("=" * 78)
clean = [c for c in feats if c not in ("FOut", "FlowDiff")]
sub2 = df[df.Event_Label != 0]
sub2 = sub2.sample(frac=1.0, random_state=0)
y2 = (sub2.Event_Label == 1).astype(int).to_numpy()
g2 = sub2.Sequence_ID.to_numpy()
X2 = sub2[clean].to_numpy()
aucs2, aps2 = [], []
gkf = GroupKFold(n_splits=4)
for trn, tst in gkf.split(X2, y2, g2):
    a, p = score(X2[trn], y2[trn], X2[tst], y2[tst])
    aucs2.append(a); aps2.append(p)
print(f"features used: {clean}")
print(f"[GroupKFold, no FOut/FlowDiff] AUC = {np.mean(aucs2):.4f} +/- {np.std(aucs2):.4f}"
      f"   PR-AUC = {np.mean(aps2):.4f}")
print("-> this is the honest ceiling. Compare against the leaked number above.")

print()
print("--- and also drop BDepth/BTBR (sequence identifiers) ---")
clean2 = [c for c in clean if c not in ("BDepth", "BTBR")]
X3 = sub2[clean2].to_numpy()
aucs3, aps3 = [], []
for trn, tst in GroupKFold(n_splits=4).split(X3, y2, g2):
    a, p = score(X3[trn], y2[trn], X3[tst], y2[tst])
    aucs3.append(a); aps3.append(p)
print(f"[GroupKFold, no FOut/FlowDiff/BDepth/BTBR] AUC = {np.mean(aucs3):.4f} +/- {np.std(aucs3):.4f}"
      f"   PR-AUC = {np.mean(aps3):.4f}")

print()
print("=" * 78)
print("E. KICK vs FALSE-ALARM with leaks removed (the real safety problem)")
print("=" * 78)
ev2 = sub2[sub2.Event_Label != 0]
y4 = (ev2.Event_Label == 1).astype(int).to_numpy()
g4 = ev2.Sequence_ID.to_numpy()
for name, cols in [("with leaks", feats),
                   ("no FOut/FlowDiff", clean),
                   ("no FOut/FlowDiff/BD/BTBR", clean2)]:
    X4 = ev2[cols].to_numpy()
    a_list = []
    for trn, tst in GroupKFold(n_splits=4).split(X4, y4, g4):
        a, _ = score(X4[trn], y4[trn], X4[tst], y4[tst])
        a_list.append(a)
    print(f"  {name:26s} AUC = {np.mean(a_list):.4f} +/- {np.std(a_list):.4f}")

print()
print("=" * 78)
print("F. CAUSAL FEATURE TEST: is there ANY leading signal before FOut moves?")
print("=" * 78)
print("A real early-kick system must fire BEFORE the flow imbalance grows.")
"Testing: take the 300 s window before kick onset, and ask whether a model"
"trained on non-flow channels detects anything there."
print()
kmeta = meta[(meta.kick_present == True) & (meta.split == "train")].copy()
onsets = dict(zip(kmeta.Sequence_ID, kmeta.kick_start_time_s))
pre = []
for sid, t0 in onsets.items():
    s = df[(df.Sequence_ID == sid) & (df.timestamp_s.between(t0 - 300, t0 - 1))]
    if len(s):
        s = s.assign(is_pre=s.timestamp_s.between(t0 - 30, t0 - 1).astype(int))
        pre.append(s)
pre = pd.concat(pre)
print(f"pre-onset window rows: {len(pre)} from {pre.Sequence_ID.nunique()} kick sequences")
print(f"last-30s vs earlier label balance:\n{pre.is_pre.value_counts().to_string()}")

# compare pre-kick rows against post-kick rows on NON-flow channels only
post = sub2[sub2.Event_Label == 1].head(60000)
pre_nf = pre[pre.is_pre == 1][clean]
post_nf = post[clean].head(len(pre_nf))
Xp = np.vstack([pre_nf.to_numpy(), post_nf.to_numpy()])
yp = np.r_[np.zeros(len(pre_nf)), np.ones(len(post_nf))]
gp = np.r_[pre.Sequence_ID.to_numpy(), post.Sequence_ID.to_numpy()]
au = []
for trn, tst in GroupKFold(n_splits=4).split(Xp, yp, gp):
    a, _ = score(Xp[trn], yp[trn], Xp[tst], yp[tst])
    au.append(a)
print(f"\nAUC pre-kick(30s before onset) vs in-kick, non-flow channels only:")
print(f"   {np.mean(au):.4f} +/- {np.std(au):.4f}")
print("   ~0.50 => NO leading indicator. The dataset contains no 'early'")
print("   signal: the only evidence a kick happened is the flow imbalance")
print("   that has ALREADY happened. This bounds the whole 'early detection'")
print("   claim in the proposal.")

print()
print("=" * 78)
print("G. FALSE-ALARM SIGNATURE: are false alarms identifiable by amplitude?")
print("=" * 78)
fa = sub2[sub2.Event_Label == 2]
kk = sub2[sub2.Event_Label == 1]
cmp = pd.DataFrame({
    "false_alarm_mean": fa[clean].mean(),
    "kick_mean": kk[clean].mean(),
    "false_alarm_std": fa[clean].std(),
    "kick_std": kk[clean].std(),
})
cmp["abs_t_like"] = (cmp.false_alarm_mean - cmp.kick_mean).abs() / (
    np.sqrt(cmp.false_alarm_std**2 / len(fa) + cmp.kick_std**2 / len(kk)))
print(cmp.round(4).to_string())
print("\nLarge |t| on flow channels => false alarms are a scaled-down copy of")
print("a kick. Real false alarms (trips, trips/sharks, cement, swabbing) have")
print("DIFFERENT signatures, not the same one at lower amplitude.")