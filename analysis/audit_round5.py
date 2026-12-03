"""Round 5: detection latency, signal composition, and how FIn/FOut were made."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output"
FE = ["FOut", "FPress", "DPPress", "CPress", "FRate", "CircFlow", "RoPen", "WBoPress", "FIn"]

tr = pd.read_csv(OUT + r"\train_sequences.csv", usecols=["Sequence_ID", *FE, "Event_Label"])
va = pd.read_csv(OUT + r"\validation_sequences.csv", usecols=["Sequence_ID", *FE, "Event_Label"])
meta = pd.read_csv(OUT + r"\metadata.csv").set_index("sequence_id")
print(f"train {tr.shape}  val {va.shape}   metadata split values: {meta.split.unique()}")

# ---------- 1. detection latency, correct splits --------------------------
print("\n=== 1. HOW LONG DOES A TRAINED DETECTOR TAKE TO FIRE? ===")
m = HistGradientBoostingClassifier(max_iter=200, random_state=0)
m.fit(tr[FE], (tr.Event_Label != 0).astype(int))
va = va.copy()
va["p"] = m.predict_proba(va[FE])[:, 1]

lead, missed, total = [], 0, 0
for s in va.Sequence_ID.unique():
    sq = va[va.Sequence_ID == s].reset_index(drop=True)
    lab = sq.Event_Label.to_numpy()
    if lab.max() != 1:
        continue
    total += 1
    t0 = int(np.argmax(lab == 1))
    fi = np.where((sq.p.to_numpy() > 0.5) & (lab == 1))[0]
    if len(fi):
        lead.append(int(fi[0] - t0))
    else:
        missed += 1
lead = np.array(lead)
print(f"  val kick sequences: {total}   detected: {len(lead)}   missed: {missed}")
print(f"  fire time vs true onset: median={np.median(lead):+.0f}s  mean={lead.mean():+.0f}s  max={lead.max()}s")
for lo, hi, lab in [(-999, 30, "0-30s"), (30, 60, "30-60s"), (60, 120, "60-120s"),
                    (120, 300, "2-5min"), (300, 9999, ">5min LATE")]:
    f = ((lead > lo) & (lead <= hi)).mean() * 100
    print(f"    fired in {lab:<11} {f:5.1f}%")
print("  -> a real detector must fire within the first 30-60s to be operationally useful")

# ---------- 2. signal composition ----------------------------------------
print("\n=== 2. SIGNAL COMPOSITION (where is the energy?) ===")
print(f"  {'channel':<9} {'power <0.05Hz':>15} {'power >1Hz':>13}   note")
for c in ["FOut", "FPress", "DPPress", "CPress", "FRate", "RoPen", "HLoad"]:
    v = dfc = None
    s1 = va[va.Sequence_ID == va.Sequence_ID.iloc[0]][c].to_numpy()
    s1 = s1 - s1.mean()
    sp = np.abs(np.fft.rfft(s1)) ** 2
    f = np.fft.rfftfreq(len(s1), d=1.0)
    lo = sp[f < 0.05].sum() / sp.sum()
    hi = sp[f > 1.0].sum() / sp.sum()
    print(f"  {c:<9} {lo*100:14.1f}% {hi*100:12.2f}%")
print("  (>1Hz power is process noise; <0.05Hz is slow drift/trend)")

# ---------- 3. noise-only channels ---------------------------------------
print("\n=== 3. WHICH CHANNELS CARRY NO EVENT INFORMATION? ===")
y = (va.Event_Label != 0).astype(int)
for c in FE:
    a = roc_auc_score(y, va[c])
    print(f"  {c:<9} AUC = {max(a, 1-a):.4f}")

# ---------- 4. false-alarm families -------------------------------------
print("\n=== 4. CAN THE MODEL TELL A FALSE ALARM FROM A REAL KICK? ===")
va["ScenarioFam"] = va.Sequence_ID.map(meta.scenario_family)
va["ScenType"] = va.Sequence_ID.map(meta.scenario_type)
fa = va[va.ScenarioFam == "FalseAlarm"].copy()
fa["true_fa"] = (fa.Event_Label == 2).astype(int)
print(f"  val false-alarm rows: {len(fa):,}  (labelled 2: {fa.true_fa.sum():,})")
X = fa[["FOut", "FPress", "DPPress", "CPress", "FRate", "CircFlow", "RoPen", "WBoPress"]]
for s in fa.ScenType.unique():
    sub = fa[fa.ScenType == s]
    if sub.true_fa.nunique() < 2:
        only = int(sub.true_fa.iloc[0])
        print(f"  {s:<26} all rows same label ({only}), n={len(sub)}")
        continue
    a = roc_auc_score(sub.true_fa, sub.FOut)
    print(f"  {s:<26} FOut AUC = {max(a,1-a):.4f}   n={len(sub)}")

# ---------- 5. what does FOut actually encode? ---------------------------
print("\n=== 5. FOut BY LABEL (is FOut just the label in disguise?) ===")
print(f"  normal      mean={va[va.Event_Label==0].FOut.mean():8.4f}  std={va[va.Event_Label==0].FOut.std():.4f}")
print(f"  kick        mean={va[va.Event_Label==1].FOut.mean():8.4f}  std={va[va.Event_Label==1].FOut.std():.4f}")
print(f"  false alarm mean={va[va.Event_Label==2].FOut.mean():8.4f}  std={va[va.Event_Label==2].FOut.std():.4f}")
print(f"  FIn         mean={va.FIn.mean():8.4f}  std={va.FIn.std():.4f}   <- FIn is the SAME for all labels")
print("  FlowDiff = FOut - FIn. If FIn is flat, FlowDiff is just FOut shifted.")
print(f"  corr(FOut, FIn) = {va.FOut.corr(va.FIn):.4f}")