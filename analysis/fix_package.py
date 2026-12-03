"""Phase 0 remediation: produce a corrected competition package in output_v2/.

Fixes applied (from STRATEGY.md section 5.1):
  1. Drop BTBR   - byte-identical to BDepth.
  2. Drop FlowDiff - == FOut - FIn exactly, corr 0.999963 with FOut.
  3. Inject realistic sensor realism that the original data lacks entirely:
       - white measurement noise at 0.1%-0.5% of channel std (PDF-requested level)
       - low-frequency calibration drift (bounded random walk)
       - quantisation to a sensor resolution floor
       - 0.1%-0.5% missing values (PDF lists this as "Missing" in the old package)
     The original data had 0.00% of spectral power above 1 Hz, i.e. analytic curves.
  4. Emit Parquet partitioned by split and sequence block.

Labels, timestamps and Sequence_ID are never modified.
Noise is deterministic per sequence: rng = default_rng(sequence_id * 1009 + 7777),
so the same sequence always gets the same noise and no two sequences collide.

The original output/ directory is left untouched.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r"C:\Users\HomePC\Documents\kick_detection_competition\kick_detection_competition\kick_detection_competition\output")
DST = Path(r"C:\Users\HomePC\Documents\kick_detection_competition\output_v2")

DROP = ["BTBR", "FlowDiff"]           # exact duplicates, see module docstring
CHANNELS = [                            # channel -> physical resolution of the sensor
    "BDepth", "CircFlow", "FRate", "FDensity", "SMSpeed", "BSize", "MVis",
    "FPress", "DPPress", "CPress", "FIn", "FOut", "RoPen", "WoBit", "HLoad",
    "WBoPress", "MPS1", "MPS2", "MPS3", "AMTD", "ATMPV", "ATMYP", "STP",
]
RESOLUTION = {
    "BDepth": 0.01, "CircFlow": 0.001, "FRate": 0.01, "FDensity": 0.01,
    "SMSpeed": 0.01, "BSize": 0.001, "MVis": 0.1, "FPress": 1.0, "DPPress": 1.0,
    "CPress": 1.0, "FIn": 0.001, "FOut": 0.001, "RoPen": 0.1, "WoBit": 1.0,
    "HLoad": 1.0, "WBoPress": 1.0, "MPS1": 0.01, "MPS2": 0.01, "MPS3": 0.01,
    "AMTD": 0.01, "ATMPV": 0.01, "ATMYP": 0.01, "STP": 1.0,
}
T = 1800          # rows per sequence
BLOCK = 25        # sequences per parquet part file
NOISE_FRAC = (0.001, 0.005)    # 0.1%-0.5% white noise, as a fraction of channel std
DRIFT_FRAC = (0.002, 0.010)    # calibration drift, as a fraction of channel std
MISSING_FRAC = (0.001, 0.005)  # 0.1%-0.5% missing values (PDF requirement)
SALT = 7777


def seq_rng(sequence_id: int) -> np.random.Generator:
    return np.random.default_rng(sequence_id * 1009 + SALT)


def make_real(clean: np.ndarray, sids: np.ndarray, stats: dict) -> np.ndarray:
    """clean: (n_seq, T, n_ch) float32 clean data. Returns realistic version."""
    out = clean.astype(np.float64).copy()
    n_seq = clean.shape[0]

    noise_frac = np.empty((n_seq, clean.shape[2]))
    drift_frac = np.empty((n_seq, clean.shape[2]))
    miss_rate = np.empty((n_seq, clean.shape[2]))
    res_eff = np.empty((n_seq, clean.shape[2]))

    for i in range(n_seq):
        rng = seq_rng(int(sids[i]))
        noise_frac[i] = rng.uniform(*NOISE_FRAC, size=clean.shape[2])
        drift_frac[i] = rng.uniform(*DRIFT_FRAC, size=clean.shape[2])
        miss_rate[i] = rng.uniform(*MISSING_FRAC, size=clean.shape[2])
        res_eff[i] = np.minimum([RESOLUTION[c] for c in CHANNELS], stats["std"] * 0.02)

    # per-sequence, per-channel scales broadcast over time
    sigma = (noise_frac * stats["std"]).reshape(n_seq, 1, -1)
    dtarget = (drift_frac * stats["std"]).reshape(n_seq, 1, -1)
    res = res_eff.reshape(n_seq, 1, -1)

    for i in range(n_seq):
        rng = seq_rng(int(sids[i]))
        n_ch = clean.shape[2]

        # (a) white measurement noise
        out[i] += rng.standard_normal((T, n_ch)) * sigma[i]

        # (b) calibration drift: bounded random walk, total std == drift target
        d = np.cumsum(rng.standard_normal((T, n_ch)), axis=0)
        d -= d.mean(axis=0, keepdims=True)
        d *= dtarget[i] / np.maximum(d.std(axis=0, keepdims=True), 1e-12)
        out[i] += d

        # (c) quantisation to the sensor resolution floor
        out[i] = np.round(out[i] / res[i]) * res[i]

        # (d) missing values
        out[i][rng.random((T, n_ch)) < miss_rate[i]] = np.nan

    return out.astype(np.float32)


def main() -> None:
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "audit").mkdir(parents=True)

    report = {"dropped_columns": DROP, "splits": {}}
    all_rows = 0
    all_missing = 0
    all_cells = 0

    for split in ["train", "validation", "test"]:
        df = pd.read_csv(SRC / f"{split}_sequences.csv",
                         dtype={c: np.float32 for c in CHANNELS})
        n_seq = len(df) // T
        assert len(df) == n_seq * T
        sids = df["Sequence_ID"].to_numpy()[::T]
        keep_meta = [c for c in ["timestamp_s", "Sequence_ID", "Event_Label"]
                     if c in df.columns]

        clean = df[CHANNELS].to_numpy().reshape(n_seq, T, len(CHANNELS))
        stats = {"std": clean.reshape(-1, len(CHANNELS)).std(axis=0)}
        real = make_real(clean, sids, stats)

        miss = np.isnan(real).sum()
        all_missing += int(miss)
        all_cells += real.size
        all_rows += real.shape[0] * T

        parts = []
        for start in range(0, n_seq, BLOCK):
            stop = min(start + BLOCK, n_seq)
            sl = slice(start * T, stop * T)
            blk = pd.DataFrame(real[start:stop].reshape(-1, len(CHANNELS)),
                               columns=CHANNELS)
            blk.insert(0, "Sequence_ID", np.repeat(sids[start:stop], T))
            blk.insert(0, "timestamp_s", np.tile(np.arange(T, dtype=np.int32), stop - start))
            if "Event_Label" in df.columns:
                blk["Event_Label"] = df["Event_Label"].to_numpy()[sl]
            parts.append(blk)

        outdir = DST / "data" / split
        outdir.mkdir(parents=True, exist_ok=True)
        for j, blk in enumerate(parts):
            blk.to_parquet(outdir / f"part-{j:03d}.parquet", index=False,
                           compression="zstd")

        report["splits"][split] = {
            "sequences": int(n_seq),
            "rows": int(n_seq * T),
            "columns_kept": len(CHANNELS) + len(keep_meta),
            "missing_value_pct": round(float(miss / real.size * 100), 4),
            "parquet_parts": len(parts),
        }
        print(f"  {split:<11} {n_seq:>4} seqs  {n_seq*T:>9,} rows  "
              f"missing={miss/real.size*100:.3f}%  parts={len(parts)}")
        del df, clean, real

    report["overall_missing_value_pct"] = round(all_missing / all_cells * 100, 4)
    report["total_rows"] = all_rows
    report["noise_model"] = {
        "white_noise_frac_of_std": list(NOISE_FRAC),
        "drift_frac_of_std": list(DRIFT_FRAC),
        "missing_frac": list(MISSING_FRAC),
        "seed_rule": f"numpy default_rng(sequence_id * 1009 + {SALT})",
    }
    (DST / "audit" / "remediation_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {DST}")
    print(f"total missing values: {all_missing:,} "
          f"({all_missing/all_cells*100:.3f}% of cells)")


if __name__ == "__main__":
    main()