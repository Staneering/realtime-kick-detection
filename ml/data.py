"""Data loading for the kick detector.

Splits stay separate. A median, a scale or a threshold must never be fitted
across a split boundary - that is how a clean validation score becomes a lie.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


SPLITS: tuple[str, ...] = ("train", "validation", "test")


def _split_parts(split: str) -> list[Path]:
    return sorted((C.DATA_V2 / split).glob("*.parquet"))


def _schema_columns(split: str) -> list[str]:
    """Column names of a split without reading it (Parquet footer only)."""
    parts = _split_parts(split)
    if not parts:
        return []
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(parts[0]).schema_arrow.names)


def has_labels(split: str) -> bool:
    """Whether this split's rows can be scored against ground truth here."""
    cols = _schema_columns(split)
    if not cols:
        return False
    return "Event_Label" in cols or (split == "test" and C.TEST_LABELS_CSV.exists())


def available_splits() -> list[str]:
    """Splits this checkout can both load and evaluate.

    Every page of the GUI needs `Event_Label` on the selected split, so a split
    whose data or labels are absent is not offered rather than offered and
    crashing. A hosted checkout normally gets ["validation"]: the public repo
    ships the validation labels and the test features only.
    """
    return [s for s in SPLITS if has_labels(s)]


def load_split(split: str, impute: bool = True) -> pd.DataFrame:
    """Load one split from the v2 Parquet package, sorted and imputed.

    The test split ships WITHOUT Event_Label; labels for it live in
    `output/private_test_labels.csv`. `load_test` joins them explicitly rather
    than silently producing an unlabelled frame.
    """
    if split == "test":
        return load_test(impute=impute)
    if not _split_parts(split):
        raise FileNotFoundError(
            f"split {split!r} is not in this checkout — no parquet files under "
            f"{C.DATA_V2 / split}. The training split is not published; see "
            f"output_v2/README.md.")
    df = pd.read_parquet(C.DATA_V2 / split)
    df = df.sort_values(["Sequence_ID", "timestamp_s"]).reset_index(drop=True)
    if impute:
        from .features import impute
        df = impute(df)
    return df


def load_test(impute: bool = True) -> pd.DataFrame:
    """Test split, with labels joined only where they exist locally.

    Row-level labels, so the join key must include timestamp_s. Joining on
    Sequence_ID alone cross-joins 1,800 label rows onto every data row.

    The public repo deliberately ships test FEATURES without test labels — the
    claim being made about that split is that nothing was tuned against it, and
    handing out its ground truth would undercut both the claim and the point of
    a holdout. So the join is opportunistic: present locally, absent on a
    public checkout, where `available_splits()` leaves "test" out instead.
    """
    df = pd.read_parquet(C.DATA_V2 / "test")
    df = df.sort_values(["Sequence_ID", "timestamp_s"]).reset_index(drop=True)
    if "Event_Label" not in df.columns and C.TEST_LABELS_CSV.exists():
        lab = pd.read_csv(C.TEST_LABELS_CSV)
        assert {"Sequence_ID", "timestamp_s", "Event_Label"} <= set(lab.columns)
        df = df.merge(lab[["Sequence_ID", "timestamp_s", "Event_Label"]],
                      on=["Sequence_ID", "timestamp_s"], how="left", validate="1:1")
        assert len(df) == 270_000 and df.Event_Label.notna().all()
    if impute:
        from .features import impute
        df = impute(df)
    return df


METADATA_COLUMNS: tuple[str, ...] = (
    "Sequence_ID", "split", "scenario_type", "scenario_family",
    "kick_type", "false_alarm_type", "kick_present", "false_alarm_present",
    "severity_level",
)


def _empty_metadata() -> pd.DataFrame:
    """Correctly-shaped metadata for when there is none, so callers degrade."""
    md = pd.DataFrame({c: pd.Series(dtype="object") for c in METADATA_COLUMNS})
    md["Sequence_ID"] = md["Sequence_ID"].astype("int64")
    return md


def load_metadata() -> pd.DataFrame:
    """Per-sequence scenario description, with `Sequence_ID` as a COLUMN.

    Column, not index, and callers must reach it with `merge(..., on=
    "Sequence_ID")` rather than `join(..., on="Sequence_ID")`. `join` matches
    the left column against the RIGHT FRAME'S INDEX, so joining a RangeIndex
    metadata table paired every sequence with its neighbour's scenario — the
    per-family table came out shifted by one row and nothing complained. Both
    former `join` sites (`KickDetector.per_family` and the GUI) are now merges.

    Test-split rows are absent from the published file by design; see
    `config.METADATA_CSV`.
    """
    if not C.METADATA_CSV.exists():
        return _empty_metadata()
    md = pd.read_csv(C.METADATA_CSV)
    if "sequence_id" in md.columns and "Sequence_ID" not in md.columns:
        md = md.rename(columns={"sequence_id": "Sequence_ID"})
    for col in METADATA_COLUMNS:
        if col not in md.columns:
            md[col] = pd.Series(dtype="object")
    return md


def split_frame(seq_id: int, split: str | None = None,
                cache: dict | None = None) -> pd.DataFrame:
    """One sequence, already imputed, ready for feature building."""
    key = (seq_id, split)
    if cache is not None and key in cache:
        return cache[key]
    targets = [split] if split else available_splits()
    for sp in targets:
        if not _split_parts(sp):
            continue
        d = load_split(sp)
        sub = d[d.Sequence_ID == seq_id]
        if len(sub):
            if cache is not None:
                cache[key] = sub
            return sub
    raise KeyError(f"sequence {seq_id} not found")


def data_fingerprint() -> dict:
    """Cheap provenance: row counts, label distribution and a content hash.

    Only splits present in this checkout are described, so a public copy that
    ships validation and test features (no train, no test labels) still produces
    a fingerprint rather than failing on a missing directory.
    """
    out, frames = {}, {}
    for sp in SPLITS:
        if not _split_parts(sp):
            continue
        d = load_split(sp, impute=False)
        frames[sp] = d
        entry = {"sequences": int(d.Sequence_ID.nunique()), "rows": int(len(d))}
        if "Event_Label" in d.columns:
            entry["label_counts"] = {int(k): int(v)
                                     for k, v in d.Event_Label.value_counts().items()}
        out[sp] = entry
    h = hashlib.sha256()
    for sp, d in frames.items():
        cols = [c for c in ("Sequence_ID", "timestamp_s", "Event_Label") if c in d]
        h.update(sp.encode())
        h.update(d[cols].to_numpy().tobytes())
    out["label_fingerprint_sha256"] = h.hexdigest()
    return out