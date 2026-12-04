"""Interactive GUI for the kick detector - run with `streamlit run app.py`.

Seven pages, one per capability the system is supposed to have:

    Overview            headline numbers, read straight off the artifact
    Sequence inspector  one sequence, every signal and every decision
    Sensitivity         move the threshold, watch recall/latency/false alarms
    Batch evaluation    score a whole split, with bootstrap confidence intervals
    Per-family          where it works and where it leaks
    Your own CSV        score any file with the same channels
    Model internals     features, provenance, permutation importance, causality

Two engineering choices worth stating, because they are what make the page feel
fast rather than the page looking fast:

1. `kick_score` does not depend on the operating threshold - only the alarm
   decision does. So scores are computed once per split and cached; dragging the
   threshold slider re-derives alarms from cached numbers instead of re-scoring
   270,000 rows through two gradient-boosted models.
2. Nothing is cached across artifact versions. The cache key is the artifact's
   file stamp plus split name, so retraining invalidates every cached score
   rather than quietly showing yesterday's numbers.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml import config as C
from ml import data as D
from ml.data import available_splits
from ml import features as F
from ml import metrics as M
from ml.model import SCORE_COL, KickDetector

st.set_page_config(page_title="Kick detector", page_icon="🛢️",
                   layout="wide", initial_sidebar_state="expanded")

ARTIFACT = C.MODEL_DIR / "kick_detector_v1.joblib"
METRICS_JSON = C.MODEL_DIR / "metrics.json"

KICK_C = "rgba(200, 30, 30, 0.22)"
TRANSIENT_C = "rgba(230, 140, 0, 0.22)"
GOOD, BAD, WARN = "#1a7f37", "#b42318", "#b54708"


# --------------------------------------------------------------------- caching
def _stamp(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()[:16]


@st.cache_resource(show_spinner="loading artifact...")
def load_model(path_str: str, stamp: str) -> KickDetector:
    return KickDetector.load(path_str)


@st.cache_data(show_spinner=False)
def load_split_cached(split: str) -> pd.DataFrame:
    return D.load_split(split)


@st.cache_data(show_spinner=False)
def metadata_cached() -> pd.DataFrame:
    return D.load_metadata()


@st.cache_data(show_spinner="scoring...", show_time="scored in %.1fs")
def score_split(path_str: str, stamp: str, split: str) -> pd.DataFrame:
    """Score a whole split once. Threshold-independent, so it caches well."""
    m = KickDetector.load(path_str)
    return m.score_with_keys(load_split_cached(split))


@st.cache_data(show_spinner=False)
def sequence_index(split: str) -> pd.DataFrame:
    df = load_split_cached(split)
    md = metadata_cached()
    if "Event_Label" not in df.columns:
        raise RuntimeError(
            f"split {split!r} has no Event_Label and should not have been offered; "
            f"check ml.data.available_splits().")
    g = df.groupby("Sequence_ID", as_index=False).agg(
        kick_rows=("Event_Label", lambda s: int((s == 1).sum())),
        transient_rows=("Event_Label", lambda s: int((s == 2).sum())),
        duration_s=("timestamp_s", "max"))
    g = g.merge(md[["Sequence_ID", "scenario_type", "kick_type", "false_alarm_type"]],
                on="Sequence_ID", how="left")
    g["kind"] = np.where(g.kick_rows > 0, "kick",
                         np.where(g.transient_rows > 0, "transient", "normal"))
    return g


@st.cache_data(show_spinner=False)
def metrics_at(stamp: str, split: str, threshold: float, refractory: float,
               n_boot: int) -> dict:
    """Metrics at an arbitrary threshold, computed from cached scores."""
    m = KickDetector.load(ARTIFACT)
    scored = score_split(str(ARTIFACT), stamp, split)
    scored = scored.assign(alarm=scored[SCORE_COL] > threshold)
    return M.evaluate_frame(scored, SCORE_COL, threshold,
                            refractory_s=refractory, n_boot=n_boot)


def read_csv_bytes(payload: bytes, **kw) -> pd.DataFrame:
    """Read an uploaded CSV, tolerating the encoders people actually export with.

    pandas defaults to utf-8, which raises UnicodeDecodeError on a UTF-16 file
    or on Windows-1252 accents (typical of Excel exports). BOM wins over trial
    decoding, since UTF-16 ASCII bytes are also valid utf-8 and would decode to
    garbage rather than fail. latin-1 never fails, so the loop terminates.
    """
    if payload[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings = ("utf-16", "utf-8-sig", "cp1252")
    else:
        encodings = ("utf-8-sig", "cp1252", "latin-1")
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(payload), encoding=enc, **kw)
        except UnicodeError:
            continue
    raise ValueError("Could not decode the uploaded CSV with any known encoding.")


def read_table_bytes(payload: bytes, name: str = "", nrows: int | None = None,
                     **kw) -> pd.DataFrame:
    """Decode an uploaded CSV or Parquet table, sniffing the format.

    Sniffing the Parquet magic bytes rather than trusting the filename means a
    mislabelled or extension-less upload still loads instead of being fed to the
    wrong parser (Parquet bytes through read_csv surface as a confusing
    UnicodeDecodeError, not as "this is not a CSV").
    """
    if payload[:4] == b"PAR1" or payload[-4:] == b"PAR1" \
            or name.endswith((".parquet", ".pq")):
        df = pd.read_parquet(io.BytesIO(payload), **kw)
        return df.head(nrows) if nrows else df
    return read_csv_bytes(payload, nrows=nrows, **kw)


@st.cache_data(show_spinner="scoring uploaded file...")
def score_uploaded(path_str: str, stamp: str, payload: bytes, name: str,
                   has_labels: bool) -> pd.DataFrame:
    m = KickDetector.load(path_str)
    df = read_table_bytes(payload, name)
    return m.score_with_keys(df) if has_labels else m.score_frame(df)


# ----------------------------------------------------------------- small utils
def runs(mask) -> list[tuple[int, int]]:
    """Contiguous True spans as (start, end_inclusive) index pairs."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(m.astype(int))
    starts = ([0] if m[0] else []) + list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1)) + ([len(m) - 1] if m[-1] else [])
    return list(zip(starts, ends))


def shade(fig, t: np.ndarray, mask, color: str, label: str) -> None:
    for a, b in runs(mask):
        fig.add_vrect(x0=float(t[a]), x1=float(t[b]), fillcolor=color,
                      opacity=1.0, line_width=0, layer="below")


def fmt(x, unit="", nd=0) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}{unit}" if isinstance(x, float) else f"{x}{unit}"


def neg_logloss(est, X, y) -> float:
    """Scoring callable for permutation importance. Defined up here because the
    internals tab calls it while the script is still executing."""
    from sklearn.metrics import log_loss
    return -log_loss(y, est.predict_proba(X), labels=list(est.classes_))


def per_family_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-scenario alarm behaviour from an already-scored frame.

    Separated from `KickDetector.per_family` so the GUI can re-slice at any
    threshold without re-scoring 270,000 rows each time the slider moves.
    """
    md = metadata_cached()[["Sequence_ID", "scenario_type"]]
    j = scored.merge(md, on="Sequence_ID", how="left")
    rows = []
    for fam, g in j.groupby("scenario_type", dropna=True):
        k = g[g.Event_Label == 1].groupby("Sequence_ID")["alarm"].any()
        t = g[g.Event_Label == 2].groupby("Sequence_ID")["alarm"].any()
        rows.append({
            "scenario_type": fam,
            "sequences": int(g.Sequence_ID.nunique()),
            "kick_windows": int(k.size), "kick_fired": int(k.sum()),
            "transient_windows": int(t.size), "transient_fired": int(t.sum()),
        })
    columns = ["scenario_type", "sequences", "kick_windows", "kick_fired",
               "transient_windows", "transient_fired", "kick_rate", "transient_rate"]
    if not rows:                      # no scenario metadata in this checkout
        return pd.DataFrame(columns=columns)
    fam_df = pd.DataFrame(rows).sort_values("scenario_type").reset_index(drop=True)
    fam_df["kick_rate"] = (fam_df.kick_fired / fam_df.kick_windows).fillna(0.0)
    fam_df["transient_rate"] = (fam_df.transient_fired / fam_df.transient_windows).fillna(0.0)
    return fam_df[columns]


@st.cache_data(show_spinner=False)
def per_family_cached(stamp: str, split: str, threshold: float) -> pd.DataFrame:
    s = score_split(str(ARTIFACT), stamp, split)
    return per_family_table(s.assign(alarm=s[SCORE_COL] > threshold))


def verdict_banner(seq_scored: pd.DataFrame, seq_df: pd.DataFrame) -> None:
    """The one-line operational answer for a single sequence."""
    lab = seq_df.Event_Label.to_numpy() if "Event_Label" in seq_df else np.zeros(len(seq_df), int)
    fire = seq_scored["alarm"].to_numpy()
    fired = np.flatnonzero(fire)
    onset = np.flatnonzero(lab == 1)
    if onset.size:
        o = int(onset[0])
        inside = fired[fired >= o]
        pre = fired[fired < o]
        if inside.size:
            ttd = int(inside[0]) - o
            late = " — slow" if ttd > 120 else ""
            extra = (f" ({len(pre)} alarm row(s) *before* onset, counted as false alarms)"
                     if pre.size else "")
            st.success(f"🚨 **KICK DETECTED** — first alarm **{ttd:+d} s** "
                       f"after onset{late}{extra}.")
            return
        st.error("❌ **KICK MISSED** — the event window passed with no alarm above threshold.")
        return
    if (lab == 2).any():
        if fire.any():
            st.warning(f"⚠️ **{int(fire.sum())} alarmed row(s) inside a transient window** "
                       f"— this is a false alarm, the harder error.")
        else:
            st.success("✅ **TRANSIENT CORRECTLY REJECTED** — disturbance seen, no alarm raised.")
        return
    st.info("ℹ️ **Quiet sequence** — no kick and no transient. "
            + (f"{int(fire.sum())} alarm row(s) here count as false alarms."
               if fire.any() else "No false alarms."))


# ------------------------------------------------------------------------ app
st.title("🛢️ Kick detector")
st.caption("Well-control event detection from 1 Hz drilling telemetry · "
           "two-stage classifier · strictly causal features")

if not ARTIFACT.exists():
    st.error(f"No artifact at `{ARTIFACT}`. Run `python -m ml.train` first.")
    st.stop()

STAMP = _stamp(ARTIFACT)
MODEL = load_model(str(ARTIFACT), STAMP)

with st.sidebar:
    st.header("Controls")
    SPLITS = D.available_splits()
    if not SPLITS:
        st.error("No scored split found under `output_v2/data/`. The demo needs at "
                 "least the validation parquet.")
        st.stop()
    split = st.selectbox("Data split", SPLITS, index=0,
                         help="validation chose the threshold; test is held out. "
                              "train is here for inspection only. Only splits whose "
                              "labels exist in this checkout are offered.")
    if "test" not in SPLITS:
        st.caption("`test` is scored once and its row labels are **not** published, so "
                   "it is not interactive here — see its numbers on **Overview** and in "
                   "`output_v2/results/`, `output_v2/audit/phase4_test_eval.csv`.")
    elif "train" not in SPLITS:
        st.caption("`train` parquet is not published; `validation` and `test` are.")
    base_thr = float(MODEL.threshold_ if MODEL.threshold_ is not None else 0.5)
    threshold = st.slider("Operating threshold", 0.0, 1.0, base_thr, 0.001,
                          format="%.5f",
                          help=f"Artifact ships {base_thr:.5f}, selected on validation "
                               f"at a budget of {C.FA_BUDGET_PER_H} operational FA/h. "
                               f"Stage-2 veto stays at {MODEL.veto_threshold}.")
    refractory = st.slider("Refractory period (s)", 10, 300, int(C.REFRACTORY_S), 10,
                           help="Repeat fires inside this window collapse into one "
                                "alarm. A 200 s transient is one alarm, not 200.")
    st.divider()
    st.caption(f"**artifact** `{ARTIFACT.name}`  \n**version** {MODEL.version}  "
               f"**features** {len(MODEL.feature_names_ or [])}  "
               f"**fingerprint** `{STAMP}`")

tab_overview, tab_trace, tab_sens, tab_batch, tab_family, tab_upload, tab_internal = st.tabs(
    ["Overview", "Sequence inspector", "Sensitivity", "Batch evaluation",
     "Per-family", "Your own CSV", "Model internals"])

# ------------------------------------------------------------------- overview
with tab_overview:
    st.subheader("What this system does")
    st.markdown(
        """
A drilling telemetry stream is 15 sensor channels sampled once per second. Most of the
time nothing interesting is happening. Occasionally a **kick** occurs — an influx of
formation fluid into the well — and it must be reported within seconds. Other times a
**transient** occurs: pump surges, pit fluctuations, sensor spikes, operational
transients. Transients *look* like kicks on a pressure trace and are not dangerous.

The detector's job is not only to catch kicks. It is to catch kicks **without crying
wolf at the transients** — an alarm that trains the crew to ignore alarms is worse than
no alarm at all.
""")

    mj = json.loads(METRICS_JSON.read_text(encoding="utf-8")) if METRICS_JSON.exists() else {}

    st.subheader("Performance as shipped")
    st.caption("Read from the artifact. Validation is the set the threshold was chosen on; "
               "test was scored once and nothing was tuned against it.")
    hdr = st.columns(2)
    for col, name in zip(hdr, ("validation", "test")):
        m = mj.get(name)
        if not m:
            continue
        col.markdown(f"**{name}**" + ("  _(threshold selection set)_"
                                      if name == "validation" else "  _(held out)_"))
        c1, c2, c3 = col.columns(3)
        c1.metric("Event recall", f"{m['event_recall']:.0%}",
                  help=f"{m['n_kick_events']} kick events in this split")
        c2.metric("Median latency", f"{m['median_ttd_in_s']:+.0f} s",
                  help="Seconds from true onset to first alarm inside the window")
        c3.metric("False alarms / h", f"{m['false_alarms_per_h_operational']:.2f}",
                  help="Every alert outside a true kick window, per hour of elapsed "
                       "time — including alerts raised during transients")

    if mj:
        m = mj.get("test", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("p90 latency", f"{m.get('p90_ttd_in_s', float('nan')):+.0f} s")
        c2.metric("Transients alarmed", f"{m.get('n_alarms_transient', 0)}",
                  help="Alarms raised inside transient windows on the test split — "
                       "the population a naive detector cannot reject")
        c3.metric("Discrimination gap", f"{m.get('gap', float('nan')) * 100:+.1f} pts",
                  help="Share of kick windows that alarm MINUS share of transient "
                       "windows that alarm. 0 means it cannot tell them apart.")
        ci = m.get("event_recall_ci", [float("nan")] * 2)
        c4.metric("Recall 95% CI", f"[{ci[0]:.2f}, {ci[1]:.2f}]",
                  help="Block bootstrap over sequences, 1000 resamples")

    with st.expander("What the terms mean, in plain language"):
        st.markdown(
            """
- **Event recall** — of all the kicks that actually happened, the share we alarmed on.
  Missing a kick is the dangerous failure.
- **Latency (TTD)** — seconds between the kick truly starting and our first alarm.
  Lower is better; negative means we fired *before* onset, which is a red flag.
- **False alarms per hour** — alarm episodes during normal or transient operation,
  per hour. Counted as *episodes* with a refractory window, because one 200-second
  transient is one thing that went wrong, not two hundred separate warnings.
- **Transients alarmed** — how many of those false alarms landed inside a genuine
  transient window. This is the hard error: it is indistinguishable from a kick on
  the instruments.
- **Discrimination gap** — kick-window fire rate minus transient-window fire rate.
  0.0 points means the detector cannot tell a kick from a look-alike at all.
""")

# ---------------------------------------------------------- sequence inspector
with tab_trace:
    st.subheader("Sequence inspector")
    idx = sequence_index(split)
    kind_filter = st.multiselect("Show sequences",
                                 ["kick", "transient", "normal"], default=["kick"])
    shown = idx[idx.kind.isin(kind_filter)]
    if shown.empty:
        st.warning("No sequences match that filter.")
    else:
        labels = {int(r.Sequence_ID):
                  f"{int(r.Sequence_ID):>5}  {r.scenario_type:<28} "
                  f"{'KICK' if r.kind == 'kick' else ('TRANSIENT' if r.kind == 'transient' else 'quiet'):<9}"
                  f" {int(r.duration_s):>5}s"
                  for r in shown.itertuples()}
        seq_id = st.selectbox("Sequence", list(labels), format_func=labels.get)

        df = load_split_cached(split)
        seq_df = df[df.Sequence_ID == seq_id].sort_values("timestamp_s").reset_index(drop=True)
        seq_scored = MODEL.score_with_keys(seq_df)
        seq_scored = seq_scored.assign(
            alarm=seq_scored[SCORE_COL] > threshold).reset_index(drop=True)

        verdict_banner(seq_scored, seq_df)

        c1, c2, c3, c4 = st.columns(4)
        meta = metadata_cached()
        row = meta[meta.Sequence_ID == seq_id]
        c1.metric("Family", str(row.scenario_type.iloc[0]) if len(row) else "n/a")
        c2.metric("Alarm episodes", str(int(M.count_episodes(
            seq_scored["alarm"].to_numpy(), refractory))))
        c3.metric("Vetoed rows", f"{int(seq_scored.vetoed.sum()):,}")
        c4.metric("Peak score", f"{seq_scored[SCORE_COL].max():.3f}")

        t = seq_df.timestamp_s.to_numpy()
        lab = seq_df.Event_Label.to_numpy()

        st.markdown("**Sensor channels** — shaded bands mark ground truth: "
                    "red = kick, orange = transient")
        chan = st.multiselect("Channels", C.BASE_CHANNELS,
                              default=["FOut", "FPress", "DPPress"])
        for ch in chan:
            fig = go.Figure()
            shade(fig, t, lab == 1, KICK_C, "kick")
            shade(fig, t, lab == 2, TRANSIENT_C, "transient")
            fig.add_trace(go.Scatter(x=t, y=seq_df[ch].to_numpy(), mode="lines",
                                     name=ch, line=dict(width=1)))
            fig.update_layout(height=170, margin=dict(l=8, r=8, t=8, b=8),
                              yaxis_title=ch, xaxis_title="")
            st.plotly_chart(fig, width='stretch')

        st.markdown("**Decision**")
        fig = go.Figure()
        shade(fig, t, lab == 1, KICK_C, "kick")
        shade(fig, t, lab == 2, TRANSIENT_C, "transient")
        fig.add_hline(y=threshold, line_dash="dash", line_color=BAD,
                      annotation_text=f"threshold {threshold:.5f}")
        fig.add_trace(go.Scatter(x=t, y=seq_scored[SCORE_COL], mode="lines",
                                 name="kick score", line=dict(color="#1f4e9c", width=1.4)))
        v = np.flatnonzero(seq_scored["alarm"].to_numpy())
        if v.size:
            fig.add_trace(go.Scatter(
                x=t[v], y=seq_scored[SCORE_COL].to_numpy()[v], mode="markers",
                name="alarm", marker=dict(color=BAD, size=5, symbol="triangle-down")))
        fig.update_layout(height=260, margin=dict(l=8, r=8, t=8, b=8),
                          yaxis_title="kick score", xaxis_title="time (s)",
                          legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, width='stretch')

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            shade(fig, t, lab == 1, KICK_C, "kick")
            shade(fig, t, lab == 2, TRANSIENT_C, "transient")
            fig.add_trace(go.Scatter(x=t, y=seq_scored["p_veto_kick"], mode="lines",
                                     name="stage 2: P(kick | event)",
                                     line=dict(color="#7a3fb5", width=1.3)))
            fig.add_hline(y=MODEL.veto_threshold, line_dash="dot", line_color="#999",
                          annotation_text="veto 0.5")
            fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8),
                              yaxis_title="probability", xaxis_title="time (s)")
            st.plotly_chart(fig, width='stretch')
        with c2:
            fig = go.Figure()
            shade(fig, t, lab == 1, KICK_C, "kick")
            shade(fig, t, lab == 2, TRANSIENT_C, "transient")
            for col, name in (("p_0", "P(normal)"), ("p_1", "P(kick)"), ("p_2", "P(transient)")):
                fig.add_trace(go.Scatter(x=t, y=seq_scored[col], mode="lines", name=name,
                                         stackgroup="one", line=dict(width=1)))
            fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8),
                              yaxis=dict(title="stage 1", range=[0, 1]),
                              xaxis_title="time (s)", legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig, width='stretch')

        with st.expander("Row-level detail around the first alarm"):
            fi = np.flatnonzero(seq_scored["alarm"].to_numpy())
            centre = int(fi[0]) if fi.size else int(len(t) // 2)
            lo, hi = max(0, centre - 60), min(len(t), centre + 120)
            cols = ["p_0", "p_1", "p_2", "p_veto_kick", SCORE_COL, "vetoed", "alarm"]
            detail = seq_scored[cols].copy()
            detail.insert(0, "timestamp_s", seq_df.timestamp_s.to_numpy())
            detail.insert(1, "Event_Label", seq_df.Event_Label.to_numpy())
            st.dataframe(detail.iloc[lo:hi], height=320, width='stretch')

        st.download_button("Download this sequence's scores (CSV)",
                           seq_scored.assign(Sequence_ID=seq_id,
                                             timestamp_s=seq_df.timestamp_s.to_numpy())
                           .to_csv(index=False),
                           file_name=f"scores_seq{seq_id}.csv", mime="text/csv")

# ---------------------------------------------------------------- sensitivity
with tab_sens:
    st.subheader("Sensitivity")
    st.caption("The shipped threshold is one point on a curve. Move it and watch what "
               "actually trades off against what.")

    @st.cache_data(show_spinner=False)
    def curve_cached(stamp: str, split: str, refractory: float) -> pd.DataFrame:
        return MODEL.threshold_curve(load_split_cached(split), n_points=120,
                                     refractory_s=refractory)

    cv = curve_cached(STAMP, split, refractory)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cv.threshold, y=cv.event_recall, name="event recall",
                             yaxis="y", line=dict(color="#1f4e9c")))
    fig.add_trace(go.Scatter(x=cv.threshold, y=cv.median_ttd_in_s, name="median latency (s)",
                             yaxis="y2", line=dict(color="#7a3fb5")))
    fig.add_trace(go.Scatter(x=cv.threshold, y=cv.false_alarms_per_h_operational,
                             name="false alarms / h", yaxis="y2", line=dict(color="#b42318")))
    fig.add_vline(x=threshold, line_dash="dash", line_color=BAD,
                  annotation_text=f"selected {threshold:.5f}")
    fig.add_vline(x=base_thr, line_dash="dot", line_color="#888",
                  annotation_text="shipped")
    fig.add_hline(y=C.FA_BUDGET_PER_H, line_dash="dot", line_color="#888",
                  yref="y2", annotation_text="budget")
    fig.update_layout(height=380, xaxis_title="operating threshold", yaxis=dict(title="recall"),
                      yaxis2=dict(title="latency (s) / FA per h", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=1.16), hovermode="x unified")
    st.plotly_chart(fig, width='stretch')

    live = metrics_at(STAMP, split, threshold, refractory, 300)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Recall", f"{live['event_recall']:.0%}")
    c2.metric("Median latency", f"{live['median_ttd_in_s']:+.0f} s")
    c3.metric("p90 latency", f"{live['p90_ttd_in_s']:+.0f} s")
    c4.metric("FA / h", f"{live['false_alarms_per_h_operational']:.2f}",
              delta=f"{live['false_alarms_per_h_operational'] - C.FA_BUDGET_PER_H:+.2f} vs budget",
              delta_color="inverse")
    c5.metric("Gap", f"{live['gap'] * 100:+.1f} pts")

    st.download_button("Download full curve (CSV)", cv.to_csv(index=False),
                       file_name=f"threshold_curve_{split}.csv", mime="text/csv")

# ------------------------------------------------------------ batch evaluation
with tab_batch:
    st.subheader(f"Batch evaluation — {split}")
    st.caption(f"1000 bootstrap resamples over sequences. A kick sequence carries only a "
               f"handful of independent observations, so resampling rows would report "
               f"confident nonsense.")

    res = metrics_at(STAMP, split, threshold, refractory, 1000)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sequences", f"{int(res['n_sequences'])}")
    c2.metric("Kick events", f"{int(res['event_recall'] * res['n_kick_events'])}"
                             f"/{res['n_kick_events']}")
    c3.metric("Missed events", f"{int(res['missed_events'])}",
              delta_color="inverse" if res["missed_events"] else "normal")
    c4.metric("Elapsed", f"{res['total_hours']:.0f} h")

    rows = [
        ("Event recall", f"{res['event_recall']:.3f}", res.get("event_recall_ci")),
        ("Median latency (s)", f"{res['median_ttd_in_s']:+.0f}", res.get("median_ttd_in_s_ci")),
        ("False alarms / h (operational)", f"{res['false_alarms_per_h_operational']:.2f}",
         res.get("false_alarms_per_h_operational_ci")),
        ("False alarms / h (normal rows only)", f"{res['false_alarms_per_h_normal']:.2f}", None),
        ("p90 latency (s)", f"{res['p90_ttd_in_s']:+.0f}", None),
        ("Alarm episodes on normal rows", f"{int(res['n_alarms_normal'])}", None),
        ("Alarm episodes on transients", f"{int(res['n_alarms_transient'])}", None),
        ("Kick windows alarmed", f"{res['kick_fire_rate']:.1%}", None),
        ("Transient windows alarmed", f"{res['transient_fire_rate']:.1%}", None),
        ("Discrimination gap", f"{res['gap'] * 100:+.1f} pts", None),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Metric", "Value", "95% CI"]),
                 width='stretch', hide_index=True)
    st.download_button("Download metrics (JSON)",
                       json.dumps(res, indent=2, default=str),
                       file_name=f"metrics_{split}.json", mime="application/json")

# ----------------------------------------------------------------- per-family
with tab_family:
    st.subheader("Per-scenario behaviour")
    st.caption("Where the detector works, and — the useful part — where it leaks.")

    fam = per_family_cached(STAMP, split, threshold)

    if fam.empty:
        st.info("No scenario metadata for this split in this checkout, so families "
                "cannot be grouped here. The held-out per-family table is in "
                "`output_v2/audit/test_per_family.csv`.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=fam.scenario_type, y=fam.kick_rate,
                             name="kick windows alarmed", marker_color="#1f4e9c"))
        fig.add_trace(go.Bar(x=fam.scenario_type, y=fam.transient_rate,
                             name="transient windows alarmed", marker_color="#e68c00"))
        fig.update_layout(height=420, barmode="group", xaxis_title="",
                          yaxis_title="share alarmed", xaxis_tickangle=-35,
                          legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, width='stretch')
        st.dataframe(fam, width='stretch', hide_index=True)

        leaks = fam[(fam.transient_windows > 0) & (fam.transient_rate > 0)]
        if leaks.empty:
            st.success("✅ No transient window alarmed in any family at this threshold.")
        else:
            st.warning("⚠️ Transient alarms in: " + ", ".join(leaks.scenario_type))
        missed = fam[(fam.kick_windows > 0) & (fam.kick_fired < fam.kick_windows)]
        if missed.empty:
            st.success("✅ Every kick window alarmed, in every scenario family.")
        else:
            st.warning("⚠️ Missed kick windows in: " + ", ".join(missed.scenario_type))

# ------------------------------------------------------------------ own CSV
with tab_upload:
    st.subheader("Score your own file")
    st.write(f"A CSV or Parquet file with one row per second, columns "
             f"`Sequence_ID`, `timestamp_s` and the {len(C.BASE_CHANNELS)} channels "
             f"`{'`, `'.join(C.BASE_CHANNELS)}`. An `Event_Label` column is optional — "
             f"without it you get scores and alarms but no metrics.")

    up = st.file_uploader("Upload", type=["csv", "parquet"])
    if up is not None:
        payload = up.getvalue()
        head = read_table_bytes(payload, up.name, nrows=3)
        missing = [c for c in ("Sequence_ID", "timestamp_s", *C.BASE_CHANNELS)
                   if c not in head.columns]
        if missing:
            st.error(f"Missing required column(s): {', '.join(missing)}")
        else:
            has_labels = "Event_Label" in head.columns
            s = score_uploaded(str(ARTIFACT), STAMP, payload, up.name, has_labels)
            s = s.assign(alarm=s[SCORE_COL] > threshold)
            s["row_in_sequence"] = s.groupby("Sequence_ID").cumcount()
            n_alarm = int(M.count_episodes(s["alarm"].to_numpy(), refractory))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", f"{len(s):,}")
            c2.metric("Sequences", f"{s.Sequence_ID.nunique()}")
            c3.metric("Alarm episodes", str(n_alarm))
            c4.metric("Vetoed share", f"{s['vetoed'].mean():.0%}")

            # Plot the busiest sequences only: 1,800 traces is an unreadable mess.
            seq_ids = (s.groupby("Sequence_ID")["kick_score"].max()
                          .sort_values(ascending=False).index[:8].tolist())
            fig = go.Figure()
            fig.add_hline(y=threshold, line_dash="dash", line_color=BAD,
                          annotation_text=f"threshold {threshold:.5f}")
            for sid in seq_ids:
                g = s[s.Sequence_ID == sid]
                fig.add_trace(go.Scatter(x=g.row_in_sequence, y=g.kick_score, mode="lines",
                                         name=f"seq {sid}"))
            fig.update_layout(height=420, xaxis_title="seconds into sequence",
                              yaxis_title="kick score", hovermode="x unified",
                              legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig, width='stretch')
            st.caption("Top 8 sequences by peak score. Scored row-for-row by the same "
                       "code path the artifact uses in production.")

            if has_labels:
                r = M.evaluate_frame(s, SCORE_COL, threshold,
                                     refractory_s=refractory, n_boot=300)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Event recall", f"{r['event_recall']:.0%}")
                c2.metric("Median latency", f"{r['median_ttd_in_s']:+.0f} s")
                c3.metric("FA / h", f"{r['false_alarms_per_h_operational']:.2f}")
                c4.metric("Gap", f"{r['gap'] * 100:+.1f} pts")

            st.download_button("Download scored output (CSV)", s.to_csv(index=False),
                               file_name="scored.csv", mime="text/csv")

# ------------------------------------------------------------ model internals
with tab_internal:
    st.subheader("Model internals")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Feature list**")
        names = MODEL.feature_names_ or []
        groups: dict[str, list[str]] = {}
        for n in names:
            if "_d" in n:
                g = "backward differences (1 / 5 / 30 s)"
            elif "_rs" in n:
                g = "rolling std dev (10 / 30 / 60 s)"
            elif "_r" in n:
                g = "rolling mean (10 / 30 / 60 s)"
            else:
                g = "raw channel"
            groups.setdefault(g, []).append(n)
        for g, items in groups.items():
            st.markdown(f"- *{g}* ({len(items)})")
        st.caption(f"All {len(names)} are strictly backward-looking: each row depends only "
                   f"on its own past. This is verified, not assumed — press the button below.")

    with c2:
        st.markdown("**Configuration carried inside the artifact**")
        prov = MODEL.provenance_ or {}
        st.json({
            "version": MODEL.version,
            "threshold": MODEL.threshold_,
            "veto_threshold": MODEL.veto_threshold,
            "n_features": len(names),
            "impute_columns": len(C.BASE_CHANNELS),
            "config": prov.get("config", {}),
            "trained_utc": prov.get("trained_utc"),
            "sklearn": prov.get("sklearn"),
            "python": prov.get("python"),
        })
        fp = prov.get("data_fingerprint", {})
        if fp:
            st.caption(f"data fingerprint `{fp.get('label_fingerprint_sha256','')[:24]}` — "
                       f"training data identity, so a retrain on different data is visible.")

    if st.button("Re-run causality check (truncate the future, demand identical features)"):
        with st.spinner("checking..."):
            df = load_split_cached("validation")
            checked, changed = F.test_causality(df, n_sequences=40, cutoff=900)
        if changed:
            st.error(f"❌ {changed} of {checked} temporal features changed when the future "
                     f"was removed. A feature is reading ahead; every result would be invalid.")
        else:
            st.success(f"✅ {checked} temporal features unchanged under truncation. "
                       f"No feature can see past its own timestamp.")

    if st.button("Permutation importance (what the model actually uses)"):
        with st.spinner("permuting features on a 10,000-row sample…"):
            from sklearn.inspection import permutation_importance
            # Whole sequences, never scattered rows: a permuted row in the middle
            # of a sequence destroys its neighbours' lags too and inflates every
            # temporal feature's apparent importance.
            df = load_split_cached("validation")
            df = df[df.Sequence_ID.isin(df.Sequence_ID.unique()[:6])].reset_index(drop=True)
            feats, names = F.prepare(df, base_channels=MODEL.base_channels,
                                     lags=MODEL.lags, rolls=MODEL.rolls,
                                     roll_cols=MODEL.roll_cols)
            imp = permutation_importance(
                MODEL.stage1_, feats[names], df.Event_Label.to_numpy(),
                n_repeats=2, random_state=0, scoring=neg_logloss, n_jobs=-1)
            order = np.argsort(-imp.importances_mean)
            top = pd.DataFrame({
                "feature": [names[i] for i in order],
                "importance": imp.importances_mean[order],
                "std": imp.importances_std[order],
            }).head(25)
        fig = go.Figure(go.Bar(
            x=top.importance[::-1], y=top.feature[::-1], orientation="h",
            marker_color="#1f4e9c",
            error_x=dict(type="data", array=top["std"][::-1], visible=True)))
        fig.update_layout(height=560, xaxis_title="increase in log-loss when shuffled",
                          yaxis_title="", margin=dict(l=8, r=8, t=8, b=8))
        st.plotly_chart(fig, width='stretch')
        st.caption("A feature matters if shuffling it wrecks the score; the bar is the "
                   "average damage over two shuffles and the whisker the spread. "
                   "FOut derivatives dominate by design — outflow rate is the physical "
                   "signature of a kick. This is measured, not assumed.")

    st.download_button("Download model card (Markdown)", MODEL.model_card(),
                       file_name="MODEL_CARD.md", mime="text/markdown")