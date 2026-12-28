"""Local animated replay of Tennessee Eastman benchmark detections."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FAULTS = [1, 3, 4, 6]
FAULT_DESCRIPTIONS = {
    1: "A/C feed ratio step, B composition constant",
    3: "D feed temperature step",
    4: "Reactor cooling water inlet temperature step",
    6: "A feed loss",
}
THRESHOLD = 0.013775970914276021
NORMAL_EVALUATION_ROWS = 480
FAULT_START = 160

st.set_page_config(page_title="PlantMind TEP Monitor", layout="wide")
st.title("PlantMind · TEP benchmark monitor")
st.caption("Local replay of simulated Tennessee Eastman benchmark data. No live plant connection.")


@st.cache_data
def load_prediction(fault_id: int) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"fault_{fault_id:02d}_predictions.csv")


@st.cache_data
def load_event(fault_id: int) -> dict:
    path = REPORTS / f"fault_{fault_id:02d}_event.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_metrics(fault_id: int) -> dict:
    return json.loads((REPORTS / f"fault_{fault_id:02d}_metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_summary() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "multi_fault_metrics.csv")


st.subheader("All completed fault scenarios")
summary = load_summary()
summary_view = pd.DataFrame({
    "Fault": summary["fault_id"].map(lambda value: f"Fault {int(value)}"),
    "Scenario": summary["fault_description"],
    "First alarm after injection (samples)": summary["detection_latency_samples"],
    "Fault samples persistently alarmed": summary["true_positive"].astype(int).astype(str) + " / " + summary["fault_rows"].astype(int).astype(str),
    "Persistent recall": summary["recall"].map(lambda value: f"{float(value):.1%}"),
})
st.dataframe(summary_view, hide_index=True, width="stretch")
st.caption("The table summarizes all four completed runs. The moving replay below shows one selected scenario at a time.")

fault_id = st.selectbox(
    "Simulated fault scenario",
    FAULTS,
    format_func=lambda value: f"Fault {value} — {FAULT_DESCRIPTIONS[value]}",
)
try:
    data = load_prediction(fault_id)
    event = load_event(fault_id)
    metrics = load_metrics(fault_id)
except FileNotFoundError:
    st.error("Benchmark outputs are missing. Run `python .\\src\\tep_isolation_forest.py` first.")
    st.stop()

if st.session_state.get("active_fault") != fault_id:
    st.session_state.active_fault = fault_id
    st.session_state.cursor = 0
    st.session_state.playing = False

controls = st.columns([1, 1, 1, 3])
if controls[0].button("▶ Play", width="stretch"):
    st.session_state.playing = True
if controls[1].button("⏸ Pause", width="stretch"):
    st.session_state.playing = False
if controls[2].button("↺ Reset", width="stretch"):
    st.session_state.cursor = 0
    st.session_state.playing = False
step = controls[3].slider("Samples advanced per screen update", min_value=1, max_value=40, value=8, key="playback_step")


@st.fragment(run_every=0.5)
def live_view(frame: pd.DataFrame, event_info: dict, samples_per_tick: int) -> None:
    total = len(frame)
    cursor = int(st.session_state.cursor)
    if st.session_state.playing:
        cursor = min(cursor + samples_per_tick, total - 1)
        st.session_state.cursor = cursor
        if cursor >= total - 1:
            st.session_state.playing = False

    current = frame.iloc[cursor]
    alarm = bool(current["persistent_alarm_5_of_8"])
    status_col, score_col, vote_col, progress_col = st.columns([1, 1, 1, 2])
    status_col.metric("Monitor state", "ALARM" if alarm else "Normal", delta="5-of-8 rule" if alarm else None)
    score_col.metric("Anomaly score", f"{float(current['anomaly_score']):.5f}")
    vote_col.metric("Threshold votes", f"{int(current['votes_last_8'])} / 8")
    progress_col.progress((cursor + 1) / total, text=f"Sample {cursor + 1:,} / {total:,}")

    left = max(0, cursor - 180)
    visible = frame.iloc[left:cursor + 1]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(visible["sample_index"], visible["anomaly_score"], color="#2374ab", linewidth=1.2, label="Anomaly score")
    ax.axhline(THRESHOLD, color="#ed9b40", linestyle="--", label="Frozen 99th-percentile threshold")
    ax.scatter(
        visible.loc[visible["persistent_alarm_5_of_8"] == 1, "sample_index"],
        visible.loc[visible["persistent_alarm_5_of_8"] == 1, "anomaly_score"],
        color="#d62728", s=22, label="Persistent alarm", zorder=3,
    )
    injection_sample = NORMAL_EVALUATION_ROWS + FAULT_START
    if left <= injection_sample <= cursor:
        ax.axvline(injection_sample, color="#343a40", linestyle=":", label="Fault injected")
    ax.set_xlim(left, max(left + 1, cursor))
    ax.set_xlabel("Evaluation sample (TEP sample interval: 3 minutes)")
    ax.set_ylabel("Anomaly score")
    ax.legend(loc="upper left", ncols=3)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)

    alarm_sample = event.get("first_alarm_evaluation_sample")
    if alarm_sample is not None and cursor >= int(alarm_sample):
        st.success(
            f"Fault {fault_id} persistent alarm at evaluation sample {alarm_sample} "
            f"({event['detection_latency_samples']} samples after the injected fault)."
        )
        st.subheader("Largest shifts from the normal baseline")
        tags = event.get("top_shifted_tags", [])
        if tags:
            st.dataframe(pd.DataFrame(tags), hide_index=True, width="stretch")
        diagnosis = event.get("diagnosis", {})
        st.subheader(f"Local Ollama diagnostic · {diagnosis.get('model', 'qwen3:8b')}")
        if diagnosis.get("status") == "ok":
            st.write(diagnosis.get("text", "No text returned."))
        else:
            st.info(diagnosis.get("text", "Local diagnosis unavailable."))
        st.caption("The model receives only the ranked TEP tag shifts. Its explanation is a hypothesis, not a verified root cause.")
    elif cursor >= NORMAL_EVALUATION_ROWS + FAULT_START:
        st.warning("The benchmark fault has been injected, but the frozen detector has not produced a persistent alarm yet.")
    else:
        st.info("Replaying normal operation. The vertical fault marker appears when the simulated fault is injected.")


if float(metrics["recall"]) < 0.10:
    st.warning(
        f"With the frozen settings, persistent alarms cover only {int(metrics['true_positive'])} of "
        f"{int(metrics['fault_rows'])} injected-fault samples ({float(metrics['recall']):.1%} recall). "
        "This scenario produces a brief alarm, not sustained detection."
    )

live_view(data, event, int(step))

with st.expander("Fixed benchmark settings"):
    st.json({
        "threshold": THRESHOLD,
        "calibration": "99th percentile of 480 separate normal samples",
        "persistence": "5 of last 8 samples exceed threshold",
        "fault_id": fault_id,
        "fault_description": FAULT_DESCRIPTIONS[fault_id],
    })


