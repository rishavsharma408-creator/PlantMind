"""Local animated replay of Tennessee Eastman benchmark detections."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from tep_monitor import DATA_DIR, FEATURE_TAGS, diagnose_with_ollama, load_matrix, top_shifted_tags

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


@st.cache_data
def load_calibration_scores() -> np.ndarray:
    return np.loadtxt(REPORTS / "calibration_scores.csv", delimiter=",")


@st.cache_data
def load_training_data() -> np.ndarray:
    return load_matrix(DATA_DIR / "d00.dat", transpose=True)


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
st.caption("The table shows the frozen benchmark baseline. The moving replay below applies the operator tuning controls to one scenario at a time.")

settings = json.loads((ROOT / "config" / "experiment_settings.json").read_text(encoding="utf-8"))
calibration_settings = settings["calibration"]
persistence_settings = settings["persistence"]
try:
    calibration_scores = load_calibration_scores()
except FileNotFoundError:
    st.error("Calibration scores are missing. Rerun the benchmark to create reports/calibration_scores.csv.")
    st.stop()

with st.expander("Operator tuning · replay only", expanded=True):
    tuning_columns = st.columns(4)
    calibration_percentile = tuning_columns[0].slider(
        "Normal calibration percentile",
        min_value=90.0,
        max_value=99.9,
        value=float(calibration_settings["percentile"]),
        step=0.1,
        key="operator_calibration_percentile",
    )
    persistence_window = tuning_columns[1].slider(
        "Persistence window (samples)",
        min_value=2,
        max_value=20,
        value=int(persistence_settings["window_samples"]),
        step=1,
        key="operator_persistence_window",
    )
    required_default = min(int(persistence_settings["required_exceedances"]), persistence_window)
    required_exceedances = tuning_columns[2].slider(
        "Exceedances required",
        min_value=1,
        max_value=persistence_window,
        value=required_default,
        step=1,
        key=f"operator_required_exceedances_{persistence_window}",
    )
    confidence_cutoff = tuning_columns[3].slider(
        "Cause confidence highlight (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key="operator_confidence_cutoff",
    )
    st.caption(
        "All cause hypotheses remain visible, including those below your cutoff. Cause percentages are uncalibrated relative estimates. "
        "Calibration and persistence changes affect the replay; the all-fault table above remains the frozen baseline."
    )
    if st.button("Clear Streamlit cache", key="clear_plantmind_cache"):
        st.cache_data.clear()
        st.session_state.cursor = 0
        st.session_state.playing = False
        st.session_state.plantmind_cache_cleared = True
        st.rerun()
    if st.session_state.pop("plantmind_cache_cleared", False):
        st.success("PlantMind report and data cache cleared.")

tuned_threshold = float(np.percentile(calibration_scores, calibration_percentile))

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
def live_view(
    frame: pd.DataFrame,
    event_info: dict,
    samples_per_tick: int,
    threshold: float,
    percentile: float,
    persistence_window: int,
    required_exceedances: int,
    confidence_cutoff: int,
    baseline_percentile: float,
    baseline_window: int,
    baseline_required: int,
) -> None:
    total = len(frame)
    scores = frame["anomaly_score"].to_numpy(dtype=float)
    raw_exceedances = (scores > threshold).astype(int)
    votes = (
        pd.Series(raw_exceedances)
        .rolling(window=persistence_window, min_periods=persistence_window)
        .sum()
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    persistent_alarm = (votes >= required_exceedances).astype(int)
    replay = frame.copy()
    replay["tuned_votes"] = votes
    replay["tuned_alarm"] = persistent_alarm

    cursor = int(st.session_state.cursor)
    if st.session_state.playing:
        cursor = min(cursor + samples_per_tick, total - 1)
        st.session_state.cursor = cursor
        if cursor >= total - 1:
            st.session_state.playing = False

    current = replay.iloc[cursor]
    alarm = bool(current["tuned_alarm"])
    status_col, score_col, vote_col, progress_col = st.columns([1, 1, 1, 2])
    status_col.metric(
        "Monitor state",
        "ALARM" if alarm else "Normal",
        delta=f"{required_exceedances}-of-{persistence_window} rule" if alarm else None,
    )
    score_col.metric("Anomaly score", f"{float(current['anomaly_score']):.5f}")
    vote_col.metric("Threshold votes", f"{int(current['tuned_votes'])} / {persistence_window}")
    progress_col.progress((cursor + 1) / total, text=f"Sample {cursor + 1:,} / {total:,}")

    left = max(0, cursor - 180)
    visible = replay.iloc[left:cursor + 1]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(visible["sample_index"], visible["anomaly_score"], color="#2374ab", linewidth=1.2, label="Anomaly score")
    ax.axhline(threshold, color="#ed9b40", linestyle="--", label=f"Normal-calibrated p{percentile:g} threshold")
    ax.scatter(
        visible.loc[visible["tuned_alarm"] == 1, "sample_index"],
        visible.loc[visible["tuned_alarm"] == 1, "anomaly_score"],
        color="#d62728", s=22, label=f"{required_exceedances}-of-{persistence_window} alarm", zorder=3,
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

    post_injection_alarms = np.flatnonzero(persistent_alarm[injection_sample:]) + injection_sample
    alarm_sample = int(post_injection_alarms[0]) if len(post_injection_alarms) else None
    if alarm_sample is not None and cursor >= int(alarm_sample):
        st.success(
            f"Fault {fault_id} persistent alarm at evaluation sample {alarm_sample} "
            f"({alarm_sample - injection_sample} samples after injection) using p{percentile:g} and "
            f"{required_exceedances}-of-{persistence_window}."
        )
        using_baseline_detection = (
            np.isclose(percentile, baseline_percentile)
            and persistence_window == baseline_window
            and required_exceedances == baseline_required
        )
        diagnosis_key = (
            fault_id,
            alarm_sample,
            round(percentile, 1),
            persistence_window,
            required_exceedances,
        )
        if using_baseline_detection:
            event_tags = event_info.get("top_shifted_tags", [])
            diagnosis = event_info.get("diagnosis", {})
        else:
            diagnosis = (
                st.session_state.get("tuned_diagnosis")
                if st.session_state.get("tuned_diagnosis_key") == diagnosis_key
                else None
            )
            event_tags = (
                st.session_state.get("tuned_diagnosis_tags", [])
                if diagnosis is not None
                else []
            )
            st.info("Detector settings differ from the frozen baseline. Generate a Qwen diagnosis from this tuned alarm window below.")
            if st.button("Generate Qwen diagnosis for tuned alarm", key="generate_tuned_diagnosis"):
                train = load_training_data()
                tag_start = max(0, alarm_sample - persistence_window + 1)
                tag_rows = replay.iloc[tag_start:alarm_sample + 1][FEATURE_TAGS].to_numpy(dtype=float)
                event_tags = top_shifted_tags({"train": train}, tag_rows)
                diagnosis = diagnose_with_ollama(event_tags, settings)
                st.session_state.tuned_diagnosis_key = diagnosis_key
                st.session_state.tuned_diagnosis = diagnosis
                st.session_state.tuned_diagnosis_tags = event_tags
                st.rerun()

        st.subheader("Largest shifts from the normal baseline")
        if event_tags:
            st.dataframe(pd.DataFrame(event_tags), hide_index=True, width="stretch")
        st.subheader(f"Qwen likely causes and operator checks · {(diagnosis or {}).get('model', 'qwen3:8b')}")
        if diagnosis and diagnosis.get("status") == "ok" and diagnosis.get("result"):
            result = diagnosis["result"]
            for index, cause in enumerate(result.get("likely_causes", []), start=1):
                below_cutoff = int(cause["probability_percent"]) < confidence_cutoff
                confidence_label = str(cause.get("confidence", "low")).capitalize()
                cutoff_label = " · below operator cutoff (still shown)" if below_cutoff else " · meets operator cutoff"
                st.markdown(
                    f"**{index}. {cause['cause']} — {cause['probability_percent']}% relative estimate · "
                    f"{confidence_label} confidence{cutoff_label}**"
                )
                st.write(cause.get("reason", ""))
                st.caption("Supporting tags: " + ", ".join(cause.get("supporting_tags", [])))
                st.markdown("**Operator checks**")
                for check in cause.get("operator_checks", []):
                    st.markdown(f"- {check}")
            st.info(result.get("limits", "These hypotheses are not a verified root cause."))
        else:
            if diagnosis:
                st.info(diagnosis.get("text", "Local diagnosis unavailable."))
            elif not using_baseline_detection:
                st.info("Run Qwen against the current tuned alarm window to see causes and operator checks.")
        if diagnosis and diagnosis.get("prompt"):
            with st.expander("Exact prompt sent to local Qwen"):
                st.code(diagnosis["prompt"], language="text")
        st.caption("Cause percentages are subjective, uncalibrated relative estimates; low-confidence causes remain visible.")
    elif cursor >= NORMAL_EVALUATION_ROWS + FAULT_START:
        st.warning("The benchmark fault has been injected, but the frozen detector has not produced a persistent alarm yet.")
    else:
        st.info("Replaying normal operation. The vertical fault marker appears when the simulated fault is injected.")


if float(metrics["recall"]) < 0.10:
    st.warning(
        f"Under the frozen benchmark baseline, persistent alarms cover only {int(metrics['true_positive'])} of "
        f"{int(metrics['fault_rows'])} injected-fault samples ({float(metrics['recall']):.1%} recall). "
        "The replay controls below can change the alarm behavior."
    )

live_view(
    data,
    event,
    int(step),
    tuned_threshold,
    float(calibration_percentile),
    int(persistence_window),
    int(required_exceedances),
    int(confidence_cutoff),
    float(calibration_settings["percentile"]),
    int(persistence_settings["window_samples"]),
    int(persistence_settings["required_exceedances"]),
)

with st.expander("Fixed benchmark settings"):
    st.json({
        "threshold": THRESHOLD,
        "calibration": "99th percentile of 480 separate normal samples",
        "persistence": "5 of last 8 samples exceed threshold",
        "fault_id": fault_id,
        "fault_description": FAULT_DESCRIPTIONS[fault_id],
    })
