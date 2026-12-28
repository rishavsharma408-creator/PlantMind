"""Streamlit front end for the local copper-line simulator."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from copper_analyzer import analyze_run, fit_normal_monitor
from copper_simulator import CopperLineSimulator, FAULTS, TAG_UNITS


st.set_page_config(page_title="PlantMind Copper Line Simulator", layout="wide")
st.title("PlantMind · Copper line simulator")
st.caption(
    "Local representative simulation: crusher → three concentrator lines → furnace → electrorefining. "
    "All process values are illustrative and not site operating instructions."
)

if "copper_sim" not in st.session_state:
    st.session_state.copper_sim = CopperLineSimulator(seed=17)
if "copper_sim_running" not in st.session_state:
    st.session_state.copper_sim_running = False
if "copper_analysis" not in st.session_state:
    st.session_state.copper_analysis = None
sim: CopperLineSimulator = st.session_state.copper_sim


@st.cache_resource(show_spinner="Building a normal-only copper process baseline...")
def normal_only_monitor() -> dict:
    baseline = CopperLineSimulator(seed=701)
    for _ in range(599):
        baseline.step()
    return fit_normal_monitor(baseline.telemetry_rows)

with st.sidebar:
    st.subheader("Simulation controls")
    st.session_state.copper_sim_running = st.toggle(
        "Run simulation · 1 simulated minute per second",
        value=st.session_state.copper_sim_running,
        key="copper_run_toggle",
    )
    if st.button("Advance one minute", use_container_width=True):
        sim.step()
    if st.button("Reset simulation", use_container_width=True):
        st.session_state.copper_sim = CopperLineSimulator(seed=17)
        st.session_state.copper_sim_running = False
        st.session_state.copper_analysis = None
        st.rerun()

    st.divider()
    st.subheader("Inject a process fault")
    fault_id = st.selectbox(
        "Fault mode",
        list(FAULTS),
        format_func=lambda key: FAULTS[key]["label"],
    )
    target_line = None
    if FAULTS[fault_id]["line_specific"]:
        target_line = st.selectbox("Concentrator line", [1, 2, 3], format_func=lambda n: f"Line {n}")
    severity = st.slider("Fault severity", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    if st.button("Inject selected fault", type="primary", use_container_width=True):
        try:
            sim.inject_fault(fault_id, severity=severity, line=target_line)
            st.success("Fault injected into simulation.")
        except ValueError as exc:
            st.error(str(exc))
    if st.button("Clear active fault", use_container_width=True):
        sim.clear_fault()

    if sim.active_fault:
        st.warning(
            f"Injected: {FAULTS[sim.active_fault['fault_id']]['label']} · "
            f"{sim.active_fault['equipment']} · severity {sim.active_fault['severity']:.1f}"
        )
    else:
        st.info("No injected fault is active.")


@st.fragment(run_every=1.0)
def live_view() -> None:
    current_sim: CopperLineSimulator = st.session_state.copper_sim
    if st.session_state.get("copper_sim_running", False):
        current_sim.step()

    frame = pd.DataFrame(current_sim.telemetry_rows)
    latest = frame.iloc[-1]
    area_cols = st.columns(4)
    area_cols[0].metric("Crusher feed", f"{latest['CRS.FEED_RATE_TPH']:.1f} t/h")
    area_cols[1].metric("Concentrate", f"{latest['LINE.CONCENTRATE_TPH']:.2f} t/h")
    area_cols[2].metric("Anode copper", f"{latest['LINE.ANODE_COPPER_TPH']:.2f} t/h")
    area_cols[3].metric("Cathode copper", f"{latest['LINE.CATHODE_COPPER_TPH']:.2f} t/h")

    st.markdown("### Process line")
    st.markdown(
        "**Ore → Primary crusher → Transfer belt / surge → "
        "Concentrator lines 1 / 2 / 3 → Furnace / off-gas filter → "
        "Electrorefining cells → Copper cathode**"
    )

    stage_columns = st.columns(4)
    stage_columns[0].markdown("#### Crusher")
    stage_columns[0].write({
        "Primary motor current": f"{latest['CRS.MTR101.CURRENT_PCT']:.1f}%",
        "Bearing temperature": f"{latest['CRS.MTR101.BEARING_TEMP_C']:.1f} °C",
        "Vibration": f"{latest['CRS.MTR101.VIBRATION_MMS']:.2f} mm/s",
        "Lube pressure": f"{latest['CRS.LUBE_PRESSURE_KPA']:.0f} kPa",
    })

    stage_columns[1].markdown("#### Concentrator · 3 lines")
    line_data = []
    for line in range(1, 4):
        line_data.append({
            "line": line,
            "feed t/h": round(float(latest[f"CONC.L{line}.FEEDER_RATE_TPH"]), 2),
            "crusher vib mm/s": round(float(latest[f"CONC.L{line}.CRUSHER_VIBRATION_MMS"]), 2),
            "flotation air %": round(float(latest[f"CONC.L{line}.FLOTATION_AIR_PCT"]), 1),
            "recovery %": round(float(latest[f"CONC.L{line}.RECOVERY_PCT"]), 1),
        })
    stage_columns[1].dataframe(pd.DataFrame(line_data), hide_index=True, width="stretch")

    stage_columns[2].markdown("#### Furnace / filter")
    stage_columns[2].write({
        "Furnace temperature": f"{latest['FUR.TEMPERATURE_C']:.1f} °C",
        "Blower flow": f"{latest['FUR.BLOWER_FLOW_PCT']:.1f}%",
        "Filter differential pressure": f"{latest['FUR.FILTER_DP_KPA']:.2f} kPa",
        "Cooling-water flow": f"{latest['FUR.COOLING_FLOW_M3H']:.1f} m³/h",
    })

    stage_columns[3].markdown("#### Refinery")
    stage_columns[3].write({
        "Rectifier current": f"{latest['REF.RECTIFIER_CURRENT_PCT']:.1f}%",
        "Electrolyte circulation": f"{latest['REF.ELECTROLYTE_FLOW_M3H']:.1f} m³/h",
        "Acid concentration · measured": f"{latest['REF.ACID_CONC_MEASURED_GL']:.1f} g/L",
        "Cathode purity proxy": f"{latest['REF.CATHODE_PURITY_PCT']:.3f}%",
    })

    st.markdown("### Trend")
    selected_tag = st.selectbox(
        "Trend tag",
        ["LINE.CATHODE_COPPER_TPH", "CRS.MTR101.VIBRATION_MMS", "FUR.FILTER_DP_KPA", "REF.ELECTROLYTE_FLOW_M3H"],
        format_func=lambda tag: f"{tag} ({TAG_UNITS[tag]})",
        key="copper_trend_tag",
    )
    chart = frame.tail(240).set_index("simulation_minute")[[selected_tag]]
    st.line_chart(chart, height=240)

    st.markdown("### Plant alarms")
    if current_sim.alarm_rows:
        alarm_frame = pd.DataFrame(current_sim.alarm_rows).tail(20)
        st.dataframe(
            alarm_frame[["timestamp_utc", "area", "source_system", "source_format", "native_code", "severity", "state", "message"]],
            hide_index=True,
            width="stretch",
        )
        with st.expander("Native alarm payloads · source format preserved"):
            for event in current_sim.alarm_rows[-10:]:
                st.markdown(
                    f"**{event['timestamp_utc']} · {event['source_system']} · "
                    f"{event['native_code']} · {event['state']}**"
                )
                st.json(event["native_payload"])
    else:
        st.caption("No simulated alarms have occurred.")

    st.markdown("### Data moat · simulator output")
    st.caption(
        "Telemetry and native alarms are separate from the scenario ground truth. "
        "The simulator exposes no diagnosis or equipment-command interface. A future controller will receive read-only measurements and alarms only."
    )
    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Telemetry only · CSV",
        data=current_sim.telemetry_csv(),
        file_name="copper_telemetry.csv",
        mime="text/csv",
        use_container_width=True,
    )
    alarm_jsonl = "\n".join(json.dumps(event, ensure_ascii=False) for event in current_sim.alarm_rows)
    export_cols[1].download_button(
        "Native alarms · JSONL",
        data=alarm_jsonl.encode("utf-8"),
        file_name="copper_alarms.jsonl",
        mime="application/x-ndjson",
        use_container_width=True,
    )
    truth_json = json.dumps(current_sim.truth_rows, indent=2)
    export_cols[2].download_button(
        "Evaluation truth · simulator operator only",
        data=truth_json.encode("utf-8"),
        file_name="copper_scenario_truth.json",
        mime="application/json",
        use_container_width=True,
    )

    st.markdown("### Read-only analyzer · local Qwen")
    st.caption(
        "The analyzer receives telemetry and native alarms only. It does not receive the injected fault ID, "
        "and it has no equipment-command path. The detector is calibrated on a separate normal-only simulation; "
        "Qwen is zero-shot and not fine-tuned."
    )
    blind_qwen = st.checkbox(
        "Blind Qwen test · omit candidate fault catalog and alarm records",
        value=True,
        key="copper_blind_qwen",
    )
    st.caption(
        "Uncheck for closed-set operator assistance. Candidate names and native alarm codes can reveal the fault label, "
        "so that mode is not evidence of independent fault generalization."
    )
    if st.button("Analyze current telemetry with Qwen", type="primary", key="run_copper_analysis"):
        monitor = normal_only_monitor()
        with st.spinner("Scoring the read-only stream and asking local Qwen..."):
            st.session_state.copper_analysis = analyze_run(
                monitor,
                current_sim.telemetry_rows,
                current_sim.alarm_rows,
                call_qwen=True,
                include_catalog=not blind_qwen,
                include_alarms=not blind_qwen,
                require_alarm=True,
            )
    analysis = st.session_state.get("copper_analysis")
    if analysis:
        detector = analysis["evidence"]["detector"]
        status = "ALARM" if detector["alarm"] else "No persistent alarm"
        result_cols = st.columns(3)
        result_cols[0].metric("Detector", status)
        result_cols[1].metric(
            "Max tag z / p99 threshold",
            f"{detector['latest_score']:.2f} / {detector['tag_shift_threshold']:.2f}",
        )
        result_cols[2].metric("Persistence votes", f"{detector['latest_votes']} / 8")
        st.caption(
            f"Alarm rule: {detector['persistence_rule']} exceedances from Isolation Forest or calibrated per-tag shifts. "
            f"Isolation Forest alarm: {'yes' if detector['if_alarm'] else 'no'}; "
            f"tag-shift alarm: {'yes' if detector['tag_shift_alarm'] else 'no'}."
        )
        if not detector["alarm"]:
            st.info("Qwen was skipped because the anomaly detector has not met its 5-of-8 alarm rule yet.")
        st.caption(
            "Qwen input mode: " + (
                "blind telemetry only; no candidate labels or native alarms"
                if blind_qwen else "candidate catalog and native alarms included"
            )
        )
        diagnosis = analysis.get("diagnosis") or {}
        if diagnosis.get("status") == "ok":
            for index, cause in enumerate(diagnosis["result"].get("likely_causes", []), start=1):
                st.markdown(
                    f"**{index}. {cause['cause']} — {cause['probability_percent']}% relative estimate · "
                    f"{cause['confidence'].capitalize()} confidence · {cause['fault_id']}**"
                )
                st.write(cause.get("reason", ""))
                st.caption(
                    "Supporting tags: " + ", ".join(cause.get("supporting_tags", [])) +
                    " · Alarm codes: " + ", ".join(cause.get("supporting_alarm_codes", []))
                )
                st.markdown("**Operator checks**")
                for check in cause.get("operator_checks", []):
                    st.markdown(f"- {check}")
            st.info(diagnosis["result"].get("limits", "These are unverified hypotheses."))
        elif diagnosis and diagnosis.get("status") == "skipped":
            st.info(diagnosis.get("text", "Qwen was not called because no persistent alarm is active."))
        elif diagnosis:
            st.error(diagnosis.get("text", "Local Qwen diagnosis is unavailable."))
        if diagnosis.get("prompt"):
            with st.expander("Exact prompt sent to local Qwen"):
                st.code(diagnosis["prompt"], language="text")


live_view()
