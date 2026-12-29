"""Streamlit front end for the local copper-line simulator."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from copper_analyzer import analyze_run, describe_tag, equipment_id_for_tag, fit_normal_monitor
from copper_simulator import CopperLineSimulator, FAULTS, TAG_UNITS
from plant_interview import ask_next_question, load_operator_notes, relevant_operator_context, save_operator_note


st.set_page_config(page_title="PlantMind Copper Line Simulator", layout="wide")
st.title("PlantMind · Copper line simulator")
st.caption(
    "A local, interactive model of one copper production line: crusher → three concentrator lines → furnace → electrorefining. "
    "All process values are illustrative and not site operating instructions."
)

if "copper_sim" not in st.session_state:
    st.session_state.copper_sim = CopperLineSimulator(seed=17)
if "copper_sim_running" not in st.session_state:
    st.session_state.copper_sim_running = False
if "copper_analysis" not in st.session_state:
    st.session_state.copper_analysis = None
if "copper_log_id" not in st.session_state:
    st.session_state.copper_log_id = uuid4().hex[:10]
sim: CopperLineSimulator = st.session_state.copper_sim
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Building a normal-only copper process baseline...")
def normal_only_monitor() -> dict:
    baseline = CopperLineSimulator(seed=701)
    for _ in range(599):
        baseline.step()
    return fit_normal_monitor(baseline.telemetry_rows)


def persist_time_series(simulator: CopperLineSimulator) -> Path:
    """Keep the current synthetic operating log locally for this app session."""
    log_path = PROJECT_ROOT / "reports" / "copper_sessions" / f"plantmind_{st.session_state.copper_log_id}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(simulator.telemetry_csv())
    return log_path


def process_diagram(plant_running: bool, fault_area: str | None) -> str:
    """Build a compact, explanatory process-flow graphic for the simulator page."""
    def card(area: str, icon: str, title: str, subtitle: str, body: str) -> str:
        active = fault_area == area
        color = "#b42318" if active else ("#067647" if plant_running else "#667085")
        fill = "#fff1f0" if active else ("#ecfdf3" if plant_running else "#f2f4f7")
        status = "Fault active" if active else ("Operating" if plant_running else "Stopped")
        return (
            f'<article class="pm-card" style="border-color:{color};background:{fill}">'
            f'<div class="pm-card-top"><span class="pm-icon">{icon}</span>'
            f'<span class="pm-state" style="color:{color}">{status}</span></div>'
            f'<h3>{title}</h3><p class="pm-subtitle">{subtitle}</p>{body}</article>'
        )

    concentrator_lines = "".join(
        f'<div class="pm-line"><b>L{line}</b><span>FD-L{line}-201</span><span>CR-L{line}-201</span><span class="pm-mini-arrow">›</span><span>FL-L{line}-301</span></div>'
        for line in range(1, 4)
    )
    cards = [
        card("Crusher", "🪨", "Crusher · CR-101", "Prepare ore for processing", "<p>FD-101 → CR-101 → belt CB-1</p><small>Motor, bearings and lubrication</small>"),
        card("Concentrator", "🫧", "Concentrator · 3 lines", "Recover copper into concentrate", f'<div class="pm-lines">{concentrator_lines}</div>'),
        card("Furnace", "🔥", "Furnace · FR-401", "Convert concentrate to anode copper", "<p>Blower BL-401 · filter BF-402</p><small>Cooling-water pump PU-403</small>"),
        card("Refinery", "⚡", "Electrorefining · TK-501", "Produce high-purity cathode copper", "<p>Rectifier REC-501 → pump PU-501</p><small>Acid sensor AIT-503 · tankhouse cells</small>"),
    ]
    flow = "<span class=\"pm-arrow\" aria-hidden=\"true\">➜</span>".join(cards)
    return f"""
    <style>
      .pm-flow {{ display:flex; align-items:stretch; gap:10px; margin:8px 0 18px; }}
      .pm-card {{ flex:1 1 0; min-width:0; border:2px solid; border-radius:14px; padding:14px; box-shadow:0 2px 8px #10182812; }}
      .pm-card-top {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
      .pm-icon {{ font-size:25px; }} .pm-state {{ font-size:12px; font-weight:700; text-transform:uppercase; }}
      .pm-card h3 {{ font-size:18px; margin:8px 0 2px; }} .pm-subtitle {{ color:#475467; font-size:13px; margin:0 0 10px; }}
      .pm-card p {{ font-size:13px; margin:8px 0; }} .pm-card small {{ color:#667085; }}
      .pm-arrow {{ align-self:center; color:#667085; font-size:25px; font-weight:700; }}
      .pm-lines {{ display:grid; gap:5px; }} .pm-line {{ display:flex; align-items:center; gap:6px; padding:5px 7px; border-radius:7px; background:#ffffffd9; font-size:11px; }}
      .pm-line b {{ color:#175cd3; }} .pm-mini-arrow {{ color:#667085; font-size:18px; line-height:10px; }}
      @media (max-width: 850px) {{ .pm-flow {{ flex-direction:column; }} .pm-arrow {{ transform:rotate(90deg); align-self:center; }} }}
    </style>
    <div class="pm-flow" role="img" aria-label="Copper process flow: crusher, three parallel concentrator lines, furnace and electrorefining refinery">
      {flow}
    </div>
    """

with st.sidebar:
    st.subheader("Simulation controls")
    start_col, stop_col = st.columns(2)
    if start_col.button("▶ Start plant", use_container_width=True, disabled=st.session_state.copper_sim_running):
        st.session_state.copper_sim_running = True
    if stop_col.button("■ Stop plant", use_container_width=True, disabled=not st.session_state.copper_sim_running):
        st.session_state.copper_sim_running = False
    if st.session_state.copper_sim_running:
        st.success("Plant simulation is running · 1 simulated minute per second")
    else:
        st.info("Plant simulation is stopped · manual one-minute steps are available")
    if st.button("Step one minute · manual test", use_container_width=True):
        sim.step()
    if st.button("Reset plant and start a new log", use_container_width=True):
        st.session_state.copper_sim = CopperLineSimulator(seed=17)
        st.session_state.copper_sim_running = False
        st.session_state.copper_analysis = None
        st.session_state.copper_log_id = uuid4().hex[:10]
        st.rerun()

    st.divider()
    st.subheader("Inject a process fault")
    fault_id = st.selectbox(
        "Fault mode",
        list(FAULTS),
        format_func=lambda key: FAULTS[key]["label"],
    )
    st.caption("Injection changes the simulated process on the next minute step. Only one fault can be active at a time.")
    target_line = None
    if FAULTS[fault_id]["line_specific"]:
        target_line = st.selectbox("Concentrator line", [1, 2, 3], format_func=lambda n: f"Line {n}")
    severity = st.slider("Fault severity", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    if st.button("Inject selected fault", type="primary", use_container_width=True, disabled=sim.active_fault is not None):
        try:
            sim.inject_fault(fault_id, severity=severity, line=target_line)
            st.success("Fault injected into simulation.")
        except ValueError as exc:
            st.error(str(exc))
    if st.button("Clear active fault", use_container_width=True, disabled=sim.active_fault is None):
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

    log_path = persist_time_series(current_sim)
    frame = pd.DataFrame(current_sim.telemetry_rows)
    latest = frame.iloc[-1]
    area_cols = st.columns(4)
    area_cols[0].metric("Crusher feed", f"{latest['CRS.FEED_RATE_TPH']:.1f} t/h")
    area_cols[1].metric("Concentrate", f"{latest['LINE.CONCENTRATE_TPH']:.2f} t/h")
    area_cols[2].metric("Anode copper", f"{latest['LINE.ANODE_COPPER_TPH']:.2f} t/h")
    area_cols[3].metric("Cathode copper", f"{latest['LINE.CATHODE_COPPER_TPH']:.2f} t/h")

    st.markdown("### Plant overview")
    fault_area = current_sim.active_fault["area"] if current_sim.active_fault else None
    if st.session_state.get("copper_sim_running", False):
        st.success("PLANT RUNNING · readings are added to the operating log once per simulated minute")
    else:
        st.info("PLANT STOPPED · no automatic readings are being added")
    st.markdown(
        process_diagram(st.session_state.get("copper_sim_running", False), fault_area),
        unsafe_allow_html=True,
    )

    stage_columns = st.columns(4)
    stage_columns[0].markdown("#### Crusher · CR-101")
    stage_columns[0].write({
        "Primary feeder · FD-101": f"{latest['CRS.FEED_RATE_TPH']:.1f} t/h",
        "Transfer belt · CB-1": f"{latest['CRS.TRANSFER_BELT_RATE_TPH']:.1f} t/h",
        "Primary motor current": f"{latest['CRS.MTR101.CURRENT_PCT']:.1f}%",
        "Bearing temperature": f"{latest['CRS.MTR101.BEARING_TEMP_C']:.1f} °C",
        "Vibration": f"{latest['CRS.MTR101.VIBRATION_MMS']:.2f} mm/s",
        "Lube pressure": f"{latest['CRS.LUBE_PRESSURE_KPA']:.0f} kPa",
    })

    stage_columns[1].markdown("#### Concentrator · 3 lines")
    line_data = []
    for line in range(1, 4):
        line_data.append({
            "feed": f"FD-L{line}-201",
            "secondary crusher": f"CR-L{line}-201",
            "flotation cell": f"FL-L{line}-301",
            "feed t/h": round(float(latest[f"CONC.L{line}.FEEDER_RATE_TPH"]), 2),
            "crusher vib mm/s": round(float(latest[f"CONC.L{line}.CRUSHER_VIBRATION_MMS"]), 2),
            "flotation air %": round(float(latest[f"CONC.L{line}.FLOTATION_AIR_PCT"]), 1),
            "recovery %": round(float(latest[f"CONC.L{line}.RECOVERY_PCT"]), 1),
        })
    stage_columns[1].dataframe(pd.DataFrame(line_data), hide_index=True, width="stretch")

    stage_columns[2].markdown("#### Furnace · FR-401")
    stage_columns[2].write({
        "Furnace temperature": f"{latest['FUR.TEMPERATURE_C']:.1f} °C",
        "Blower BL-401 flow": f"{latest['FUR.BLOWER_FLOW_PCT']:.1f}%",
        "Filter BF-402 differential pressure": f"{latest['FUR.FILTER_DP_KPA']:.2f} kPa",
        "Cooling pump PU-403 flow": f"{latest['FUR.COOLING_FLOW_M3H']:.1f} m³/h",
    })

    stage_columns[3].markdown("#### Refinery · TK-501")
    stage_columns[3].write({
        "Rectifier REC-501 current": f"{latest['REF.RECTIFIER_CURRENT_PCT']:.1f}%",
        "Electrolyte pump PU-501 flow": f"{latest['REF.ELECTROLYTE_FLOW_M3H']:.1f} m³/h",
        "Acid sensor AIT-503 · measured": f"{latest['REF.ACID_CONC_MEASURED_GL']:.1f} g/L",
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

    st.markdown("### Operating time-series log")
    st.caption(
        f"{len(frame):,} samples · full log saved locally to "
        f"`{log_path.relative_to(PROJECT_ROOT)}`. Qwen receives a recent trend slice when you ask it to analyze."
    )
    log_columns = [
        "simulation_minute", "timestamp_utc", "CRS.FEED_RATE_TPH", "CRS.MTR101.VIBRATION_MMS",
        "CONC.L1.RECOVERY_PCT", "CONC.L2.RECOVERY_PCT", "CONC.L3.RECOVERY_PCT",
        "FUR.BLOWER_FLOW_PCT", "FUR.FILTER_DP_KPA", "FUR.COOLING_FLOW_M3H",
        "REF.ELECTROLYTE_FLOW_M3H", "LINE.CATHODE_COPPER_TPH",
    ]
    with st.expander("View latest 50 log records"):
        st.dataframe(frame.tail(50)[log_columns], hide_index=True, width="stretch")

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
        "Full time-series log · CSV",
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
        "The analyzer monitors telemetry and native alarms. Qwen gets a rolling 24-sample window for every monitored item, "
        "with operator equipment IDs such as CB-1, plus any operator-reviewed plant notes saved below. "
        "It never receives the injected fault ID and has no equipment-command path. "
        "It receives no candidate fault list or alarm records. "
        "The detector is calibrated on a separate normal-only simulation; "
        "Qwen is zero-shot and not fine-tuned."
    )
    if st.button("Analyze current telemetry with Qwen", type="primary", key="run_copper_analysis"):
        monitor = normal_only_monitor()
        saved_notes = load_operator_notes()
        operator_context = relevant_operator_context(
            saved_notes,
            equipment_ids={equipment_id_for_tag(tag) for tag in TAG_UNITS},
            tag_ids=set(TAG_UNITS),
        )
        with st.spinner("Scoring the read-only stream and asking local Qwen..."):
            st.session_state.copper_analysis = analyze_run(
                monitor,
                current_sim.telemetry_rows,
                current_sim.alarm_rows,
                call_qwen=True,
                include_catalog=False,
                include_alarms=False,
                time_series_only=True,
                operator_context=operator_context,
                require_alarm=True,
            )
    analysis = st.session_state.get("copper_analysis")
    if analysis:
        detector = analysis["evidence"]["detector"]
        evidence = analysis["evidence"]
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
        st.caption(
            f"Qwen trend context: {len(evidence['recent_time_series'])} chronological samples × "
            f"{len(evidence['time_series_tags'])} process tags across {len(frame)} logged samples."
        )
        with st.expander("Largest measured shifts · operator view"):
            st.caption("This view is calculated from telemetry and is not included in Qwen's time-series-only prompt.")
            st.dataframe(
                pd.DataFrame(evidence["top_shifted_tags"])[
                    ["equipment_id", "tag", "description", "direction", "signed_z_score"]
                ],
                hide_index=True,
                width="stretch",
            )
        if not detector["alarm"]:
            st.info("Qwen was skipped because the anomaly detector has not met its 5-of-8 alarm rule yet.")
        st.caption(
            "Qwen input mode: all-tag time series, equipment map, and matching operator-reviewed notes · "
            "no fault catalog, alarms, or simulator truth"
        )
        diagnosis = analysis.get("diagnosis") or {}
        if diagnosis.get("status") == "ok":
            for index, cause in enumerate(diagnosis["result"].get("likely_causes", []), start=1):
                st.markdown(
                    f"**{index}. {cause['cause']} — {cause['probability_percent']}% relative estimate · "
                    f"{cause['confidence'].capitalize()} confidence · {cause.get('fault_id') or 'unclassified'}**"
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


def operator_interview_view() -> None:
    with st.expander("Teach PlantMind about this plant · local Qwen interview", expanded=True):
        st.caption(
            "Answer Qwen in plain language about equipment, tags, normal behavior, process links, known faults, and safe checks. "
            "Saved answers become local plant context for later diagnoses; they do not change model weights. "
            "Reviewed fault cases can later be used for offline adapter training."
        )
        target_options = {"Plant-wide process and equipment": "PLANT"}
        for tag in TAG_UNITS:
            target_options[
                f"{equipment_id_for_tag(tag)} · {tag} · {describe_tag(tag)} ({TAG_UNITS[tag]})"
            ] = tag
        selected_label = st.selectbox("What should the interview cover?", list(target_options), key="plant_interview_subject")
        selected_tag = target_options[selected_label]
        if selected_tag == "PLANT":
            target = {
                "equipment_id": "PLANT",
                "tag_id": "",
                "description": "Plant-wide process flow, equipment relationships, and operating context",
                "unit": "",
            }
        else:
            target = {
                "equipment_id": equipment_id_for_tag(selected_tag),
                "tag_id": selected_tag,
                "description": describe_tag(selected_tag),
                "unit": TAG_UNITS[selected_tag],
            }
        target_key = f"{target['equipment_id']}|{target['tag_id']}"
        if st.session_state.get("plant_interview_target_key") != target_key:
            st.session_state.plant_interview_target_key = target_key
            st.session_state.plant_interview_messages = []
        messages = st.session_state.get("plant_interview_messages", [])
        saved_count = len(load_operator_notes())
        st.caption(f"{saved_count} operator knowledge note(s) are saved locally and can be used in Qwen diagnoses.")

        if not messages:
            if st.button("Start the interview", key="start_plant_interview"):
                try:
                    first_question = ask_next_question(target, [])
                    st.session_state.plant_interview_messages = [
                        {"role": "assistant", "content": first_question}
                    ]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Local Qwen interview unavailable: {exc}")
        else:
            for message in messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
            answer = st.chat_input("Answer in plain language", key="plant_interview_answer")
            if answer and answer.strip():
                messages.append({"role": "user", "content": answer.strip()})
                try:
                    with st.spinner("Qwen is asking the next plant question..."):
                        next_question = ask_next_question(target, messages)
                    messages.append({"role": "assistant", "content": next_question})
                    st.session_state.plant_interview_messages = messages
                    st.rerun()
                except Exception as exc:
                    st.session_state.plant_interview_messages = messages
                    st.error(f"Local Qwen interview unavailable: {exc}")

            if any(message.get("role") == "user" for message in messages):
                if st.button("Save operator answers to the local plant profile", key="save_plant_interview"):
                    try:
                        note = save_operator_note(target, messages)
                        st.success(
                            f"Saved reviewed notes for {note['equipment_id']} locally. "
                            "The next Qwen diagnosis can use these answers."
                        )
                    except Exception as exc:
                        st.error(f"Could not save the operator notes: {exc}")


live_view()
operator_interview_view()
