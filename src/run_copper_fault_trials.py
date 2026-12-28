"""Run zero-shot Qwen diagnosis against all simulator fault injections."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import pandas as pd

from copper_analyzer import analyze_run, fit_normal_monitor
from copper_simulator import CopperLineSimulator, FAULTS


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
NORMAL_BASELINE_ROWS = 600
NORMAL_WARMUP_ROWS = 45
FAULT_ROWS = 24
FAULT_SEVERITY = 0.8


def run_trials(*, open_world: bool = False) -> list[dict]:
    normal_sim = CopperLineSimulator(seed=701)
    for _ in range(NORMAL_BASELINE_ROWS - len(normal_sim.telemetry_rows)):
        normal_sim.step()
    monitor = fit_normal_monitor(normal_sim.telemetry_rows)
    results = []

    for index, fault_id in enumerate(FAULTS):
        definition = FAULTS[fault_id]
        trial_sim = CopperLineSimulator(seed=810 + index)
        for _ in range(NORMAL_WARMUP_ROWS - len(trial_sim.telemetry_rows)):
            trial_sim.step()
        fault_line = 2 if definition["line_specific"] else None
        trial_sim.inject_fault(fault_id, severity=FAULT_SEVERITY, line=fault_line)
        truth = dict(trial_sim.truth_rows[-1])
        for _ in range(FAULT_ROWS):
            trial_sim.step()

        # Only telemetry and native alarms cross into the analyzer. `truth` is
        # retained here by the evaluation harness and compared after inference.
        analysis = analyze_run(
            monitor,
            trial_sim.telemetry_rows,
            trial_sim.alarm_rows,
            call_qwen=True,
            include_catalog=not open_world,
            include_alarms=not open_world,
            require_alarm=True,
        )
        evidence = analysis["evidence"]
        diagnosis = analysis["diagnosis"] or {}
        causes = diagnosis.get("result", {}).get("likely_causes", [])
        predicted = causes[0].get("fault_id") if causes else None
        second = causes[1].get("fault_id") if len(causes) > 1 else None
        detector = evidence["detector"]
        alarm_index = detector.get("first_alarm_index")
        injection_minute = int(truth["start_minute"])
        alarm_minute = (
            int(trial_sim.telemetry_rows[alarm_index]["simulation_minute"])
            if alarm_index is not None else None
        )
        latency = alarm_minute - injection_minute if alarm_minute is not None else None
        result = {
            "truth_fault_id": truth["fault_id"],
            "truth_label": definition["label"],
            "target_equipment": truth["equipment"],
            "target_line": truth["line"],
            "severity": truth["severity"],
            "detector_alarm": bool(detector["alarm"]),
            "detector_isolation_forest_alarm": bool(detector["if_alarm"]),
            "detector_tag_shift_alarm": bool(detector["tag_shift_alarm"]),
            "detector_alarm_minute": alarm_minute,
            "detection_latency_minutes": latency,
            "tag_shift_threshold": detector["tag_shift_threshold"],
            "latest_max_abs_tag_z": detector["latest_score"],
            "qwen_status": diagnosis.get("status"),
            "qwen_mode": "open_world_telemetry_only" if open_world else "closed_set_catalog_and_alarms",
            "qwen_top1_cause_text": causes[0].get("cause") if causes else None,
            "qwen_top1_fault_id": predicted,
            "qwen_top1_correct": None if open_world else predicted == fault_id,
            "qwen_top2_fault_id": second,
            "qwen_top2_contains_truth": None if open_world else fault_id in {predicted, second},
            "qwen_confidence": causes[0].get("confidence") if causes else None,
            "qwen_top1_probability_percent": causes[0].get("probability_percent") if causes else None,
            "top_shifted_tags": [row["tag"] for row in evidence["top_shifted_tags"][:5]],
            "native_alarm_codes": [row["native_code"] for row in evidence["native_alarms"]],
            "qwen_result": diagnosis,
            "detector_evidence": evidence,
        }
        results.append(result)
        print(json.dumps({
            "fault": fault_id,
            "detected": result["detector_alarm"],
            "latency_minutes": latency,
            "qwen_top1": result["qwen_top1_cause_text"] if open_world else predicted,
            "top1_correct": result["qwen_top1_correct"],
            "top2_contains_truth": result["qwen_top2_contains_truth"],
            "qwen_status": result["qwen_status"],
        }), flush=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    suffix = "_open_world" if open_world else ""
    json_path = REPORTS / f"copper_fault_trials{suffix}.json"
    csv_path = REPORTS / f"copper_fault_trials{suffix}.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = pd.DataFrame([{key: value for key, value in row.items() if key not in {"qwen_result", "detector_evidence"}} for row in results])
    summary.to_csv(csv_path, index=False)
    print(f"Saved full prompts and trial evidence to {json_path}")
    print(f"Saved trial summary to {csv_path}")
    return results


def run_normal_controls() -> list[dict]:
    """Ask the same blinded prompt about normal windows to reveal forced guesses."""
    normal_sim = CopperLineSimulator(seed=701)
    for _ in range(NORMAL_BASELINE_ROWS - len(normal_sim.telemetry_rows)):
        normal_sim.step()
    monitor = fit_normal_monitor(normal_sim.telemetry_rows)
    results = []
    for index in range(11):
        control = CopperLineSimulator(seed=950 + index)
        for _ in range(NORMAL_WARMUP_ROWS + FAULT_ROWS - len(control.telemetry_rows)):
            control.step()
        analysis = analyze_run(
            monitor,
            control.telemetry_rows,
            control.alarm_rows,
            call_qwen=True,
            include_catalog=False,
            include_alarms=False,
        )
        evidence = analysis["evidence"]
        diagnosis = analysis["diagnosis"] or {}
        causes = diagnosis.get("result", {}).get("likely_causes", [])
        result = {
            "control_id": f"normal_{index + 1:02d}",
            "detector_alarm": bool(evidence["detector"]["alarm"]),
            "qwen_status": diagnosis.get("status"),
            "qwen_top1_cause_text": causes[0].get("cause") if causes else None,
            "qwen_top1_confidence": causes[0].get("confidence") if causes else None,
            "qwen_top1_probability_percent": causes[0].get("probability_percent") if causes else None,
            "qwen_top2_cause_text": causes[1].get("cause") if len(causes) > 1 else None,
            "top_shifted_tags": [row["tag"] for row in evidence["top_shifted_tags"][:5]],
            "qwen_result": diagnosis,
            "detector_evidence": evidence,
        }
        results.append(result)
        print(json.dumps({
            "control": result["control_id"],
            "detected": result["detector_alarm"],
            "qwen_top1": result["qwen_top1_cause_text"],
            "confidence": result["qwen_top1_confidence"],
        }), flush=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS / "copper_normal_controls_open_world.json"
    csv_path = REPORTS / "copper_normal_controls_open_world.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = pd.DataFrame([
        {key: value for key, value in row.items() if key not in {"qwen_result", "detector_evidence"}}
        for row in results
    ])
    summary.to_csv(csv_path, index=False)
    print(f"Saved normal-control prompts and evidence to {json_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--open-world",
        action="store_true",
        help="Withhold the fault catalog and alarms; prompt Qwen with shifted telemetry only.",
    )
    parser.add_argument(
        "--normal-control",
        action="store_true",
        help="Run the blinded Qwen prompt on 11 normal windows, with no injected faults.",
    )
    arguments = parser.parse_args()
    if arguments.normal_control:
        run_normal_controls()
    else:
        run_trials(open_world=arguments.open_world)
