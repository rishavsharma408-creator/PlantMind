"""Read-only normal monitoring and zero-shot copper-fault diagnosis."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from copper_simulator import FAULTS, TAG_UNITS


DEFAULT_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_PERCENTILE = 99.0
DEFAULT_WINDOW = 8
DEFAULT_REQUIRED = 5


_TAG_DESCRIPTIONS = {
    "CRS.FEED_RATE_TPH": "primary-crusher ore feed rate",
    "CRS.TRANSFER_BELT_RATE_TPH": "crusher transfer-belt rate",
    "CRS.MTR101.CURRENT_PCT": "primary-crusher motor current",
    "CRS.MTR101.BEARING_TEMP_C": "primary-crusher drive-end bearing temperature",
    "CRS.MTR101.VIBRATION_MMS": "primary-crusher vibration",
    "CRS.LUBE_PRESSURE_KPA": "primary-crusher lubrication pressure",
    "CRS.DISCHARGE_SIZE_MM": "primary-crusher discharge size proxy",
    "FUR.CONCENTRATE_FEED_TPH": "furnace concentrate feed rate",
    "FUR.TEMPERATURE_C": "furnace temperature",
    "FUR.BLOWER_FLOW_PCT": "furnace process-air blower flow",
    "FUR.BLOWER_CURRENT_PCT": "furnace blower motor current",
    "FUR.FILTER_DP_KPA": "furnace off-gas filter differential pressure",
    "FUR.OFFGAS_DRAFT_PCT": "furnace off-gas draft proxy",
    "FUR.COOLING_FLOW_M3H": "furnace cooling-water flow",
    "FUR.COOLING_RETURN_TEMP_C": "furnace cooling-water return temperature",
    "FUR.ANODE_COPPER_TPH": "furnace-area anode-copper production proxy",
    "REF.RECTIFIER_CURRENT_PCT": "refinery rectifier current",
    "REF.RECTIFIER_IMBALANCE_PCT": "rectifier current imbalance",
    "REF.ELECTROLYTE_FLOW_M3H": "electrolyte circulation flow",
    "REF.ACID_CONC_MEASURED_GL": "measured electrolyte acid concentration",
    "REF.CELL_TEMP_C": "electrorefining cell temperature",
    "REF.ACID_MIST_FAN_CURRENT_PCT": "acid-mist extraction fan current",
    "REF.CATHODE_RATE_TPH": "refinery cathode production rate",
    "REF.CATHODE_PURITY_PCT": "cathode purity proxy",
    "LINE.ORE_FEED_TPH": "whole-line ore feed rate",
    "LINE.CONCENTRATE_TPH": "combined concentrate production rate",
    "LINE.ANODE_COPPER_TPH": "anode-copper rate to refinery",
    "LINE.CATHODE_COPPER_TPH": "finished cathode production rate",
}
_LINE_DESCRIPTIONS = {
    "FEEDER_RATE_TPH": "feeder rate",
    "CRUSHER_CURRENT_PCT": "secondary-crusher motor current",
    "CRUSHER_VIBRATION_MMS": "secondary-crusher vibration",
    "PRODUCT_SIZE_MM": "secondary-crusher product-size proxy",
    "SLURRY_FLOW_M3H": "flotation-feed slurry flow",
    "FLOTATION_AIR_PCT": "flotation air supply",
    "REAGENT_FEED_PCT": "flotation reagent feed",
    "CELL_LEVEL_PCT": "flotation cell level",
    "RECOVERY_PCT": "copper recovery proxy",
    "CONCENTRATE_GRADE_PCT": "concentrate copper-grade proxy",
    "TAILINGS_CU_PCT": "tailings copper-loss proxy",
    "CONCENTRATE_RATE_TPH": "line concentrate production rate",
}
TIME_SERIES_POINTS = 24


def describe_tag(tag: str) -> str:
    if tag in _TAG_DESCRIPTIONS:
        return _TAG_DESCRIPTIONS[tag]
    if tag.startswith("CONC.L"):
        prefix, suffix = tag.split(".", 2)[1:]
        return f"concentrator {prefix} {_LINE_DESCRIPTIONS.get(suffix, suffix.lower().replace('_', ' '))}"
    return tag.replace("_", " ").lower()


def equipment_id_for_tag(tag: str) -> str:
    """Return the operator-facing equipment ID that owns a telemetry tag."""
    if tag == "CRS.TRANSFER_BELT_RATE_TPH":
        return "CB-1"
    if tag == "CRS.FEED_RATE_TPH":
        return "FD-101"
    if tag.startswith("CRS.MTR101.") or tag == "CRS.DISCHARGE_SIZE_MM":
        return "CR-101"
    if tag == "CRS.LUBE_PRESSURE_KPA":
        return "CR-101-LUBE"
    if tag.startswith("CONC.L"):
        _, line_id, point = tag.split(".", 2)
        line = line_id[1:]
        if point == "FEEDER_RATE_TPH":
            return f"FD-L{line}-201"
        if point in {"CRUSHER_CURRENT_PCT", "CRUSHER_VIBRATION_MMS", "PRODUCT_SIZE_MM"}:
            return f"CR-L{line}-201"
        if point == "SLURRY_FLOW_M3H":
            return f"SL-L{line}-301"
        if point == "REAGENT_FEED_PCT":
            return f"RP-L{line}-301"
        if point == "FLOTATION_AIR_PCT":
            return f"AIR-L{line}-301"
        return f"FL-L{line}-301"
    if tag == "FUR.CONCENTRATE_FEED_TPH":
        return "FD-401"
    if tag in {"FUR.BLOWER_FLOW_PCT", "FUR.BLOWER_CURRENT_PCT"}:
        return "BL-401"
    if tag in {"FUR.FILTER_DP_KPA", "FUR.OFFGAS_DRAFT_PCT"}:
        return "BF-402"
    if tag in {"FUR.COOLING_FLOW_M3H", "FUR.COOLING_RETURN_TEMP_C"}:
        return "PU-403"
    if tag.startswith("FUR."):
        return "FR-401"
    if tag.startswith("REF.RECTIFIER_"):
        return "REC-501"
    if tag == "REF.ELECTROLYTE_FLOW_M3H":
        return "PU-501"
    if tag == "REF.ACID_CONC_MEASURED_GL":
        return "AIT-503"
    if tag == "REF.ACID_MIST_FAN_CURRENT_PCT":
        return "FN-502"
    if tag == "REF.CATHODE_PURITY_PCT":
        return "LAB-501"
    if tag.startswith("REF."):
        return "TK-501"
    if tag.startswith("LINE."):
        return "LINE-001"
    return "UNMAPPED"


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        raise ValueError("No telemetry rows were supplied to the analyzer.")
    frame = pd.DataFrame(rows)
    if "simulation_minute" not in frame:
        raise ValueError("Telemetry is missing simulation_minute.")
    features = [tag for tag in TAG_UNITS if tag in frame.columns]
    if not features:
        raise ValueError("Telemetry contains no recognized copper process tags.")
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Telemetry contains missing or non-finite process values.")
    frame[features] = numeric
    return frame


def fit_normal_monitor(
    normal_rows: list[dict[str, Any]],
    *,
    training_rows: int = 400,
    calibration_rows: int = 200,
    percentile: float = DEFAULT_PERCENTILE,
) -> dict[str, Any]:
    """Fit an Isolation Forest on normal-only data and calibrate its threshold."""
    frame = _frame(normal_rows)
    needed = int(training_rows) + int(calibration_rows)
    if len(frame) < needed:
        raise ValueError(f"Need at least {needed} known-normal rows; received {len(frame)}.")
    features = [tag for tag in TAG_UNITS if tag in frame.columns]
    train = frame.iloc[:training_rows][features].to_numpy(dtype=float)
    calibration = frame.iloc[training_rows:needed][features].to_numpy(dtype=float)
    scaler = StandardScaler().fit(train)
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    ).fit(scaler.transform(train))
    calibration_scores = -model.decision_function(scaler.transform(calibration))
    threshold = float(np.percentile(calibration_scores, percentile))
    standard_deviation = np.std(train, axis=0, ddof=1)
    standard_deviation = np.maximum(standard_deviation, 1e-8)
    calibration_max_abs_z = np.max(
        np.abs((calibration - np.mean(train, axis=0)) / standard_deviation),
        axis=1,
    )
    tag_shift_threshold = float(np.percentile(calibration_max_abs_z, percentile))
    return {
        "model": model,
        "scaler": scaler,
        "features": features,
        "normal_mean": np.mean(train, axis=0),
        "normal_std": standard_deviation,
        "threshold": threshold,
        "tag_shift_threshold": tag_shift_threshold,
        "percentile": float(percentile),
        "calibration_scores": calibration_scores,
        "calibration_max_abs_z": calibration_max_abs_z,
        "training_rows": int(training_rows),
        "calibration_rows": int(calibration_rows),
        "reference_rows": frame.iloc[:min(TIME_SERIES_POINTS, training_rows)][
            ["simulation_minute", *features]
        ].to_dict(orient="records"),
    }


def score_telemetry(
    monitor: dict[str, Any],
    telemetry_rows: list[dict[str, Any]],
    *,
    window: int = DEFAULT_WINDOW,
    required: int = DEFAULT_REQUIRED,
) -> dict[str, Any]:
    """Score a telemetry-only stream and apply the configured persistence rule."""
    frame = _frame(telemetry_rows)
    features = monitor["features"]
    absent = [tag for tag in features if tag not in frame]
    if absent:
        raise ValueError(f"Telemetry is missing monitor features: {absent[:4]}")
    values = frame[features].to_numpy(dtype=float)
    scores = -monitor["model"].decision_function(monitor["scaler"].transform(values))
    max_abs_z = np.max(
        np.abs((values - monitor["normal_mean"]) / monitor["normal_std"]),
        axis=1,
    )
    if_raw = scores > float(monitor["threshold"])
    tag_raw = max_abs_z > float(monitor["tag_shift_threshold"])
    combined_raw = if_raw | tag_raw
    if_votes = np.zeros(len(combined_raw), dtype=int)
    tag_votes = np.zeros(len(combined_raw), dtype=int)
    combined_votes = np.zeros(len(combined_raw), dtype=int)
    for index in range(len(combined_raw)):
        if index + 1 >= window:
            bounds = slice(index - window + 1, index + 1)
            if_votes[index] = int(np.sum(if_raw[bounds]))
            tag_votes[index] = int(np.sum(tag_raw[bounds]))
            combined_votes[index] = int(np.sum(combined_raw[bounds]))
    if_alarm = if_votes >= required
    tag_alarm = tag_votes >= required
    persistent = combined_votes >= required
    alarm_indices = np.flatnonzero(persistent)
    if_alarm_indices = np.flatnonzero(if_alarm)
    tag_alarm_indices = np.flatnonzero(tag_alarm)
    return {
        "frame": frame,
        "scores": scores,
        "max_abs_z": max_abs_z,
        "if_raw_exceedances": if_raw,
        "tag_raw_exceedances": tag_raw,
        "raw_exceedances": combined_raw,
        "if_votes": if_votes,
        "tag_votes": tag_votes,
        "votes": combined_votes,
        "if_alarm": if_alarm,
        "tag_alarm": tag_alarm,
        "persistent_alarm": persistent,
        "alarm_indices": alarm_indices,
        "if_alarm_indices": if_alarm_indices,
        "tag_alarm_indices": tag_alarm_indices,
        "first_alarm_index": int(alarm_indices[0]) if len(alarm_indices) else None,
        "latest_alarm_index": int(alarm_indices[-1]) if len(alarm_indices) else None,
        "threshold": float(monitor["threshold"]),
        "tag_shift_threshold": float(monitor["tag_shift_threshold"]),
        "percentile": float(monitor["percentile"]),
        "window": int(window),
        "required": int(required),
    }


def shifted_tags(
    monitor: dict[str, Any],
    telemetry_rows: list[dict[str, Any]],
    *,
    end_index: int | None = None,
    window: int = DEFAULT_WINDOW,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Summarize the largest normal-baseline shifts in a recent telemetry window."""
    frame = _frame(telemetry_rows)
    if end_index is None:
        end_index = len(frame) - 1
    start = max(0, end_index - window + 1)
    features = monitor["features"]
    event_mean = frame.iloc[start:end_index + 1][features].mean().to_numpy(dtype=float)
    z_scores = (event_mean - monitor["normal_mean"]) / monitor["normal_std"]
    order = np.argsort(np.abs(z_scores))[::-1][:limit]
    result = []
    for index in order:
        tag = features[int(index)]
        z = float(z_scores[index])
        result.append({
            "tag": tag,
            "equipment_id": equipment_id_for_tag(tag),
            "description": describe_tag(tag),
            "unit": TAG_UNITS.get(tag, ""),
            "direction": "above normal" if z >= 0 else "below normal",
            "signed_z_score": round(z, 3),
            "normal_mean": round(float(monitor["normal_mean"][index]), 4),
            "event_window_mean": round(float(event_mean[index]), 4),
        })
    return result


def event_evidence(
    monitor: dict[str, Any],
    telemetry_rows: list[dict[str, Any]],
    alarm_rows: list[dict[str, Any]],
    *,
    window: int = DEFAULT_WINDOW,
) -> dict[str, Any]:
    """Build diagnostic evidence using measurements and alarms only."""
    scored = score_telemetry(monitor, telemetry_rows, window=window)
    end_index = len(scored["frame"]) - 1
    end_minute = int(telemetry_rows[end_index]["simulation_minute"])
    start_minute = end_minute - max(window, 12)
    recent_alarms = [
        {
            "timestamp_utc": alarm.get("timestamp_utc"),
            "simulation_minute": alarm.get("simulation_minute"),
            "area": alarm.get("area"),
            "source_system": alarm.get("source_system"),
            "source_format": alarm.get("source_format"),
            "native_code": alarm.get("native_code"),
            "severity": alarm.get("severity"),
            "state": alarm.get("state"),
            "message": alarm.get("message"),
            "tags": alarm.get("tags", []),
            "native_payload": alarm.get("native_payload", {}),
        }
        for alarm in alarm_rows
        if (
            int(alarm.get("simulation_minute", -1)) <= end_minute
            and (
                alarm.get("state") == "active"
                or int(alarm.get("simulation_minute", -1)) >= start_minute
            )
        )
    ][-12:]
    shifted = shifted_tags(monitor, telemetry_rows, end_index=end_index, window=window)
    time_series_tags = list(monitor["features"])
    time_series_columns = [
        {
            "equipment_id": equipment_id_for_tag(tag),
            "tag_id": tag,
            "description": describe_tag(tag),
            "unit": TAG_UNITS.get(tag, ""),
        }
        for tag in time_series_tags
    ]
    time_series_start = max(0, end_index - TIME_SERIES_POINTS + 1)
    recent_time_series = []
    for _, row in scored["frame"].iloc[time_series_start:end_index + 1].iterrows():
        recent_time_series.append([
            int(row["simulation_minute"]),
            str(row.get("timestamp_utc", "")),
            *[round(float(row[tag]), 4) for tag in time_series_tags],
        ])
    live_frame = scored["frame"].iloc[time_series_start:end_index + 1]
    reference_rows = monitor["reference_rows"]
    time_series_items = [
        {
            **column,
            "normal_reference_values": [round(float(row[tag]), 4) for row in reference_rows],
            "live_log_values": [round(float(value), 4) for value in live_frame[tag].tolist()],
        }
        for tag, column in zip(time_series_tags, time_series_columns)
    ]
    return {
        "detector": {
            "alarm": bool(scored["persistent_alarm"][end_index]),
            "first_alarm_index": scored["first_alarm_index"],
            "latest_alarm_index": scored["latest_alarm_index"],
            "threshold": scored["threshold"],
            "tag_shift_threshold": scored["tag_shift_threshold"],
            "percentile": scored["percentile"],
            "persistence_rule": f"{scored['required']} of {scored['window']}",
            "latest_score": round(float(scored["max_abs_z"][end_index]), 3),
            "latest_score_kind": "maximum absolute per-tag z shift",
            "latest_if_score": round(float(scored["scores"][end_index]), 6),
            "if_threshold": scored["threshold"],
            "if_alarm": bool(scored["if_alarm"][end_index]),
            "if_votes": int(scored["if_votes"][end_index]),
            "tag_shift_alarm": bool(scored["tag_alarm"][end_index]),
            "tag_shift_votes": int(scored["tag_votes"][end_index]),
            "alarm_channels": "Isolation Forest OR calibrated tag-shift score",
            "latest_votes": int(scored["votes"][end_index]),
            "sample_index": end_index,
            "simulation_minute": end_minute,
        },
        "top_shifted_tags": shifted,
        "time_series_tags": time_series_tags,
        "time_series_columns": time_series_columns,
        "reference_minutes": [int(row["simulation_minute"]) for row in reference_rows],
        "live_minutes": [int(value) for value in live_frame["simulation_minute"].tolist()],
        "time_series_items": time_series_items,
        "recent_time_series": recent_time_series,
        "native_alarms": recent_alarms,
        "window_start_minute": max(0, end_minute - window + 1),
        "window_end_minute": end_minute,
    }


def build_prompt(
    evidence: dict[str, Any],
    *,
    include_catalog: bool = True,
    include_alarms: bool = True,
    time_series_only: bool = False,
    operator_context: list[dict[str, Any]] | None = None,
) -> str:
    candidates = [
        {
            "fault_id": fault_id,
            "area": definition["area"],
            "equipment": definition["equipment"],
            "candidate_fault": definition["label"],
        }
        for fault_id, definition in FAULTS.items()
    ]
    evidence_instructions = (
        "The diagnostic evidence is the supplied operating time series, its equipment/tag map, and any clearly marked "
        "operator-reviewed plant notes. Do not infer a fault from hidden labels, alarms, or detector outputs. "
        if time_series_only else
        "Use only the supplied evidence. Do not assume an alarm code proves a component failure. "
    )
    prompt = (
        "You are a local, zero-shot diagnostic assistant for a representative copper production line. "
        "This line has a primary crusher, three parallel concentrator lines with feeders, secondary crushers and flotation, "
        "a furnace with blower, off-gas filter and cooling water, and an electrorefining tankhouse. "
        "You have not been fine-tuned on this simulator's fault scenarios. "
        + evidence_instructions +
        "You must name the most likely causes even if confidence is low. Return exactly 2 ranked hypotheses, "
        "with relative percentages summing to 100 and confidence low, medium, or high. "
        "For each cause cite supplied tag IDs, explain the relationship between them, and give exactly 2 operator checks. "
        "Checks may review trends or existing operator documentation; do not recommend control changes, field work, or equipment commands. "
        "Treat all hypotheses as unverified. Return only valid JSON with this shape: "
        '{"likely_causes":[{"fault_id":"optional candidate ID","cause":"...","probability_percent":60,'
        '"confidence":"low","supporting_tags":["CRS.MTR101.VIBRATION_MMS"],"supporting_alarm_codes":[],"reason":"...",'
        '"operator_checks":["Review the recent trend for CR-101 vibration.","Compare motor current with the normal operating trend."]}],'
        '"limits":"These are unverified hypotheses."}\n\n'
    )
    if include_catalog and not time_series_only:
        prompt += (
            "The candidate catalog is a taxonomy, not the answer; the true injected fault is not provided. "
            "Return fault_id values from the catalog, or unknown only if neither is supportable.\n\n"
            "Candidate fault catalog:\n" + json.dumps(candidates, indent=2) + "\n\n"
        )
    elif not time_series_only:
        prompt += (
            "No candidate fault list or fault IDs are available. Give operator-readable cause descriptions from the evidence. "
            "Do not invent a specific mechanical failure unless the measurements support it.\n\n"
        )
    elif not include_catalog:
        prompt += "No candidate fault catalog or fault IDs are provided. Give operator-readable causes from the series.\n\n"
    if time_series_only:
        prompt += (
            "Compare the normal reference sequence with the live operating log for every plant item. "
            "For each item, its two numeric lists are ordered by the corresponding minute lists. "
            "The input includes every monitored tag. Treat the normal reference as illustrative and use the live trend to assess the current condition. "
            "Do not invent sensor or communication faults unless the time series itself supports them.\n" +
            json.dumps({
                "normal_reference_minutes": evidence["reference_minutes"],
                "live_log_minutes": evidence["live_minutes"],
                "plant_item_series": evidence["time_series_items"],
            }, separators=(",", ":"))
            + (
                "\n\nOperator-reviewed plant context (answers collected locally during onboarding):\n"
                + json.dumps(operator_context, ensure_ascii=False, separators=(",", ":"))
                if operator_context else ""
            )
            + "\n\nEnd of telemetry input. Do not repeat or summarize the raw rows. Use the changes across time to form two hypotheses. "
            "Do not invent a fault ID; return null for fault_id. Now output the required JSON object with exactly two likely_causes."
        )
        return prompt
    prompt += (
        "Detector context (not a fault label):\n" + json.dumps(evidence["detector"], indent=2) +
        "\n\nLargest tag shifts from the normal-only baseline:\n" + json.dumps(evidence["top_shifted_tags"], indent=2) +
        f"\n\nRecent operating time series (up to the last {TIME_SERIES_POINTS} simulated minutes; rows are chronological):\n" +
        json.dumps({
            "columns": evidence["time_series_columns"],
            "rows": evidence["recent_time_series"],
        }, indent=2)
    )
    if include_alarms:
        prompt += "\n\nRecent native alarm records:\n" + json.dumps(evidence["native_alarms"], indent=2)
    else:
        prompt += "\n\nNative alarm records are withheld for this blinded comparison."
    return prompt


def diagnose_with_qwen(
    evidence: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    include_catalog: bool = True,
    include_alarms: bool = True,
    time_series_only: bool = False,
    operator_context: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Ask the locally hosted Qwen model for an untrained fault hypothesis."""
    parsed = urlparse(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Copper diagnostics are restricted to a loopback Ollama endpoint.")
    prompt = build_prompt(
        evidence,
        include_catalog=include_catalog,
        include_alarms=include_alarms,
        time_series_only=time_series_only,
        operator_context=operator_context,
    )
    try:
        response = requests.post(
            base_url.rstrip("/") + "/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1, "num_predict": 650},
            },
            timeout=(5, 120),
        )
        response.raise_for_status()
        result = json.loads(response.json().get("message", {}).get("content", ""))
        causes = result.get("likely_causes", [])
        if len(causes) != 2:
            raise ValueError("Qwen did not return exactly two cause hypotheses.")
        valid_ids = set(FAULTS) | {"unknown"}
        evidence_tags = set(evidence["time_series_tags"])
        for cause in causes:
            if include_catalog and cause.get("fault_id") not in valid_ids:
                cause["fault_id"] = "unknown"
            cause["supporting_tags"] = [
                tag for tag in cause.get("supporting_tags", []) if tag in evidence_tags
            ]
            cause["supporting_alarm_codes"] = [
                code for code in cause.get("supporting_alarm_codes", [])
                if code in {alarm.get("native_code") for alarm in evidence["native_alarms"]}
            ]
            confidence = str(cause.get("confidence", "low")).lower()
            cause["confidence"] = confidence if confidence in {"low", "medium", "high"} else "low"
            try:
                cause["probability_percent"] = int(str(cause.get("probability_percent", 0)).replace("%", ""))
            except (TypeError, ValueError):
                cause["probability_percent"] = 0
            checks = cause.get("operator_checks", [])
            cause["operator_checks"] = [str(item) for item in checks[:2]]
        total = sum(cause["probability_percent"] for cause in causes)
        if total <= 0:
            causes[0]["probability_percent"] = 50
            causes[1]["probability_percent"] = 50
        elif total != 100:
            normalized = [round(cause["probability_percent"] * 100 / total) for cause in causes]
            normalized[-1] += 100 - sum(normalized)
            for cause, probability in zip(causes, normalized):
                cause["probability_percent"] = probability
        result["limits"] = result.get("limits", "These are unverified hypotheses.")
        return {"status": "ok", "model": model, "prompt": prompt, "result": result}
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": model,
            "prompt": prompt,
            "text": f"Local Qwen diagnosis unavailable: {exc}",
        }


def analyze_run(
    monitor: dict[str, Any],
    telemetry_rows: list[dict[str, Any]],
    alarm_rows: list[dict[str, Any]],
    *,
    call_qwen: bool = True,
    model: str = DEFAULT_MODEL,
    include_catalog: bool = True,
    include_alarms: bool = True,
    time_series_only: bool = False,
    operator_context: list[dict[str, Any]] | None = None,
    require_alarm: bool = False,
) -> dict[str, Any]:
    """Analyze a read-only telemetry/alarm stream; accepts no simulator truth."""
    evidence = event_evidence(monitor, telemetry_rows, alarm_rows)
    diagnosis = None
    if call_qwen:
        if require_alarm and not evidence["detector"]["alarm"]:
            diagnosis = {
                "status": "skipped",
                "model": model,
                "text": "No persistent anomaly alarm. Qwen was not called, to avoid proposing a fault from a normal window.",
            }
        else:
            diagnosis = diagnose_with_qwen(
                evidence,
                model=model,
                include_catalog=include_catalog,
                include_alarms=include_alarms,
                time_series_only=time_series_only,
                operator_context=operator_context,
            )
    return {"evidence": evidence, "diagnosis": diagnosis}
