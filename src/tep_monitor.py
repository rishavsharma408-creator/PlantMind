"""Frozen TEP monitoring settings, scoring, and local event diagnostics."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import requests
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "tep_data" / "TEdata"
CONFIG_PATH = ROOT / "config" / "experiment_settings.json"

FAULT_DESCRIPTIONS = {
    1: "A/C feed ratio step change, B composition held constant (Stream 4)",
    3: "D feed temperature step change (Stream 2)",
    4: "Reactor cooling water inlet temperature step change",
    6: "A feed loss (Stream 1)",
}

MEASUREMENT_LABELS = [
    "A Feed (Stream 1)", "D Feed (Stream 2)", "E Feed (Stream 3)",
    "Total Feed (Stream 4)", "Recycle Flow (Stream 8)", "Reactor Feed Rate (Stream 6)",
    "Reactor Pressure", "Reactor Level", "Reactor Temperature", "Purge Rate (Stream 9)",
    "Product Separator Temperature", "Product Separator Level", "Product Separator Pressure",
    "Product Separator Underflow (Stream 10)", "Stripper Level", "Stripper Pressure",
    "Stripper Underflow (Stream 11)", "Stripper Temperature", "Stripper Steam Flow",
    "Compressor Work", "Reactor Cooling Water Outlet Temperature",
    "Separator Cooling Water Outlet Temperature",
]
MEASUREMENT_LABELS += [f"Component {component} in Stream 6" for component in "ABCDEF"]
MEASUREMENT_LABELS += [f"Component {component} in Stream 9" for component in "ABCDEFGH"]
MEASUREMENT_LABELS += [f"Component {component} in Stream 11" for component in "DEFGH"]
MANIPULATED_LABELS = [
    "D Feed Flow Valve (Stream 2)", "E Feed Flow Valve (Stream 3)",
    "A Feed Flow Valve (Stream 1)", "Total Feed Flow Valve (Stream 4)",
    "Compressor Recycle Valve", "Purge Valve (Stream 9)",
    "Separator Pot Liquid Flow Valve (Stream 10)",
    "Stripper Liquid Product Flow Valve (Stream 11)", "Stripper Steam Valve",
    "Reactor Cooling Water Flow Valve", "Condenser Cooling Water Flow Valve",
]
FEATURE_TAGS = [f"XMEAS({i})" for i in range(1, 42)] + [f"XMV({i})" for i in range(1, 12)]
FEATURE_LABELS = MEASUREMENT_LABELS + MANIPULATED_LABELS


def load_settings() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))


def load_matrix(path: Path, *, transpose: bool = False) -> np.ndarray:
    values = np.loadtxt(path)
    if transpose:
        values = values.T
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid numeric matrix in {path}")
    return values


def make_monitor() -> dict:
    settings = load_settings()
    train = load_matrix(DATA_DIR / "d00.dat", transpose=True)
    cal_cfg = settings["calibration"]
    normal = load_matrix(DATA_DIR / cal_cfg["file"])
    start = int(cal_cfg["start_sample"])
    stop = start + int(cal_cfg["sample_count"])
    calibration = normal[start:stop]
    if train.shape[1] != 52 or calibration.shape[1] != 52:
        raise ValueError("TEP benchmark matrices must contain the 52 configured variables.")

    scaler = StandardScaler().fit(train)
    model_cfg = settings["model"]
    model = IsolationForest(
        n_estimators=int(model_cfg["n_estimators"]),
        contamination=model_cfg["contamination"],
        random_state=int(model_cfg["random_state"]),
        n_jobs=-1,
    ).fit(scaler.transform(train))
    calibration_scores = -model.decision_function(scaler.transform(calibration))
    measured_threshold = float(np.percentile(calibration_scores, int(cal_cfg["percentile"])))
    frozen_threshold = float(cal_cfg["frozen_threshold"])
    if not np.isclose(measured_threshold, frozen_threshold, rtol=0, atol=1e-10):
        raise RuntimeError(
            f"Frozen threshold check failed: expected {frozen_threshold:.15f}, "
            f"recalculated {measured_threshold:.15f}. Check package/data versions before proceeding."
        )
    return {
        "settings": settings,
        "train": train,
        "scaler": scaler,
        "model": model,
        "threshold": frozen_threshold,
        "calibration_scores": calibration_scores,
    }


def score_rows(monitor: dict, rows: np.ndarray) -> np.ndarray:
    return -monitor["model"].decision_function(monitor["scaler"].transform(rows))


def threshold_votes(scores: np.ndarray, threshold: float, window: int, required: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = (scores > threshold).astype(int)
    votes = np.convolve(raw, np.ones(window, dtype=int), mode="full")[:len(raw)]
    votes[:min(window - 1, len(votes))] = 0
    alarm = (votes >= required).astype(int)
    return raw, votes, alarm


def top_shifted_tags(monitor: dict, rows: np.ndarray, limit: int = 8) -> list[dict]:
    reference = monitor["train"]
    observed_mean = rows.mean(axis=0)
    reference_mean = reference.mean(axis=0)
    reference_std = reference.std(axis=0)
    safe_std = np.where(reference_std > 1e-12, reference_std, 1.0)
    z_scores = (observed_mean - reference_mean) / safe_std
    order = np.argsort(np.abs(z_scores))[::-1][:limit]
    return [
        {
            "tag": FEATURE_TAGS[i],
            "description": FEATURE_LABELS[i],
            "direction": "above normal" if z_scores[i] >= 0 else "below normal",
            "signed_z_score": round(float(z_scores[i]), 3),
            "absolute_z_score": round(float(abs(z_scores[i])), 3),
            "normal_mean": round(float(reference_mean[i]), 6),
            "event_window_mean": round(float(observed_mean[i]), 6),
        }
        for i in order
    ]


def related_supporting_tags(supporting_tags: list[str], top_tags: list[dict]) -> list[str]:
    present = {tag["tag"] for tag in top_tags}
    support = list(dict.fromkeys(tag for tag in supporting_tags if tag in present))
    related_groups = [
        {"XMV(3)", "XMEAS(1)"},
        {"XMV(1)", "XMEAS(2)"},
        {"XMV(2)", "XMEAS(3)"},
        {"XMV(4)", "XMEAS(4)"},
        {"XMV(10)", "XMEAS(7)", "XMEAS(9)", "XMEAS(21)", "XMEAS(22)"},
        {"XMEAS(18)", "XMEAS(19)", "XMV(9)"},
        {"XMEAS(7)", "XMEAS(13)", "XMEAS(16)", "XMEAS(20)"},
    ]
    for group in related_groups:
        if set(support).intersection(group):
            support.extend(tag["tag"] for tag in top_tags if tag["tag"] in group)
    component_tags = [
        tag["tag"] for tag in top_tags
        if tag.get("description", "").startswith("Component ")
    ]
    if set(support).intersection(component_tags):
        support.extend(component_tags)
    return list(dict.fromkeys(support))[:4]


def process_level_cause(supporting_tags: list[str], top_tags: list[dict]) -> str:
    by_tag = {tag["tag"]: tag for tag in top_tags}
    support = set(supporting_tags)
    feed_pairs = [
        ("XMV(3)", "XMEAS(1)", "A-feed flow disturbance"),
        ("XMV(1)", "XMEAS(2)", "D-feed flow disturbance"),
        ("XMV(2)", "XMEAS(3)", "E-feed flow disturbance"),
        ("XMV(4)", "XMEAS(4)", "Total-feed flow disturbance"),
    ]
    for valve_tag, measurement_tag, cause in feed_pairs:
        if valve_tag in support and measurement_tag in support:
            return cause
    if "XMV(10)" in support and support.intersection({"XMEAS(7)", "XMEAS(9)", "XMEAS(21)", "XMEAS(22)"}):
        return "Reactor cooling-water/thermal-balance disturbance"
    if len(support.intersection({"XMEAS(18)", "XMEAS(19)", "XMV(9)"})) >= 2:
        return "Stripper steam/heating disturbance"
    if any(by_tag.get(tag, {}).get("description", "").startswith("Component ") for tag in support):
        return "Composition shift in measured process streams"
    pressure_tags = support.intersection({"XMEAS(7)", "XMEAS(13)", "XMEAS(16)"})
    if len(pressure_tags) >= 2 or (pressure_tags and "XMEAS(20)" in support):
        return "Process pressure/flow imbalance"
    if "XMEAS(20)" in support:
        return "Compressor-work deviation"
    if pressure_tags:
        return "Process pressure deviation"
    descriptions = [by_tag.get(tag, {}).get("description", "") for tag in support]
    if any("Cooling Water" in description for description in descriptions):
        return "Cooling-water/thermal-balance disturbance"
    return "Process-level deviation in the supplied tags"


def tag_evidence_reason(supporting_tags: list[str], top_tags: list[dict], cause: str) -> str:
    by_tag = {tag["tag"]: tag for tag in top_tags}
    evidence = [
        f"{tag} ({by_tag[tag]['description']}) is {by_tag[tag]['direction']}"
        for tag in supporting_tags
        if tag in by_tag
    ]
    return (
        f"The supplied evidence shows {'; '.join(evidence[:3])}, consistent with a {cause.lower()}. "
        "These measurements do not establish a specific equipment fault."
    )


def diagnose_with_ollama(top_tags: list[dict], settings: dict) -> dict:
    ollama = settings["ollama"]
    endpoint = ollama["base_url"].rstrip("/") + "/api/chat"
    prompt = (
        "You are an industrial process diagnostic assistant reviewing a Tennessee Eastman Process simulation alarm. "
        "The supplied table lists the largest tag shifts in the first persistent-alarm window compared with normal data. "
        "Do not merely restate the table. You must name the most likely causes even if confidence is low. "
        "When evidence is weak, still return the 2 best-supported hypotheses and mark confidence as low; never answer only that evidence is insufficient. "
        "Return exactly 2 ranked likely-cause hypotheses and assign relative percentages summing to 100. "
        "For each cause, give confidence as low, medium, or high. "
        "These are subjective estimates from the supplied evidence, not calibrated probabilities. "
        "Rank hypotheses by how directly the tag descriptions, directions, and absolute shift magnitudes support them. "
        "Prioritize related tag pairs, such as a valve-position tag alongside its process measurement, or process temperature alongside heat/steam-flow tags. "
        "Keep each cause at the highest level supported by the tags, and use the most specific subsystem named by those tags. "
        "Do not default to feed/composition or pressure/flow explanations when a more direct tag pattern supports another process-level cause. "
        "Do not claim a failed, stuck, jammed, or blocked valve, compressor, controller, or other specific hardware fault from indirect measurements alone. "
        "An XMV tag shows a recorded manipulated-variable value; it does not prove the physical valve is stuck or failed. "
        "For each cause, cite supplied tag IDs and briefly explain the pattern. Give exactly 2 concise operator checks per cause, "
        "each tied to its supporting tag IDs. Checks may review only the supplied tags' recent trends against normal and their existing alarm history. "
        "Do not invent equipment status, measurements, maintenance facts, or procedures. Do not recommend field work or control changes. "
        "Keep the response concise and state that these are unverified hypotheses.\n\n"
        "Return only valid JSON with this shape:\n"
        "{\"likely_causes\":[{\"cause\":\"...\",\"probability_percent\":45,\"confidence\":\"low\",\"supporting_tags\":[\"XMEAS(1)\"],\"reason\":\"...\",\"operator_checks\":[\"Review the trend and alarm history for XMEAS(1).\"]}],\"limits\":\"...\"}\n\n"
        + json.dumps(top_tags, indent=2)
    )
    try:
        response = requests.post(
            endpoint,
            json={
                "model": ollama["model"],
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1, "num_predict": 700},
            },
            timeout=(5, 120),
        )
        response.raise_for_status()
        raw_text = response.json().get("message", {}).get("content", "").strip()
        result = json.loads(raw_text)
        allowed_tags = {tag["tag"] for tag in top_tags}
        causes = result.get("likely_causes", [])
        if len(causes) != 2:
            raise ValueError("Ollama returned an unexpected number of cause hypotheses.")
        for cause in causes:
            supporting = cause.get("supporting_tags", [])
            if not supporting or not set(supporting).issubset(allowed_tags):
                raise ValueError("Ollama referenced tags outside the supplied evidence.")
            checks = cause.get("operator_checks", [])
            valid_checks = []
            unsupported_mechanism = re.compile(
                r"\b(?:stuck|jammed|blocked|broken|defective|malfunction\w*|failure|fault|contaminat\w*|"
                r"leak\w*|manually|manual|fouling|wear|damage|efficien\w*|performance)\b|"
                r"\bcontrol[- ]loop\b",
                re.IGNORECASE,
            )
            supporting = related_supporting_tags(supporting, top_tags)
            cause["supporting_tags"] = supporting
            if unsupported_mechanism.search(cause.get("cause", "")):
                cause["cause"] = process_level_cause(supporting, top_tags)
            if unsupported_mechanism.search(cause.get("reason", "")):
                cause["reason"] = tag_evidence_reason(supporting, top_tags, cause.get("cause", "process-level deviation"))
            confidence = str(cause.get("confidence", "low")).lower()
            cause["confidence"] = confidence if confidence in {"low", "medium", "high"} else "low"
            for check in checks:
                referenced_tags = re.findall(r"X(?:MEAS|MV)\(\d+\)", check)
                if (
                    referenced_tags
                    and all(tag in supporting for tag in referenced_tags)
                    and not unsupported_mechanism.search(check)
                ):
                    valid_checks.append(check)
            for tag in supporting:
                if len(valid_checks) >= 2:
                    break
                valid_checks.append(
                    f"Review the recent trend for {tag} around the alarm and compare it with the normal baseline."
                )
                if len(valid_checks) < 2:
                    valid_checks.append(
                        f"Review existing alarm-history entries for {tag} around the detection time."
                    )
            cause["operator_checks"] = valid_checks[:2]
            cause["probability_percent"] = int(str(cause["probability_percent"]).replace("%", ""))
            if len(supporting) < 2:
                cause["confidence"] = "low"
        probability_total = sum(cause["probability_percent"] for cause in causes)
        if probability_total <= 0:
            raise ValueError("Ollama returned no usable probability weights.")
        if probability_total != 100:
            normalized = [
                round(cause["probability_percent"] * 100 / probability_total)
                for cause in causes
            ]
            normalized[-1] += 100 - sum(normalized)
            for cause, probability in zip(causes, normalized):
                cause["probability_percent"] = probability
        result["probability_note"] = "Relative Ollama estimates normalized to 100; uncalibrated."
        return {"status": "ok", "model": ollama["model"], "prompt": prompt, "result": result}
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": ollama["model"],
            "prompt": prompt,
            "text": f"Local diagnosis unavailable or did not meet the evidence constraints: {exc}",
        }
