"""Frozen TEP monitoring settings, scoring, and local event diagnostics."""
from __future__ import annotations

import json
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


def diagnose_with_ollama(top_tags: list[dict], settings: dict) -> dict:
    ollama = settings["ollama"]
    endpoint = ollama["base_url"].rstrip("/") + "/api/generate"
    prompt = (
        "You are helping an industrial operator review a Tennessee Eastman Process simulation alarm. "
        "You have only a short list of statistically shifted tags; this is not proof of a root cause. "
        "Write in plain language, at most 110 words, with exactly these headings: "
        "What changed; Checks to make; Limits. Under Checks to make, suggest only checks of existing "
        "indications, nearby trends, redundant measurements, alarm history, or approved site procedures. "
        "Do not suggest changing setpoints, valves, controller modes, or taking field action. "
        "Do not invent a failure mechanism. If evidence is insufficient, say so.\n\n"
        + json.dumps(top_tags, indent=2)
    )
    try:
        response = requests.post(
            endpoint,
            json={
                "model": ollama["model"],
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_predict": 180},
            },
            timeout=(5, 120),
        )
        response.raise_for_status()
        text = response.json().get("response", "").strip()
        return {"status": "ok", "model": ollama["model"], "text": text}
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": ollama["model"],
            "text": f"Local Ollama diagnosis unavailable: {exc}",
        }


