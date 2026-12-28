"""Run fixed-settings TEP benchmarks for the selected fault scenarios."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from tep_monitor import (
    DATA_DIR,
    FAULT_DESCRIPTIONS,
    FEATURE_TAGS,
    ROOT,
    diagnose_with_ollama,
    load_matrix,
    load_settings,
    make_monitor,
    score_rows,
    threshold_votes,
    top_shifted_tags,
)

REPORTS = ROOT / "reports"
NORMAL_EVALUATION_START = 480


def evaluate_fault(monitor: dict, fault_id: int) -> tuple[dict, pd.DataFrame, dict]:
    settings = monitor["settings"]
    persistence = settings["persistence"]
    window = int(persistence["window_samples"])
    required = int(persistence["required_exceedances"])
    fault_start = int(settings["fault_start_sample"])

    normal_full = load_matrix(DATA_DIR / "d00_te.dat")
    normal_test = normal_full[NORMAL_EVALUATION_START:]
    fault_data = load_matrix(DATA_DIR / f"d{fault_id:02d}_te.dat")
    normal_scores = score_rows(monitor, normal_test)
    fault_scores = score_rows(monitor, fault_data)
    normal_raw, normal_votes, normal_alarm = threshold_votes(normal_scores, monitor["threshold"], window, required)
    fault_raw, fault_votes, fault_alarm = threshold_votes(fault_scores, monitor["threshold"], window, required)

    scores = np.concatenate([normal_scores, fault_scores])
    raw = np.concatenate([normal_raw, fault_raw])
    votes = np.concatenate([normal_votes, fault_votes])
    predicted = np.concatenate([normal_alarm, fault_alarm])
    truth = np.concatenate([
        np.zeros(len(normal_test), dtype=int),
        np.r_[np.zeros(fault_start, dtype=int), np.ones(len(fault_data) - fault_start, dtype=int)],
    ])
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()

    post_injection = np.flatnonzero(fault_alarm[fault_start:]) + fault_start
    event: dict = {
        "fault_id": fault_id,
        "fault_description": FAULT_DESCRIPTIONS[fault_id],
        "injected_sample_in_fault_run": fault_start,
        "injection_evaluation_sample": len(normal_test) + fault_start,
        "threshold": monitor["threshold"],
        "persistence_rule": f"{required} of last {window} samples exceed threshold",
    }
    if len(post_injection):
        alarm_sample = int(post_injection[0])
        first_alarm_global = len(normal_test) + alarm_sample
        tag_window = fault_data[max(0, alarm_sample - window + 1): alarm_sample + 1]
        top_tags = top_shifted_tags(monitor, tag_window)
        event.update({
            "status": "detected",
            "first_alarm_sample_in_fault_run": alarm_sample,
            "first_alarm_evaluation_sample": first_alarm_global,
            "detection_latency_samples": alarm_sample - fault_start,
            "false_alarm_samples_before_injection": int(fault_alarm[:fault_start].sum()),
            "top_shifted_tags": top_tags,
            "diagnosis": diagnose_with_ollama(top_tags, settings),
        })
    else:
        event.update({
            "status": "no_persistent_alarm_after_injection",
            "first_alarm_sample_in_fault_run": None,
            "first_alarm_evaluation_sample": None,
            "detection_latency_samples": None,
            "false_alarm_samples_before_injection": int(fault_alarm[:fault_start].sum()),
            "top_shifted_tags": [],
            "diagnosis": {
                "status": "not_run",
                "model": settings["ollama"]["model"],
                "text": "No persistent alarm followed the injected fault, so no event tags were sent to Ollama.",
            },
        })

    metrics = {
        "fault_id": fault_id,
        "fault_description": FAULT_DESCRIPTIONS[fault_id],
        "threshold": monitor["threshold"],
        "threshold_percentile": settings["calibration"]["percentile"],
        "calibration_samples": settings["calibration"]["sample_count"],
        "persistence_window": window,
        "required_exceedances": required,
        "train_rows": int(len(monitor["train"])),
        "evaluation_rows": int(len(truth)),
        "normal_rows": int((truth == 0).sum()),
        "fault_rows": int((truth == 1).sum()),
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
        "raw_threshold_exceedances": int(raw.sum()),
        "persistent_alarm_samples": int(predicted.sum()),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "false_alarm_samples_before_injection": event["false_alarm_samples_before_injection"],
        "detection_latency_samples": event["detection_latency_samples"],
        "notes": "Simulated TEP benchmark only; not validated for operational decisions.",
    }

    feature_data = np.vstack([normal_test, fault_data])
    frame = pd.DataFrame({
        "sample_index": np.arange(len(truth)),
        "run": ["normal_evaluation"] * len(normal_test) + [f"d{fault_id:02d}_te"] * len(fault_data),
        "sample_in_run": np.r_[np.arange(len(normal_test)), np.arange(len(fault_data))],
        "actual_fault_active": truth,
        "anomaly_score": scores,
        "exceeds_threshold": raw,
        "votes_last_8": votes,
        "persistent_alarm_5_of_8": predicted,
    })
    for index, tag in enumerate(FEATURE_TAGS):
        frame[tag] = feature_data[:, index]

    return metrics, frame, event


def write_plot(monitor: dict, fault_id: int, metrics: dict, frame: pd.DataFrame) -> Path:
    threshold = monitor["threshold"]
    fault_onset = NORMAL_EVALUATION_START + int(monitor["settings"]["fault_start_sample"])
    score = frame["anomaly_score"].to_numpy()
    alarm = frame["persistent_alarm_5_of_8"].to_numpy()
    truth = frame["actual_fault_active"].to_numpy()
    x = frame["sample_index"].to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(x, score, color="#1f77b4", linewidth=0.8, label="Anomaly score")
    axes[0].axhline(threshold, color="#ff7f0e", linestyle="--", label="Frozen normal-calibrated threshold")
    axes[0].axvline(fault_onset, color="black", linestyle=":", label=f"Fault {fault_id} injected")
    alarm_idx = np.flatnonzero(alarm)
    axes[0].scatter(alarm_idx, score[alarm_idx], color="red", s=12, label="5-of-8 alarm", zorder=3)
    axes[0].set(title=f"TEP Fault {fault_id}: scores and persistent alarms", xlabel="Evaluation sample", ylabel="Higher = more anomalous")
    axes[0].legend(loc="upper left")

    calibration = monitor["calibration_scores"]
    normal_eval = score[:NORMAL_EVALUATION_START]
    fault_scores = score[NORMAL_EVALUATION_START + int(monitor["settings"]["fault_start_sample"]):]
    axes[1].hist(calibration, bins=35, alpha=0.65, label="Calibration normal")
    axes[1].hist(normal_eval, bins=35, alpha=0.65, label="Evaluation normal")
    axes[1].hist(fault_scores, bins=35, alpha=0.65, label=f"Fault {fault_id}")
    axes[1].axvline(threshold, color="#ff7f0e", linestyle="--", label="Frozen threshold")
    axes[1].set(title="Score distributions", xlabel="Anomaly score", ylabel="Samples")
    axes[1].legend()

    path = REPORTS / f"fault_{fault_id:02d}_diagnostics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run(fault_ids: list[int]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    monitor = make_monitor()
    np.savetxt(
        REPORTS / "calibration_scores.csv",
        monitor["calibration_scores"],
        delimiter=",",
        fmt="%.12g",
    )
    summaries = []
    for fault_id in fault_ids:
        if fault_id not in FAULT_DESCRIPTIONS:
            raise ValueError(f"Fault {fault_id} is not in the configured TEP fault descriptions.")
        print(f"Running Fault {fault_id}: {FAULT_DESCRIPTIONS[fault_id]}", flush=True)
        metrics, frame, event = evaluate_fault(monitor, fault_id)
        (REPORTS / f"fault_{fault_id:02d}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (REPORTS / f"fault_{fault_id:02d}_event.json").write_text(json.dumps(event, indent=2), encoding="utf-8")
        frame.to_csv(REPORTS / f"fault_{fault_id:02d}_predictions.csv", index=False)
        plot_path = write_plot(monitor, fault_id, metrics, frame)
        summaries.append(metrics)
        print(json.dumps({
            "fault_id": fault_id,
            "detection_latency_samples": metrics["detection_latency_samples"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "diagnosis_status": event["diagnosis"]["status"],
            "plot": str(plot_path),
        }), flush=True)

    summary_path = REPORTS / "multi_fault_metrics.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    (REPORTS / "multi_fault_metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSummary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faults", type=int, nargs="+", help="Fault IDs to run; defaults to config list.")
    args = parser.parse_args()
    settings = load_settings()
    run(args.faults or [int(value) for value in settings["faults"]])


if __name__ == "__main__":
    main()
