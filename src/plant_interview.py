"""Local operator interview and plant-context storage for PlantMind."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import requests

from copper_analyzer import DEFAULT_MODEL, DEFAULT_OLLAMA_URL


PROFILE_PATH = Path(__file__).resolve().parents[1] / "reports" / "plant_profile" / "operator_notes.json"


def ask_next_question(
    target: dict[str, str],
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> str:
    """Use local Qwen as a one-question-at-a-time plant knowledge interviewer."""
    parsed = urlparse(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Plant interviews are restricted to a loopback Ollama endpoint.")
    system = (
        "You are PlantMind's local plant-onboarding interviewer. Your task is to help an experienced operator describe "
        "equipment, tags, process relationships, normal behavior, fault symptoms, confirmed causes, and safe review checks. "
        "Ask exactly one concise question at a time in plain language. Start with the selected item, then use the operator's "
        "answers to ask useful follow-ups. Never invent plant facts, fault history, engineering limits, or procedures. "
        "Do not give control instructions or field-work directions. If the operator is unsure, record that uncertainty and move on. "
        "Do not produce a diagnosis during this interview."
    )
    conversation = list(messages)
    if not conversation:
        conversation.append({
            "role": "user",
            "content": (
                "Start the interview. Ask the first question about this plant item, and only ask one question: "
                + json.dumps(target, ensure_ascii=False)
            ),
        })
    response = requests.post(
        base_url.rstrip("/") + "/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": system}, *conversation],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": 180},
        },
        timeout=(5, 120),
    )
    response.raise_for_status()
    text = str(response.json().get("message", {}).get("content", "")).strip()
    if not text:
        raise ValueError("Qwen returned an empty interview question.")
    return text


def load_operator_notes(path: Path = PROFILE_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return content if isinstance(content, list) else []


def save_operator_note(
    target: dict[str, str],
    messages: list[dict[str, str]],
    *,
    path: Path = PROFILE_PATH,
) -> dict[str, Any]:
    """Save only operator-authored answers as local, reviewable plant context."""
    answers = []
    last_question = ""
    for message in messages:
        content = str(message.get("content", "")).strip()
        if message.get("role") == "assistant":
            last_question = content
        elif message.get("role") == "user" and content:
            answers.append({"question": last_question, "answer": content})
    if not answers:
        raise ValueError("Add at least one operator answer before saving plant context.")
    notes = load_operator_notes(path)
    note = {
        "note_id": uuid4().hex[:12],
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "operator interview",
        "operator_reviewed": True,
        "equipment_id": target.get("equipment_id", "PLANT"),
        "tag_id": target.get("tag_id", ""),
        "description": target.get("description", "plant-wide process context"),
        "unit": target.get("unit", ""),
        "operator_answers": answers,
    }
    notes.append(note)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    return note


def relevant_operator_context(
    notes: list[dict[str, Any]],
    *,
    equipment_ids: set[str],
    tag_ids: set[str],
) -> list[dict[str, Any]]:
    """Select reviewed operator notes relevant to the current plant tag map."""
    relevant = []
    for note in notes:
        equipment_id = str(note.get("equipment_id", ""))
        tag_id = str(note.get("tag_id", ""))
        if not note.get("operator_reviewed"):
            continue
        if equipment_id == "PLANT" or equipment_id in equipment_ids or tag_id in tag_ids:
            relevant.append({
                "equipment_id": equipment_id,
                "tag_id": tag_id,
                "description": note.get("description", ""),
                "operator_answers": [
                    {
                        "question": str(answer.get("question", ""))[:500],
                        "answer": str(answer.get("answer", ""))[:1200],
                    }
                    for answer in note.get("operator_answers", [])
                    if isinstance(answer, dict)
                ],
            })
    return relevant[-40:]
