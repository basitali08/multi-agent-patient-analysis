"""Orchestration: chains the four agents, applies the safety guardrail,
and logs every agent's raw output for debugging / chain-of-reasoning demos.

Supports streaming mode: each agent's output is printed live as it arrives.
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path

import config
from agents import (
    run_agent1,
    run_agent1_stream,
    run_agent2,
    run_agent2_stream,
    run_agent3,
    run_agent3_stream,
    run_agent4,
    run_agent4_stream,
)


# Keywords that, when present in Agent 3's red-flag section, force urgency.
_URGENT_KEYWORDS = (
    "emergency",
    "urgent",
    "immediate",
    "er referral",
    "er now",
    "call 911",
    "chest pain",
    "stroke",
    "anaphylaxis",
    "severe bleeding",
    "loss of consciousness",
    "shortness of breath",
)


def detect_urgent(agent3_text: str) -> bool:
    """Guardrail: decide whether Agent 3 raised red flags warranting urgency.

    We look at the 'Red Flags to Rule Out Urgently' section specifically, and
    treat it as urgent unless the model explicitly says there are none.
    """
    section = ""
    m = re.search(
        r"Red Flags to Rule Out Urgently:\s*(.*?)(?:\n\s*\n|Recommended Next Steps|Confidence & Limitations|$)",
        agent3_text,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        section = m.group(1).strip()

    if not section:
        # Fall back to scanning whole text for urgent keywords.
        low = agent3_text.lower()
        return any(k in low for k in _URGENT_KEYWORDS)

    low = section.lower()
    none_markers = ("none", "no red flags", "not identified", "n/a", "nil")
    if any(marker in low for marker in none_markers) and not any(
        k in low for k in _URGENT_KEYWORDS
    ):
        return False
    return True


def _save_log(run_id: str, name: str, content: str) -> Path:
    path = config.LOG_DIR / f"{run_id}_{name}.txt"
    path.write_text(content, encoding="utf-8")
    return path


RULE = "─" * 72


def _agent_status(num: int, action: str) -> None:
    """Print agent status before streaming."""
    print()
    print(f"  Agent {num}: {action} ...")
    print(f"  {RULE}")
    print()


def _guardrail_status(urgent: bool) -> None:
    tag = "URGENT" if urgent else "Normal"
    print()
    print(f"  Safety Guardrail Check .......................... [{tag}]")
    print()


def run_pipeline_streaming(raw_report: str) -> dict:
    """Run the full chain with live streaming output."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Agent 1: History Extraction ─────────────────────────────────────────
    _agent_status(1, "Extracting patient history")
    a1 = run_agent1_stream(raw_report)
    a1_text = json_dumps_safe(a1)
    _save_log(run_id, "agent1_history", a1_text)
    time.sleep(0.3)

    # ── Agent 2: Clinical Summary ───────────────────────────────────────────
    _agent_status(2, "Summarizing clinical findings")
    a2 = run_agent2_stream(a1)
    _save_log(run_id, "agent2_summary", a2)
    time.sleep(0.3)

    # ── Agent 3: Differential Analysis ──────────────────────────────────────
    _agent_status(3, "Analyzing differential diagnosis")
    a3 = run_agent3_stream(a2)
    _save_log(run_id, "agent3_analysis", a3)

    # Guardrail check
    urgent = detect_urgent(a3)
    _guardrail_status(urgent)
    time.sleep(0.3)

    # ── Agent 4: Treatment Plan ─────────────────────────────────────────────
    _agent_status(4, "Generating treatment plan")
    a4 = run_agent4_stream(a3, urgent=urgent)
    _save_log(run_id, "agent4_plan", a4)

    # Combined chain-of-reasoning log.
    combined = (
        f"=== RUN {run_id} | model={config.MODEL} | urgent_guardrail={urgent} ===\n\n"
        f"----- AGENT 1: HISTORY (JSON) -----\n{a1_text}\n\n"
        f"----- AGENT 2: SUMMARY -----\n{a2}\n\n"
        f"----- AGENT 3: ANALYSIS -----\n{a3}\n\n"
        f"----- AGENT 4: PLAN -----\n{a4}\n"
    )
    _save_log(run_id, "chain", combined)

    return {
        "run_id": run_id,
        "urgent": urgent,
        "agent1": a1,
        "agent2": a2,
        "agent3": a3,
        "agent4": a4,
        "log_dir": str(config.LOG_DIR),
    }


def run_pipeline(raw_report: str) -> dict:
    """Run the full Agent1->2->3->4 chain (silent). Returns a structured result dict."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Agent 1 — History Extractor (raw report -> JSON)
    a1 = run_agent1(raw_report)
    a1_text = json_dumps_safe(a1)
    _save_log(run_id, "agent1_history", a1_text)

    # Agent 2 — Summarizer (Agent 1 JSON -> narrative)
    a2 = run_agent2(a1)
    _save_log(run_id, "agent2_summary", a2)

    # Agent 3 — Clinical Analyst (Agent 2 summary -> differential)
    a3 = run_agent3(a2)
    _save_log(run_id, "agent3_analysis", a3)

    # Guardrail: did Agent 3 raise red flags?
    urgent = detect_urgent(a3)

    # Agent 4 — Treatment Planner (Agent 3 analysis -> plan)
    a4 = run_agent4(a3, urgent=urgent)
    _save_log(run_id, "agent4_plan", a4)

    # Combined chain-of-reasoning log.
    combined = (
        f"=== RUN {run_id} | model={config.MODEL} | urgent_guardrail={urgent} ===\n\n"
        f"----- AGENT 1: HISTORY (JSON) -----\n{a1_text}\n\n"
        f"----- AGENT 2: SUMMARY -----\n{a2}\n\n"
        f"----- AGENT 3: ANALYSIS -----\n{a3}\n\n"
        f"----- AGENT 4: PLAN -----\n{a4}\n"
    )
    _save_log(run_id, "chain", combined)

    return {
        "run_id": run_id,
        "urgent": urgent,
        "agent1": a1,
        "agent2": a2,
        "agent3": a3,
        "agent4": a4,
        "log_dir": str(config.LOG_DIR),
    }


def json_dumps_safe(obj) -> str:
    import json

    try:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(obj)
