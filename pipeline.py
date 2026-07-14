"""Orchestration: chains HIPAA -> Agent1 -> Supervisor1 -> Agent2 -> Supervisor2
-> Agent3 -> Supervisor3 -> Guardrail -> Agent4 -> Supervisor4.

Each supervisor validates the previous agent's output against clinical rules.
Supports streaming and non-streaming modes. Optimized for 1.5b model speed.
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path

import config
from agents import (
    run_hipaa, run_hipaa_stream,
    run_agent1, run_agent1_stream,
    run_agent2, run_agent2_stream,
    run_agent3, run_agent3_stream,
    run_agent4, run_agent4_stream,
    run_supervisor1, run_supervisor2,
    run_supervisor3, run_supervisor4,
    json_dumps_safe,
)


# Keywords that trigger the safety guardrail.
_URGENT_KEYWORDS = (
    "emergency", "urgent", "immediate", "er referral", "er now",
    "call 911", "chest pain", "stroke", "anaphylaxis",
    "severe bleeding", "loss of consciousness", "shortness of breath",
)


def detect_urgent(agent3_text: str) -> bool:
    section = ""
    m = re.search(
        r"Red Flags to Rule Out Urgently:\s*(.*?)(?:\n\s*\n|Recommended Next Steps|Confidence & Limitations|$)",
        agent3_text, re.DOTALL | re.IGNORECASE,
    )
    if m:
        section = m.group(1).strip()
    if not section:
        low = agent3_text.lower()
        return any(k in low for k in _URGENT_KEYWORDS)
    low = section.lower()
    none_markers = ("none", "no red flags", "not identified", "n/a", "nil")
    if any(marker in low for marker in none_markers) and not any(k in low for k in _URGENT_KEYWORDS):
        return False
    return True


def _save_log(run_id: str, name: str, content: str) -> Path:
    path = config.LOG_DIR / f"{run_id}_{name}.txt"
    path.write_text(content, encoding="utf-8")
    return path


RULE = "─" * 72


def _agent_status(num, action):
    print(f"\n  Agent {num}: {action} ...")
    print(f"  {RULE}\n")


def _supervisor_status(num, action):
    print(f"\n  Supervisor {num}: {action} ...")
    print(f"  {RULE}\n")


def _print_supervisor_result(num, sup_data):
    """Print supervisor validation result concisely."""
    status = sup_data.get("validation_status", "UNKNOWN")
    tag = "✓ PASS" if status == "PASS" else "✗ FAIL" if status == "FAIL" else f"? {status}"
    print(f"\n  Supervisor {num} Result: [{tag}]")

    # Print key findings based on supervisor type
    if num == 1:
        missing = sup_data.get("missing_fields", [])
        incorrect = sup_data.get("incorrect_extractions", [])
        if missing:
            print(f"    Missing fields: {', '.join(missing)}")
        if incorrect:
            for item in incorrect:
                print(f"    Issue: {item.get('issue', 'N/A')}")
                if item.get("correction"):
                    print(f"    Fix: {item['correction']}")
    elif num == 2:
        errors = sup_data.get("factual_errors", [])
        added = sup_data.get("added_speculation", [])
        if errors:
            for e in errors:
                print(f"    Factual error: {e}")
        if added:
            for a in added:
                print(f"    Speculation detected: {a}")
    elif num == 3:
        dupes = sup_data.get("duplicate_conditions", [])
        halluc = sup_data.get("hallucinated_symptoms", [])
        incorrect_like = sup_data.get("incorrect_likelihood", [])
        if dupes:
            print(f"    Duplicate conditions: {', '.join(dupes)}")
        if halluc:
            print(f"    Hallucinated symptoms: {', '.join(halluc)}")
        if incorrect_like:
            for item in incorrect_like:
                print(f"    Likelihood: {item.get('condition')} '{item.get('current')}' -> suggested '{item.get('suggested')}'")
    elif num == 4:
        missing = sup_data.get("missing_elements", [])
        unsafe = sup_data.get("unsafe_recommendations", [])
        if missing:
            print(f"    Missing plan elements: {', '.join(missing)}")
        if unsafe:
            for u in unsafe:
                print(f"    Unsafe: {u}")

    recs = sup_data.get("recommendations", [])
    if recs:
        print(f"    Recommendations:")
        for r in recs[:3]:
            print(f"      - {r}")
    print()


def _guardrail_status(urgent):
    tag = "URGENT" if urgent else "Normal"
    print(f"\n  Safety Guardrail Check .......................... [{tag}]\n")


# ══════════════════════════════════════════════════════════════════════════════
# STREAMING PIPELINE (real-time output, optimized for 1.5b model)
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline_streaming(raw_report: str) -> dict:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── HIPAA De-identification ─────────────────────────────────────────────
    _agent_status(0, "De-identifying PHI (HIPAA compliance)")
    hipaa = run_hipaa_stream(raw_report)
    deidentified = hipaa.get("deidentified_report", raw_report)
    phi_count = hipaa.get("phi_count", 0)
    phi_items = hipaa.get("phi_removed", [])
    _save_log(run_id, "hipaa_deidentification", json_dumps_safe(hipaa))
    if phi_items:
        print(f"  PHI removed: {phi_count} items ({', '.join(p.get('type','') for p in phi_items[:5])})")
    time.sleep(0.1)

    # ── Agent 1: History Extraction ─────────────────────────────────────────
    _agent_status(1, "Extracting patient history")
    a1 = run_agent1_stream(deidentified)
    a1_text = json_dumps_safe(a1)
    _save_log(run_id, "agent1_history", a1_text)
    time.sleep(0.1)

    # ── Supervisor 1: Validate extraction ───────────────────────────────────
    _supervisor_status(1, "Validating extraction completeness")
    sup1 = run_supervisor1(deidentified, a1)
    _save_log(run_id, "supervisor1_validation", json_dumps_safe(sup1))
    _print_supervisor_result(1, sup1)

    # ── Agent 2: Clinical Summary ───────────────────────────────────────────
    _agent_status(2, "Summarizing clinical findings")
    a2 = run_agent2_stream(a1)
    _save_log(run_id, "agent2_summary", a2)
    time.sleep(0.1)

    # ── Supervisor 2: Validate summary ──────────────────────────────────────
    _supervisor_status(2, "Validating summary accuracy")
    sup2 = run_supervisor2(a1, a2)
    _save_log(run_id, "supervisor2_validation", json_dumps_safe(sup2))
    _print_supervisor_result(2, sup2)

    # ── Agent 3: Differential Analysis ──────────────────────────────────────
    _agent_status(3, "Analyzing differential diagnosis")
    a3 = run_agent3_stream(a2)
    _save_log(run_id, "agent3_analysis", a3)

    # ── Supervisor 3: Validate analysis ─────────────────────────────────────
    _supervisor_status(3, "Validating clinical analysis")
    sup3 = run_supervisor3(a1, a2, a3)
    _save_log(run_id, "supervisor3_validation", json_dumps_safe(sup3))
    _print_supervisor_result(3, sup3)

    # ── Safety Guardrail ────────────────────────────────────────────────────
    urgent = detect_urgent(a3)
    _guardrail_status(urgent)

    # ── Agent 4: Treatment Plan ─────────────────────────────────────────────
    _agent_status(4, "Generating treatment plan")
    a4 = run_agent4_stream(a3, urgent=urgent)
    _save_log(run_id, "agent4_plan", a4)

    # ── Supervisor 4: Validate plan ─────────────────────────────────────────
    _supervisor_status(4, "Validating treatment plan")
    sup4 = run_supervisor4(a3, a4)
    _save_log(run_id, "supervisor4_validation", json_dumps_safe(sup4))
    _print_supervisor_result(4, sup4)

    # ── Combined chain-of-reasoning log ─────────────────────────────────────
    sup_statuses = {
        "S1": sup1.get("validation_status", "UNKNOWN"),
        "S2": sup2.get("validation_status", "UNKNOWN"),
        "S3": sup3.get("validation_status", "UNKNOWN"),
        "S4": sup4.get("validation_status", "UNKNOWN"),
    }
    combined = (
        f"=== RUN {run_id} | model={config.MODEL} | urgent={urgent} ===\n"
        f"PHI removed: {phi_count}\n"
        f"Supervisor statuses: S1={sup_statuses['S1']} S2={sup_statuses['S2']} "
        f"S3={sup_statuses['S3']} S4={sup_statuses['S4']}\n\n"
        f"----- HIPAA -----\n{json_dumps_safe(hipaa)}\n\n"
        f"----- AGENT 1: HISTORY -----\n{a1_text}\n\n"
        f"----- SUPERVISOR 1 -----\n{json_dumps_safe(sup1)}\n\n"
        f"----- AGENT 2: SUMMARY -----\n{a2}\n\n"
        f"----- SUPERVISOR 2 -----\n{json_dumps_safe(sup2)}\n\n"
        f"----- AGENT 3: ANALYSIS -----\n{a3}\n\n"
        f"----- SUPERVISOR 3 -----\n{json_dumps_safe(sup3)}\n\n"
        f"----- AGENT 4: PLAN -----\n{a4}\n\n"
        f"----- SUPERVISOR 4 -----\n{json_dumps_safe(sup4)}\n"
    )
    _save_log(run_id, "chain", combined)

    return {
        "run_id": run_id,
        "urgent": urgent,
        "phi_count": phi_count,
        "hipaa": hipaa,
        "agent1": a1,
        "agent2": a2,
        "agent3": a3,
        "agent4": a4,
        "supervisor1": sup1,
        "supervisor2": sup2,
        "supervisor3": sup3,
        "supervisor4": sup4,
        "supervisor_statuses": sup_statuses,
        "log_dir": str(config.LOG_DIR),
    }


# ══════════════════════════════════════════════════════════════════════════════
# NON-STREAMING PIPELINE (silent mode)
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(raw_report: str) -> dict:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    hipaa = run_hipaa(raw_report)
    deidentified = hipaa.get("deidentified_report", raw_report)
    phi_count = hipaa.get("phi_count", 0)
    _save_log(run_id, "hipaa_deidentification", json_dumps_safe(hipaa))

    a1 = run_agent1(deidentified)
    a1_text = json_dumps_safe(a1)
    _save_log(run_id, "agent1_history", a1_text)

    sup1 = run_supervisor1(deidentified, a1)
    _save_log(run_id, "supervisor1_validation", json_dumps_safe(sup1))

    a2 = run_agent2(a1)
    _save_log(run_id, "agent2_summary", a2)

    sup2 = run_supervisor2(a1, a2)
    _save_log(run_id, "supervisor2_validation", json_dumps_safe(sup2))

    a3 = run_agent3(a2)
    _save_log(run_id, "agent3_analysis", a3)

    sup3 = run_supervisor3(a1, a2, a3)
    _save_log(run_id, "supervisor3_validation", json_dumps_safe(sup3))

    urgent = detect_urgent(a3)

    a4 = run_agent4(a3, urgent=urgent)
    _save_log(run_id, "agent4_plan", a4)

    sup4 = run_supervisor4(a3, a4)
    _save_log(run_id, "supervisor4_validation", json_dumps_safe(sup4))

    sup_statuses = {
        "S1": sup1.get("validation_status", "UNKNOWN"),
        "S2": sup2.get("validation_status", "UNKNOWN"),
        "S3": sup3.get("validation_status", "UNKNOWN"),
        "S4": sup4.get("validation_status", "UNKNOWN"),
    }
    combined = (
        f"=== RUN {run_id} | model={config.MODEL} | urgent={urgent} ===\n"
        f"PHI removed: {phi_count}\n"
        f"Supervisor statuses: S1={sup_statuses['S1']} S2={sup_statuses['S2']} "
        f"S3={sup_statuses['S3']} S4={sup_statuses['S4']}\n\n"
        f"----- HIPAA -----\n{json_dumps_safe(hipaa)}\n\n"
        f"----- AGENT 1: HISTORY -----\n{a1_text}\n\n"
        f"----- SUPERVISOR 1 -----\n{json_dumps_safe(sup1)}\n\n"
        f"----- AGENT 2: SUMMARY -----\n{a2}\n\n"
        f"----- SUPERVISOR 2 -----\n{json_dumps_safe(sup2)}\n\n"
        f"----- AGENT 3: ANALYSIS -----\n{a3}\n\n"
        f"----- SUPERVISOR 3 -----\n{json_dumps_safe(sup3)}\n\n"
        f"----- AGENT 4: PLAN -----\n{a4}\n\n"
        f"----- SUPERVISOR 4 -----\n{json_dumps_safe(sup4)}\n"
    )
    _save_log(run_id, "chain", combined)

    return {
        "run_id": run_id,
        "urgent": urgent,
        "phi_count": phi_count,
        "hipaa": hipaa,
        "agent1": a1,
        "agent2": a2,
        "agent3": a3,
        "agent4": a4,
        "supervisor1": sup1,
        "supervisor2": sup2,
        "supervisor3": sup3,
        "supervisor4": sup4,
        "supervisor_statuses": sup_statuses,
        "log_dir": str(config.LOG_DIR),
    }
