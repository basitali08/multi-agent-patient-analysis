"""LLM call layer. Talks to Ollama's OpenAI-compatible API.

Includes: HIPAA de-identification, 4 main agents, 4 supervisor agents.
Each agent receives only the previous agent's output (clean context chaining).
Supports streaming and non-streaming modes.
"""
from __future__ import annotations

import json
import re
import sys
from openai import OpenAI

import config
from prompts import (
    HIPAA_DEIDENTIFICATION,
    AGENT1_SYSTEM,
    AGENT2_SYSTEM,
    AGENT3_SYSTEM,
    AGENT4_SYSTEM,
    AGENT4_URGENT_OVERRIDE,
    SUPERVISOR1_SYSTEM,
    SUPERVISOR2_SYSTEM,
    SUPERVISOR3_SYSTEM,
    SUPERVISOR4_SYSTEM,
)

_client = OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY)


def json_dumps_safe(obj) -> str:
    """Serialize *obj* to JSON, coercing non-serializable objects to strings."""
    return json.dumps(obj, indent=2, default=str)


# ── Core LLM functions ──────────────────────────────────────────────────────

def _chat(system: str, user: str, temperature: float, json_mode: bool = False) -> str:
    """Single chat completion (non-streaming)."""
    kwargs: dict = {
        "model": config.MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = _client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _chat_stream(system: str, user: str, temperature: float, json_mode: bool = False):
    """Streaming chat completion. Yields text chunks."""
    kwargs: dict = {
        "model": config.MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    stream = _client.chat.completions.create(**kwargs)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def _extract_json(text: str) -> dict:
    """Pull a JSON object out of a model response, with fallbacks."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError("Model did not return parseable JSON")


# ── Non-streaming agents (silent mode) ──────────────────────────────────────

def run_hipaa(raw_report: str) -> dict:
    out = _chat(HIPAA_DEIDENTIFICATION, raw_report, 0.0, json_mode=True)
    return _extract_json(out)


def run_agent1(report: str) -> dict:
    out = _chat(AGENT1_SYSTEM, report, config.TEMP_EXTRACTOR, json_mode=True)
    return _extract_json(out)


def run_agent2(agent1_json: dict) -> str:
    out = _chat(AGENT2_SYSTEM, json.dumps(agent1_json, indent=2), config.TEMP_SUMMARIZER)
    return out.strip()


def run_agent3(agent2_summary: str) -> str:
    out = _chat(AGENT3_SYSTEM, agent2_summary, config.TEMP_ANALYST)
    return out.strip()


def run_agent4(agent3_analysis: str, urgent: bool = False) -> str:
    system = AGENT4_SYSTEM
    if urgent:
        system = AGENT4_SYSTEM + AGENT4_URGENT_OVERRIDE
    out = _chat(system, agent3_analysis, config.TEMP_PLANNER)
    return out.strip()


# ── Supervisor agents (silent) ──────────────────────────────────────────────

def run_supervisor1(raw_report: str, agent1_json: dict) -> dict:
    user = f"ORIGINAL REPORT:\n{raw_report}\n\nAGENT 1 EXTRACTION:\n{json.dumps(agent1_json, indent=2)}"
    out = _chat(SUPERVISOR1_SYSTEM, user, 0.0, json_mode=True)
    return _extract_json(out)


def run_supervisor2(agent1_json: dict, agent2_summary: str) -> dict:
    user = f"AGENT 1 JSON:\n{json.dumps(agent1_json, indent=2)}\n\nAGENT 2 SUMMARY:\n{agent2_summary}"
    out = _chat(SUPERVISOR2_SYSTEM, user, 0.0, json_mode=True)
    return _extract_json(out)


def run_supervisor3(agent1_json: dict, agent2_summary: str, agent3_analysis: str) -> dict:
    user = f"AGENT 1 JSON:\n{json.dumps(agent1_json, indent=2)}\n\nAGENT 2 SUMMARY:\n{agent2_summary}\n\nAGENT 3 ANALYSIS:\n{agent3_analysis}"
    out = _chat(SUPERVISOR3_SYSTEM, user, 0.0, json_mode=True)
    return _extract_json(out)


def run_supervisor4(agent3_analysis: str, agent4_plan: str) -> dict:
    user = f"AGENT 3 ANALYSIS:\n{agent3_analysis}\n\nAGENT 4 PLAN:\n{agent4_plan}"
    out = _chat(SUPERVISOR4_SYSTEM, user, 0.0, json_mode=True)
    return _extract_json(out)


# ── Streaming agents (for live output) ──────────────────────────────────────

def run_hipaa_stream(raw_report: str) -> dict:
    full = []
    for chunk in _chat_stream(HIPAA_DEIDENTIFICATION, raw_report, 0.0, json_mode=True):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return _extract_json("".join(full))


def run_agent1_stream(report: str) -> dict:
    full = []
    for chunk in _chat_stream(AGENT1_SYSTEM, report, config.TEMP_EXTRACTOR, json_mode=True):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return _extract_json("".join(full))


def run_agent2_stream(agent1_json: dict) -> str:
    full = []
    for chunk in _chat_stream(AGENT2_SYSTEM, json.dumps(agent1_json, indent=2), config.TEMP_SUMMARIZER):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()


def run_agent3_stream(agent2_summary: str) -> str:
    full = []
    for chunk in _chat_stream(AGENT3_SYSTEM, agent2_summary, config.TEMP_ANALYST):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()


def run_agent4_stream(agent3_analysis: str, urgent: bool = False) -> str:
    system = AGENT4_SYSTEM
    if urgent:
        system = AGENT4_SYSTEM + AGENT4_URGENT_OVERRIDE
    full = []
    for chunk in _chat_stream(system, agent3_analysis, config.TEMP_PLANNER):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()
