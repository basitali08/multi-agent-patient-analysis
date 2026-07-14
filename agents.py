"""LLM call layer. Talks to Ollama's OpenAI-compatible API.

Each agent is an isolated call: we pass only the previous agent's output as
context, which keeps responses focused and prevents hallucination drift.

Supports both streaming (for live output) and non-streaming (for silent runs).
"""
from __future__ import annotations

import json
import re
import sys
from openai import OpenAI

import config
from prompts import (
    AGENT1_SYSTEM,
    AGENT2_SYSTEM,
    AGENT3_SYSTEM,
    AGENT4_SYSTEM,
    AGENT4_URGENT_OVERRIDE,
)

_client = OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY)


def _chat(system: str, user: str, temperature: float, json_mode: bool = False) -> str:
    """Single chat completion (non-streaming). Returns the full response text."""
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
    """Streaming chat completion. Yields text chunks as they arrive."""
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

    raise ValueError("Agent 1 did not return parseable JSON")


# ── Non-streaming (silent) agents ──────────────────────────────────────────

def run_agent1(raw_report: str) -> dict:
    """Agent 1 — History Extractor. Returns a validated dict."""
    out = _chat(AGENT1_SYSTEM, raw_report, config.TEMP_EXTRACTOR, json_mode=True)
    return _extract_json(out)


def run_agent2(agent1_json: dict) -> str:
    """Agent 2 — Summarizer. Input is Agent 1's JSON only."""
    out = _chat(AGENT2_SYSTEM, json.dumps(agent1_json, indent=2), config.TEMP_SUMMARIZER)
    return out.strip()


def run_agent3(agent2_summary: str) -> str:
    """Agent 3 — Clinical Analyst. Input is Agent 2's summary only."""
    out = _chat(AGENT3_SYSTEM, agent2_summary, config.TEMP_ANALYST)
    return out.strip()


def run_agent4(agent3_analysis: str, urgent: bool = False) -> str:
    """Agent 4 — Treatment Planner. Input is Agent 3's analysis only."""
    system = AGENT4_SYSTEM
    user = agent3_analysis
    if urgent:
        system = AGENT4_SYSTEM + AGENT4_URGENT_OVERRIDE
    out = _chat(system, user, config.TEMP_PLANNER)
    return out.strip()


# ── Streaming agents (for live output) ──────────────────────────────────────

def run_agent1_stream(raw_report: str) -> dict:
    """Agent 1 — History Extractor. Streams JSON, returns parsed dict."""
    full = []
    for chunk in _chat_stream(AGENT1_SYSTEM, raw_report, config.TEMP_EXTRACTOR, json_mode=True):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()  # newline after stream ends
    return _extract_json("".join(full))


def run_agent2_stream(agent1_json: dict) -> str:
    """Agent 2 — Summarizer. Streams summary text."""
    full = []
    for chunk in _chat_stream(AGENT2_SYSTEM, json.dumps(agent1_json, indent=2), config.TEMP_SUMMARIZER):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()


def run_agent3_stream(agent2_summary: str) -> str:
    """Agent 3 — Clinical Analyst. Streams analysis text."""
    full = []
    for chunk in _chat_stream(AGENT3_SYSTEM, agent2_summary, config.TEMP_ANALYST):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()


def run_agent4_stream(agent3_analysis: str, urgent: bool = False) -> str:
    """Agent 4 — Treatment Planner. Streams plan text."""
    system = AGENT4_SYSTEM
    user = agent3_analysis
    if urgent:
        system = AGENT4_SYSTEM + AGENT4_URGENT_OVERRIDE
    full = []
    for chunk in _chat_stream(system, user, config.TEMP_PLANNER):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        full.append(chunk)
    print()
    return "".join(full).strip()
