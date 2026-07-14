"""CLI entry point for the Multi-Agent Patient Analysis System.

Usage:
    python main.py                      # interactive: paste a report at the prompt
    python main.py -f report.txt        # read the report from a file
    python main.py -f report.txt -o out # also write the final plan to a file

Requires a running Ollama server with the model named in config.MODEL pulled.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from pipeline import run_pipeline_streaming
from pipeline import json_dumps_safe

THICK_RULE = "═" * 72
RULE = "─" * 72


def _read_report(args: argparse.Namespace) -> str:
    if args.file:
        p = args.file
        if not p.exists():
            sys.exit(f"[error] report file not found: {p}")
        return p.read_text(encoding="utf-8").strip()
    print("Paste the free-text patient report below. End with a blank line:")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "" and lines:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Patient Analysis System (decision-support prototype)."
    )
    parser.add_argument("-f", "--file", type=Path, help="read patient report from file")
    parser.add_argument("-o", "--out", type=Path, help="write final plan to a file")
    args = parser.parse_args()

    raw_report = _read_report(args)
    if not raw_report:
        sys.exit("[error] no patient report provided.")

    # ── System header ───────────────────────────────────────────────────────
    print()
    print(THICK_RULE)
    print("  MULTI-AGENT PATIENT ANALYSIS SYSTEM")
    print("  Clinical Decision-Support Pipeline with Supervisor Agents")
    print(f"  Model: {config.MODEL} | Endpoint: {config.BASE_URL}")
    print(THICK_RULE)

    # ── Patient Report ──────────────────────────────────────────────────────
    print()
    print("  Patient Report (Original)")
    print(f"  {RULE}")
    print()
    for line in raw_report.splitlines():
        print(f"  {line}")

    # ── Pipeline header ─────────────────────────────────────────────────────
    print()
    print(THICK_RULE)
    print("  PIPELINE PROCESSING")
    print(f"  {RULE}")
    print()

    # ── Streaming pipeline ──────────────────────────────────────────────────
    result = run_pipeline_streaming(raw_report)

    # ── Supervisor Summary ──────────────────────────────────────────────────
    print()
    print(THICK_RULE)
    print("  SUPERVISOR VALIDATION SUMMARY")
    print(f"  {RULE}")
    for name, status in result["supervisor_statuses"].items():
        label = {"S1": "History Extraction", "S2": "Clinical Summary",
                 "S3": "Differential Analysis", "S4": "Treatment Plan"}[name]
        print(f"  {name} ({label}): [{status}]")
    print(f"  PHI items removed: {result['phi_count']}")

    # ── Disclaimer footer ───────────────────────────────────────────────────
    print()
    print(THICK_RULE)
    print("  DISCLAIMER")
    print(f"  {RULE}")
    print("  This is AI-generated decision-support output.")
    print("  Not a diagnosis. Not a prescription.")
    print("  All findings must be reviewed by a licensed physician.")
    print(THICK_RULE)
    print(f"\n  Logs saved to: {result['log_dir']}")
    print()

    # ── Save to file if requested ───────────────────────────────────────────
    if args.out:
        header = (
            f"RUN {result['run_id']} | model={config.MODEL} | "
            f"urgent={result['urgent']} | phi_removed={result['phi_count']}\n\n"
        )
        body = header + "AGENT 4 PLAN:\n" + result["agent4"] + "\n"
        args.out.write_text(body, encoding="utf-8")
        print(f"  [saved] plan written to: {args.out}\n")


if __name__ == "__main__":
    main()
