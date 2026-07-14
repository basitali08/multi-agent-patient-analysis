from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

for section in doc.sections:
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("Multi-Agent Patient Analysis System")
run.bold = True
run.font.size = Pt(14)
run.font.name = "Calibri"
title.space_after = Pt(2)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("A Clinical Decision-Support Pipeline Using Sequential AI Agents")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(80, 80, 80)
run.font.name = "Calibri"
subtitle.space_after = Pt(6)

def add_heading(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(10.5)
    run.font.name = "Calibri"
    p.space_after = Pt(2)
    p.space_before = Pt(4)
    return p

def add_body(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(9.5)
    run.font.name = "Calibri"
    p.space_after = Pt(3)
    p.space_before = Pt(0)
    return p

add_heading("1. Introduction")
add_body(
    "Clinical documentation remains one of the most time-consuming tasks in healthcare. "
    "Physicians spend hours converting unstructured patient notes into actionable clinical plans. "
    "This proposal presents a Multi-Agent Patient Analysis System that automates this process "
    "using four specialized AI agents in sequence."
)

add_heading("2. Objectives")
add_body(
    "The project aims to: (a) extract structured medical history from free-text patient reports; "
    "(b) generate concise clinical summaries; (c) perform differential diagnosis with risk "
    "assessment; and (d) produce a physician-reviewable treatment plan. A secondary objective "
    "is to implement a safety guardrail that enforces urgent-care referral when red-flag symptoms "
    "are detected."
)

add_heading("3. Proposed Solution & Methodology")
add_body(
    "The system is built in Python using Ollama for local LLM inference (qwen2.5 model) and the "
    "OpenAI-compatible API for agent communication. Four agents operate sequentially: Agent 1 "
    "(History Extractor) outputs structured JSON; Agent 2 (Summarizer) produces a clinical "
    "narrative; Agent 3 (Clinical Analyst) generates a ranked differential with red-flag detection; "
    "Agent 4 (Treatment Planner) proposes management options. A rule-based guardrail between "
    "Agents 3 and 4 forces immediate-care recommendations when urgent keywords are detected. "
    "All agent outputs are logged for audit and chain-of-reasoning verification."
)

add_heading("4. Expected Outcomes")
add_body(
    "The system reduces the time from raw patient report to structured clinical analysis from "
    "hours to seconds. It ensures consistent extraction, eliminates information loss in handoffs, "
    "and provides an auditable trail of clinical reasoning. The safety guardrail adds a critical "
    "layer of protection that pure AI-based systems lack. All processing occurs locally, "
    "preserving patient data privacy."
)

add_heading("5. Timeline")
add_body(
    "Week 1: System design and prompt architecture. "
    "Week 2: Agent implementation and API integration. "
    "Week 3: Guardrail development, logging, and CLI interface. "
    "Week 4: Testing, refinement, and documentation."
)

add_heading("6. Estimated Budget")
add_body(
    "The system runs on existing hardware with no cloud costs. "
    "Estimated budget: $0 (open-source tools, local inference). "
    "Optional: upgraded GPU for larger models (~$200-500)."
)

add_heading("7. Conclusion")
add_body(
    "This project demonstrates how sequential AI agents can be orchestrated to perform complex "
    "clinical analysis tasks while maintaining safety through rule-based guardrails. The modular "
    "architecture allows easy scaling with larger models or additional agents. The system is "
    "immediately deployable as a clinical decision-support tool, requiring only physician review "
    "before any action is taken."
)

doc.save(r"D:\kpk IT board task\Project_Proposal.docx")
print("Done")
