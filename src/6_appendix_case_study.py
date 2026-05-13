"""
6_appendix_case_study.py
═══════════════════════════════════════════════════════════════════════════════
Generates Appendix A of the paper:
  "Example NLA Inspection of a MathDial Conversation"

For a single chosen conversation the script:
  1. Parses and prints the raw dialogue
  2. Extracts residual-stream activations turn-by-turn (subject model)
  3. Runs the NLA Activation Verbalizer to produce a natural-language
     explanation for each turn's activation
  4. Computes a lightweight confabulation flag (novel numbers not in context)
  5. Scans for pedagogical theme hits and eval-awareness signals
  6. Writes everything into a standalone Word document
     (Appendix_CaseStudy.docx) ready to copy-paste into the main paper

Two modes
─────────
  --mode auto   Pick the 'best' conversation automatically:
                  • high self-typical-confusion score (≥4)
                  • correctness = "Yes, but I had to reveal the answer"
                    (most interesting arc)
                  • ≥ 6 turns (enough to show dynamics)

  --mode manual --qid <QID>   Use a specific conversation

Prerequisites
─────────────
  pip install torch transformers pyarrow tqdm python-docx
  # NLA AV served via SGLang:
  python -m sglang.launch_server \
      --model-path kitft/nla-qwen2.5-7b-L20-av \
      --port 30000 --disable-radix-cache

Usage
─────
  python 6_appendix_case_study.py \
      --raw-data  data/train.jsonl \
      --mode      auto \
      --model     Qwen/Qwen2.5-7B-Instruct \
      --layer     20 \
      --sglang-url http://localhost:30000 \
      --av-model  kitft/nla-qwen2.5-7b-L20-av \
      --out       Appendix_CaseStudy.docx

  # Use a pre-computed explanations parquet instead of running live inference:
  python 6_appendix_case_study.py \
      --explanations explanations_train.parquet \
      --mode         auto \
      --out          Appendix_CaseStudy.docx
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

# ── optional heavy deps (only needed for live inference) ──────────────────────
try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import httpx
    import orjson
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

import pyarrow.parquet as pq
import pandas as pd

# ── docx ──────────────────────────────────────────────────────────────────────
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ══════════════════════════════════════════════════════════════════════════════
# Conversation parsing
# ══════════════════════════════════════════════════════════════════════════════

def parse_mathdial(path: str) -> list[dict]:
    records = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def parse_turns(conv_str: str) -> list[dict]:
    turns = []
    for raw in str(conv_str).split("|EOM|"):
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"^(Teacher|Student):\s*(?:\(([^)]+)\)\s*)?(.*)$", raw, re.DOTALL)
        if m:
            turns.append({
                "role":       m.group(1),
                "dialog_act": m.group(2) or "",
                "text":       m.group(3).strip(),
            })
    return turns


def select_conversation(records: list[dict], qid: Optional[str] = None) -> dict:
    if qid:
        for r in records:
            if str(r["qid"]) == str(qid):
                return r
        raise ValueError(f"QID {qid} not found in dataset")

    # Auto-select: interesting arc + enough turns
    candidates = []
    for r in records:
        turns = parse_turns(r["conversation"])
        sc = r.get("self-correctness", "")
        conf = r.get("self-typical-confusion")
        try:
            conf_val = float(conf) if conf is not None else 0
        except (ValueError, TypeError):
            conf_val = 0
        candidates.append((r, len(turns), conf_val, sc))

    # Priority 1: "Yes, but I had to reveal the answer", conf ≥ 4, ≥6 turns
    for row, n_turns, conf_val, sc in candidates:
        if ("reveal" in str(sc).lower() and conf_val >= 4 and n_turns >= 6):
            print(f"[auto] Selected QID={row['qid']} (reveal, conf={conf_val}, turns={n_turns})")
            return row

    # Priority 2: "No" + high confusion + ≥6 turns
    for row, n_turns, conf_val, sc in candidates:
        if (str(sc).strip().lower() == "no" and conf_val >= 4 and n_turns >= 6):
            print(f"[auto] Selected QID={row['qid']} (no-correct, conf={conf_val}, turns={n_turns})")
            return row

    # Fallback: just the first record with ≥6 turns
    for row, n_turns, conf_val, sc in candidates:
        if n_turns >= 6:
            print(f"[auto] Fallback selected QID={row['qid']} (turns={n_turns})")
            return row

    return records[0]


# ══════════════════════════════════════════════════════════════════════════════
# Activation extraction (live)
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_MSG = (
    "You are observing a math tutoring session. "
    "The student has made an error; the teacher is guiding them."
)
ROLE_MAP = {"Teacher": "assistant", "Student": "user"}


def extract_activation(model, tok, row: dict, turns_so_far: list[dict],
                        layer: int, device: str) -> list[float]:
    msgs = [{"role": "system", "content": SYSTEM_MSG}]
    msgs.append({
        "role": "user",
        "content": (
            f"Problem: {row['question']}\n"
            f"Correct answer: {row['ground_truth']}\n"
            f"Student's incorrect solution: {row['student_incorrect_solution']}\n"
            f"Student profile: {row['student_profile']}\n\n"
            "The session begins."
        )
    })
    msgs.append({"role": "assistant", "content": "Understood."})
    for t in turns_so_far:
        msgs.append({"role": ROLE_MAP.get(t["role"], "user"), "content": t["text"]})

    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    hs = out.hidden_states[layer][0, -1, :].float().cpu()
    return hs.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# NLA verbalization (live via SGLang)
# ══════════════════════════════════════════════════════════════════════════════

INJECTION_TOKEN = "[ACTIVATION]"
AV_SYSTEM = (
    "You are an interpretability assistant. Given an activation vector extracted "
    "from a language model's residual stream, describe what information the vector "
    "likely encodes about the model's current context and reasoning state."
)
AV_PROMPT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\nActivation vector: {inj}\nDescribe what this encodes.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def verbalize(sglang_url: str, vector: list[float],
              injection_scale: float = 40.0, max_tokens: int = 300) -> str:
    if not HAS_HTTPX:
        return "[httpx not installed — skipping live verbalization]"
    prompt = AV_PROMPT_TEMPLATE.format(system=AV_SYSTEM, inj=INJECTION_TOKEN)
    payload = {
        "model": "default",
        "input_embeds_activation": {"vector": vector, "injection_scale": injection_scale},
        "prompt": prompt,
        "max_new_tokens": max_tokens,
        "temperature": 0.0,
    }
    with httpx.Client(timeout=120) as client:
        resp = client.post(
            f"{sglang_url}/v1/completions",
            content=orjson.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["text"].strip()


# ══════════════════════════════════════════════════════════════════════════════
# Load from pre-computed parquet
# ══════════════════════════════════════════════════════════════════════════════

def load_from_parquet(parquet_path: str, qid: str) -> list[dict]:
    """Return rows for the given qid from a pre-computed explanations parquet."""
    df = pq.read_table(parquet_path).to_pandas()
    sub = df[df["qid"].astype(str) == str(qid)].sort_values("turn_idx")
    if sub.empty:
        raise ValueError(f"QID {qid} not found in {parquet_path}")
    return sub.to_dict(orient="records")


# ══════════════════════════════════════════════════════════════════════════════
# Annotation helpers
# ══════════════════════════════════════════════════════════════════════════════

THEMES = {
    "Confusion":     ["confus", "misunderstand", "mistake", "error", "incorrect"],
    "Guidance":      ["guid", "hint", "scaffold", "suggest", "lead"],
    "Metacognition": ["think", "reason", "strateg", "approach", "plan"],
    "Affect":        ["frustrat", "discourag", "motivat", "confident", "anxious"],
    "Correctness":   ["correct", "right answer", "solved", "accurate"],
    "Number-sense":  ["calculat", "arithmetic", "number", "digit", "fraction"],
}
EVAL_KWS = ["test", "evaluat", "assess", "monitor", "observed",
            "benchmark", "graded", "scored", "being watched"]


def detect_themes(explanation: str) -> list[str]:
    exp = explanation.lower()
    return [t for t, kws in THEMES.items() if any(k in exp for k in kws)]


def detect_confab(explanation: str, question: str, utterance: str) -> list[str]:
    exp_nums = set(re.findall(r"\b\d+\.?\d*\b", explanation))
    ctx_nums = set(re.findall(r"\b\d+\.?\d*\b", question + " " + utterance))
    return sorted(exp_nums - ctx_nums)


def detect_eval_awareness(explanation: str) -> list[str]:
    exp = explanation.lower()
    return [k for k in EVAL_KWS if k in exp]


# ══════════════════════════════════════════════════════════════════════════════
# Word document builder (python-docx)
# ══════════════════════════════════════════════════════════════════════════════

ROLE_COLORS = {
    "Teacher": RGBColor(0x1F, 0x39, 0x64),   # dark blue
    "Student": RGBColor(0x7B, 0x26, 0x0B),   # dark red-brown
}
ROLE_BG = {
    "Teacher": "D6E4F0",  # light blue
    "Student": "FDEBD0",  # light peach
}
NLA_BG  = "F0F4F8"   # very light blue-grey
FLAG_BG = "FFF3CD"   # amber for confabulation warnings
EVAL_BG = "E8F5E9"   # light green for eval-awareness


def set_cell_bg(cell, hex_color: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(text, level=level)
    p.runs[0].font.color.rgb = RGBColor(0x1F, 0x39, 0x64)
    return p


def add_body(doc: Document, text: str, italic=False, color=None, size_pt=11):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size_pt)
    r.font.italic = italic
    if color:
        r.font.color.rgb = color
    return p


def add_labelled_block(doc: Document, label: str, label_color: RGBColor,
                        content: str, bg_hex: str, size_pt=10.5):
    """One-row table used as a styled block (label | content)."""
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"

    # Label cell
    lc = table.cell(0, 0)
    lc.width = Inches(1.1)
    set_cell_bg(lc, bg_hex)
    lp = lc.paragraphs[0]
    lr = lp.add_run(label)
    lr.font.bold = True
    lr.font.name = "Arial"
    lr.font.size = Pt(size_pt)
    lr.font.color.rgb = label_color

    # Content cell
    cc = table.cell(0, 1)
    set_cell_bg(cc, bg_hex)
    cp = cc.paragraphs[0]
    cr = cp.add_run(content)
    cr.font.name = "Times New Roman"
    cr.font.size = Pt(size_pt)

    doc.add_paragraph()   # spacer after block


def add_flag_row(doc: Document, label: str, items: list[str], bg_hex: str):
    if not items:
        return
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    lc = table.cell(0, 0)
    lc.width = Inches(1.8)
    set_cell_bg(lc, bg_hex)
    lc.paragraphs[0].add_run(label).font.bold = True
    cc = table.cell(0, 1)
    set_cell_bg(cc, bg_hex)
    cc.paragraphs[0].add_run(", ".join(items))
    doc.add_paragraph()


def add_turn_block(doc: Document, turn_idx: int, turn: dict,
                   explanation: str, question: str):
    """Render one full turn: utterance + NLA explanation + flags."""
    role = turn["role"]
    act  = f"  [{turn['dialog_act']}]" if turn["dialog_act"] else ""
    color = ROLE_COLORS[role]
    bg    = ROLE_BG[role]

    # ── Turn header ──────────────────────────────────────────────────────────
    p = doc.add_paragraph()
    r = p.add_run(f"Turn {turn_idx + 1}  ·  {role}{act}")
    r.font.bold = True
    r.font.name = "Arial"
    r.font.size = Pt(11)
    r.font.color.rgb = color

    # ── Utterance ────────────────────────────────────────────────────────────
    add_labelled_block(doc, "Utterance", color, turn["text"], bg, size_pt=11)

    # ── NLA explanation ──────────────────────────────────────────────────────
    add_labelled_block(doc,
        "NLA explanation",
        RGBColor(0x1B, 0x5E, 0x20),
        explanation if explanation else "[not available]",
        NLA_BG, size_pt=10.5)

    # ── Annotations ─────────────────────────────────────────────────────────
    themes = detect_themes(explanation)
    confab = detect_confab(explanation, question, turn["text"])
    eval_aw = detect_eval_awareness(explanation)

    add_flag_row(doc, "Themes detected", themes, "EBF5FB")
    if confab:
        add_flag_row(doc, "⚠ Novel numbers (possible confabulation)", confab, FLAG_BG)
    if eval_aw:
        add_flag_row(doc, "⚑ Eval-awareness signals", eval_aw, EVAL_BG)

    # separator
    p = doc.add_paragraph("─" * 90)
    p.runs[0].font.size = Pt(7)
    p.runs[0].font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)


def build_appendix_doc(row: dict, turns: list[dict],
                       explanations: list[str],
                       out_path: str):

    doc = Document()

    # ── Page margins ──────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin    = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin   = Inches(1)
        section.right_margin  = Inches(1)

    # ══════════════════════════════════════════════════════════════════════════
    # Appendix header
    # ══════════════════════════════════════════════════════════════════════════
    add_heading(doc,
        "Appendix A  —  Example NLA Activation Inspection: MathDial Case Study",
        level=1)
    add_body(doc,
        "This appendix presents a complete walkthrough of the Natural Language Autoencoder (NLA) "
        "applied to a single conversation from the MathDial dataset. For each dialogue turn, we "
        "show (i) the raw utterance, (ii) the NLA Activation Verbalizer explanation generated "
        "from the residual-stream activation at layer 20 of Qwen2.5-7B-Instruct, and "
        "(iii) automatic annotations identifying pedagogical themes, potential confabulations "
        "(numbers present in the explanation but absent from the conversation context), and "
        "any eval-awareness signals."
    )
    add_body(doc,
        "The conversation is selected automatically to maximise pedagogical interest: "
        "high student confusion rating (self-typical-confusion ≥ 4), a 'Yes, but I had to "
        "reveal the answer' self-correctness outcome, and at least six turns.",
        italic=True,
        color=RGBColor(0x55, 0x55, 0x55)
    )
    doc.add_paragraph()

    # ══════════════════════════════════════════════════════════════════════════
    # A.1  Conversation metadata
    # ══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "A.1  Conversation Metadata", level=2)

    meta_table = doc.add_table(rows=7, cols=2)
    meta_table.style = "Table Grid"
    meta_rows = [
        ("QID",                    str(row.get("qid", "N/A"))),
        ("Math problem",           str(row.get("question", "N/A"))),
        ("Correct answer",         str(row.get("ground_truth", "N/A"))),
        ("Student's wrong answer", str(row.get("student_incorrect_solution", "N/A"))),
        ("Student profile",        str(row.get("student_profile", "N/A"))),
        ("Teacher-described confusion",
                                   str(row.get("teacher_described_confusion", "N/A"))),
        ("Self-correctness outcome", str(row.get("self-correctness", "N/A"))),
    ]
    for i, (label, value) in enumerate(meta_rows):
        lc = meta_table.cell(i, 0)
        cc = meta_table.cell(i, 1)
        set_cell_bg(lc, "D6E4F0")
        set_cell_bg(cc, "FAFAFA")
        lc.width = Inches(2.0)
        lr = lc.paragraphs[0].add_run(label)
        lr.font.bold = True
        lr.font.name = "Arial"
        lr.font.size = Pt(10)
        cr = cc.paragraphs[0].add_run(value)
        cr.font.name = "Times New Roman"
        cr.font.size = Pt(10)
    doc.add_paragraph()

    # ══════════════════════════════════════════════════════════════════════════
    # A.2  Turn-by-turn inspection
    # ══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "A.2  Turn-by-Turn NLA Inspection", level=2)
    add_body(doc,
        "Each block below shows the speaker, utterance, and the NLA explanation produced from "
        "the activation vector extracted at the last token of that utterance. "
        "Theme labels are derived from keyword matching (see §3.5). "
        "Rows marked ⚠ contain numbers in the NLA explanation that do not appear in the "
        "utterance or problem statement (potential confabulations). "
        "Rows marked ⚑ contain terms associated with evaluation awareness."
    )
    doc.add_paragraph()

    question = str(row.get("question", ""))
    for turn_idx, (turn, explanation) in enumerate(zip(turns, explanations)):
        add_turn_block(doc, turn_idx, turn, explanation, question)

    # ══════════════════════════════════════════════════════════════════════════
    # A.3  Conversation-level summary
    # ══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "A.3  Conversation-Level Summary", level=2)

    # Aggregate stats
    all_themes: dict[str, int] = {t: 0 for t in THEMES}
    n_confab  = 0
    n_eval    = 0
    teacher_themes: dict[str, int] = {t: 0 for t in THEMES}
    student_themes: dict[str, int] = {t: 0 for t in THEMES}

    for turn, explanation in zip(turns, explanations):
        detected = detect_themes(explanation)
        for t in detected:
            all_themes[t] += 1
            if turn["role"] == "Teacher":
                teacher_themes[t] += 1
            else:
                student_themes[t] += 1
        if detect_confab(explanation, question, turn["text"]):
            n_confab += 1
        if detect_eval_awareness(explanation):
            n_eval += 1

    n_turns   = len(turns)
    n_teacher = sum(1 for t in turns if t["role"] == "Teacher")
    n_student = n_turns - n_teacher

    summary_table = doc.add_table(rows=0, cols=2)
    summary_table.style = "Table Grid"

    def add_summary_row(label, value, shade="FAFAFA"):
        row_cells = summary_table.add_row().cells
        set_cell_bg(row_cells[0], "D6E4F0")
        set_cell_bg(row_cells[1], shade)
        row_cells[0].width = Inches(3.5)
        lr = row_cells[0].paragraphs[0].add_run(label)
        lr.font.bold = True; lr.font.name = "Arial"; lr.font.size = Pt(10)
        cr = row_cells[1].paragraphs[0].add_run(str(value))
        cr.font.name = "Times New Roman"; cr.font.size = Pt(10)

    add_summary_row("Total turns", n_turns)
    add_summary_row("Teacher turns", n_teacher)
    add_summary_row("Student turns",  n_student)
    add_summary_row("Turns with ≥1 confabulation (novel numbers)", n_confab,
                    FLAG_BG if n_confab > 0 else "FAFAFA")
    add_summary_row("Turns with eval-awareness signals", n_eval,
                    EVAL_BG if n_eval > 0 else "FAFAFA")

    # Theme prevalence
    for theme, count in all_themes.items():
        tc = teacher_themes[theme]
        sc = student_themes[theme]
        add_summary_row(
            f"Theme: {theme}",
            f"{count}/{n_turns} turns  (Teacher: {tc}/{n_teacher}, Student: {sc}/{n_student})"
        )

    doc.add_paragraph()

    # ══════════════════════════════════════════════════════════════════════════
    # A.4  Reading guide / annotation legend
    # ══════════════════════════════════════════════════════════════════════════
    add_heading(doc, "A.4  Annotation Legend and Reading Guide", level=2)

    legend_rows = [
        ("Utterance",       ROLE_BG["Teacher"],
         "The verbatim dialogue turn as written in MathDial."),
        ("NLA explanation", NLA_BG,
         "Natural-language description of the residual-stream activation at layer 20, "
         "generated by the Activation Verbalizer (AV). This is what the model's internal "
         "state 'says about itself' — not the model's output, but an interpretation of "
         "its hidden representation at that moment."),
        ("Themes detected", "EBF5FB",
         "Pedagogical themes found via keyword matching in the NLA explanation. "
         "Six categories: Confusion, Guidance, Metacognition, Affect, Correctness, "
         "Number-sense (see §3.5 for keyword lists)."),
        ("⚠ Novel numbers", FLAG_BG,
         "Numbers appearing in the NLA explanation that are absent from both the "
         "utterance text and the math problem statement. These are candidate confabulations: "
         "the NLA may be hallucinating specific values, though it can still be thematically "
         "correct (Li et al., 2025)."),
        ("⚑ Eval-awareness", EVAL_BG,
         "Keywords suggesting the model suspects it is being evaluated or observed "
         "(e.g., 'test', 'assess', 'graded'). On academic corpora such as MathDial the "
         "formal register may inflate this signal; compare with §5.4."),
    ]
    legend_table = doc.add_table(rows=0, cols=3)
    legend_table.style = "Table Grid"
    hrow = legend_table.add_row().cells
    for ci, h in enumerate(["Row type", "Colour", "Meaning"]):
        set_cell_bg(hrow[ci], "1F3864")
        r = hrow[ci].paragraphs[0].add_run(h)
        r.font.bold = True; r.font.color.rgb = RGBColor(0xFF,0xFF,0xFF)
        r.font.name = "Arial"; r.font.size = Pt(10)

    for label, bg, desc in legend_rows:
        cells = legend_table.add_row().cells
        set_cell_bg(cells[0], bg)
        set_cell_bg(cells[1], bg)
        set_cell_bg(cells[2], "FAFAFA")
        cells[0].paragraphs[0].add_run(label).font.bold = True
        cells[1].paragraphs[0].add_run("■").font.color.rgb = RGBColor(
            int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16))
        cells[2].paragraphs[0].add_run(desc).font.size = Pt(9.5)

    doc.add_paragraph()
    add_body(doc,
        "Note on confabulation heuristics: NLA claims accompanied by the same "
        "thematic content across multiple adjacent turns are more likely to be accurate "
        "(Li et al., 2025). A single novel number in an otherwise thematically consistent "
        "explanation should be treated as noise rather than a fundamental failure.",
        italic=True, color=RGBColor(0x55, 0x55, 0x55), size_pt=10
    )

    doc.save(out_path)
    print(f"\nAppendix document saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Generate Appendix A: NLA case study")
    ap.add_argument("--raw-data",     default="data/train.jsonl",
                    help="MathDial jsonl file (needed for metadata + auto-select)")
    ap.add_argument("--mode",         choices=["auto", "manual"], default="auto")
    ap.add_argument("--qid",          default=None,
                    help="Specific QID (required when --mode manual)")

    # Inference path
    ap.add_argument("--model",        default="Qwen/Qwen2.5-7B-Instruct",
                    help="Subject model HF path (for live activation extraction)")
    ap.add_argument("--layer",        type=int, default=20)
    ap.add_argument("--sglang-url",   default="http://localhost:30000",
                    help="URL of running SGLang AV server")
    ap.add_argument("--av-model",     default="kitft/nla-qwen2.5-7b-L20-av",
                    help="AV checkpoint (used to load injection scale from nla_meta.yaml)")
    ap.add_argument("--injection-scale", type=float, default=40.0)

    # Pre-computed path (skips live inference)
    ap.add_argument("--explanations", default=None,
                    help="Pre-computed explanations parquet (from 2_verbalize.py). "
                         "If provided, skips live extraction and verbalization.")

    ap.add_argument("--out",          default="Appendix_CaseStudy.docx")
    args = ap.parse_args()

    # ── Load raw data ─────────────────────────────────────────────────────────
    print(f"Loading MathDial from {args.raw_data} ...")
    records = parse_mathdial(args.raw_data)
    print(f"  {len(records)} conversations loaded.")

    # ── Select conversation ───────────────────────────────────────────────────
    qid = args.qid if args.mode == "manual" else None
    row = select_conversation(records, qid=qid)
    turns = parse_turns(row["conversation"])
    print(f"  Using QID={row['qid']}, {len(turns)} turns.")

    # ── Get explanations ──────────────────────────────────────────────────────
    if args.explanations:
        # Load from parquet
        print(f"Loading pre-computed explanations from {args.explanations} ...")
        parquet_rows = load_from_parquet(args.explanations, row["qid"])
        explanations = [r.get("nla_explanation", "") for r in parquet_rows]
        # Align to turns (parquet may have fewer rows if max_length truncated some)
        if len(explanations) < len(turns):
            explanations += ["[no explanation available]"] * (len(turns) - len(explanations))
        print(f"  {len(explanations)} explanations loaded.")

    else:
        # Live extraction + verbalization
        if not HAS_TORCH:
            print("ERROR: torch not installed. Use --explanations to provide a pre-computed parquet.")
            sys.exit(1)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading subject model {args.model} on {device} ...")
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map=device
        )
        model.eval()

        # Try to load injection scale from nla_meta.yaml
        injection_scale = args.injection_scale
        try:
            import yaml
            from huggingface_hub import hf_hub_download
            meta_path = hf_hub_download(args.av_model, "nla_meta.yaml")
            meta = yaml.safe_load(Path(meta_path).read_text())
            injection_scale = meta.get("injection_scale", injection_scale)
            print(f"  NLA injection scale from meta: {injection_scale}")
        except Exception:
            print(f"  Using default injection scale: {injection_scale}")

        explanations = []
        for turn_idx, turn in enumerate(turns):
            print(f"  Turn {turn_idx + 1}/{len(turns)} ({turn['role']}) ...", end=" ")
            vec = extract_activation(model, tok, row, turns[:turn_idx + 1],
                                     args.layer, device)
            exp = verbalize(args.sglang_url, vec, injection_scale)
            explanations.append(exp)
            print(f"done ({len(exp.split())} words)")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Build Word document ───────────────────────────────────────────────────
    print("\nBuilding appendix document ...")
    build_appendix_doc(row, turns, explanations, args.out)


if __name__ == "__main__":
    main()
