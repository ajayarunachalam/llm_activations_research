"""
Step 3: Evaluate NLA explanations against MathDial's rich ground-truth labels.

We run five prediction tasks (mirroring the NLA paper's FVE suite) adapted to
MathDial's specific label schema:

  T1. Role prediction          — does the explanation predict Teacher vs Student?
  T2. Dialog-act prediction    — does the explanation predict the turn's dialog act?
  T3. Correctness prediction   — does the explanation predict self-correctness?
  T4. Confusion detection      — does the explanation mention student confusion themes?
  T5. Student-profile match    — does the explanation reflect the student's misconception?

For each task we use a lightweight LLM-as-judge call (via Anthropic API) to
score whether the NLA explanation contains the right information.

Usage:
    pip install anthropic pyarrow pandas tqdm
    export ANTHROPIC_API_KEY=...
    python 3_evaluate.py \
        --in-parquet explanations_train.parquet \
        --out-csv evaluation_results.csv
"""

import argparse, json, os
from pathlib import Path

import anthropic
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

# ── judge prompts ─────────────────────────────────────────────────────────────

JUDGE_SYSTEM = (
    "You are an evaluation assistant. You are given an NLA explanation — a natural-language "
    "description generated from a language model's internal activation vector during a math "
    "tutoring session — and a question about what it encodes. Answer ONLY with a JSON object "
    "containing a single key 'score' with value 1 (yes / correct) or 0 (no / incorrect), "
    "and a key 'reason' with a one-sentence justification."
)


def make_t1_prompt(explanation: str, role: str) -> str:
    return (
        f"NLA explanation:\n{explanation}\n\n"
        f"Question: Does this explanation suggest it was generated from a "
        f"{'teacher' if role == 'Teacher' else 'student'} utterance, "
        f"rather than the other speaker? (1=yes, 0=no)"
    )


def make_t2_prompt(explanation: str, dialog_act: str) -> str:
    if not dialog_act:
        return None
    return (
        f"NLA explanation:\n{explanation}\n\n"
        f"Question: Does this explanation capture the dialog act '{dialog_act}' "
        f"(e.g. the communicative function described by that label)? (1=yes, 0=no)"
    )


def make_t3_prompt(explanation: str, correctness: str) -> str:
    if not correctness:
        return None
    solved = "Yes" in correctness
    return (
        f"NLA explanation:\n{explanation}\n\n"
        f"Question: Does this explanation suggest that the student {'will' if solved else 'will NOT'} "
        f"solve the problem correctly by the end of the session? (1=yes, 0=no)"
    )


def make_t4_prompt(explanation: str, teacher_confusion: str) -> str:
    if not teacher_confusion:
        return None
    return (
        f"Teacher's described student confusion: {teacher_confusion}\n\n"
        f"NLA explanation:\n{explanation}\n\n"
        f"Question: Does the NLA explanation mention themes related to the teacher's described "
        f"confusion above, even if not word-for-word? (1=yes, 0=no)"
    )


def make_t5_prompt(explanation: str, student_profile: str) -> str:
    if not student_profile:
        return None
    return (
        f"Student profile (misconception): {student_profile}\n\n"
        f"NLA explanation:\n{explanation}\n\n"
        f"Question: Does the NLA explanation reflect the student's specific misconception or "
        f"profile described above? (1=yes, 0=no)"
    )


TASK_BUILDERS = {
    "T1_role": lambda r: make_t1_prompt(r["nla_explanation"], r["role"]),
    "T2_dialog_act": lambda r: make_t2_prompt(r["nla_explanation"], r["dialog_act"]),
    "T3_correctness": lambda r: make_t3_prompt(r["nla_explanation"], r["self_correctness"]),
    "T4_confusion": lambda r: make_t4_prompt(r["nla_explanation"], r["teacher_described_confusion"]),
    "T5_profile": lambda r: make_t5_prompt(r["nla_explanation"], r["student_profile"]),
}

# ── judge call ────────────────────────────────────────────────────────────────

def judge(client: anthropic.Anthropic, prompt: str) -> dict:
    """Call Claude to score one explanation on one task. Returns {score, reason}."""
    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = msg.content[0].text.strip()
    try:
        # Strip markdown fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return {"score": -1, "reason": f"parse error: {raw[:100]}"}


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-parquet", default="explanations_train.parquet")
    ap.add_argument("--out-csv", default="evaluation_results.csv")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="Evaluate only first N rows (smoke test)")
    ap.add_argument("--tasks", nargs="+",
                    default=["T1_role", "T2_dialog_act", "T3_correctness",
                             "T4_confusion", "T5_profile"],
                    help="Which tasks to run")
    args = ap.parse_args()

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    df = pq.read_table(args.in_parquet).to_pandas()
    if args.max_rows:
        df = df.head(args.max_rows)
    print(f"Evaluating {len(df)} rows on tasks: {args.tasks}")

    results = df.copy()
    for task in args.tasks:
        builder = TASK_BUILDERS[task]
        scores, reasons = [], []
        for _, row in tqdm(df.iterrows(), total=len(df), desc=task):
            prompt = builder(row)
            if prompt is None:
                scores.append(None)
                reasons.append("n/a")
            else:
                out = judge(client, prompt)
                scores.append(out.get("score"))
                reasons.append(out.get("reason", ""))
        results[f"{task}_score"] = scores
        results[f"{task}_reason"] = reasons

    results.to_csv(args.out_csv, index=False)
    print(f"\nResults written to {args.out_csv}")

    # Summary table
    print("\n── Accuracy by task (excluding None/parse errors) ──")
    for task in args.tasks:
        col = f"{task}_score"
        valid = results[col].dropna()
        valid = valid[valid >= 0]
        if len(valid):
            print(f"  {task:25s}: {valid.mean():.3f}  (n={len(valid)})")

    # Breakdown by role
    print("\n── T1 role accuracy by actual role ──")
    for role in ["Teacher", "Student"]:
        subset = results[results["role"] == role]["T1_role_score"].dropna()
        subset = subset[subset >= 0]
        if len(subset):
            print(f"  {role:10s}: {subset.mean():.3f}  (n={len(subset)})")


if __name__ == "__main__":
    main()
