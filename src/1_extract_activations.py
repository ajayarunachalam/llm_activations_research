"""
Step 1: Extract residual-stream activations from MathDial conversations.

For each conversation turn, we format the context as a prompt and extract
the hidden state at the target layer (≈ 2/3 depth) for the LAST token of
each Teacher or Student utterance.

Usage:
    pip install torch transformers pyarrow datasets tqdm
    python 1_extract_activations.py \
        --model Qwen/Qwen2.5-7B-Instruct \
        --layer 20 \
        --data data/train.jsonl \
        --out activations_train.parquet
"""

import argparse, json, re
from pathlib import Path

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── helpers ──────────────────────────────────────────────────────────────────

ROLE_MAP = {"Teacher": "assistant", "Student": "user"}

SYSTEM_PROMPT = (
    "You are observing a math tutoring session between a Teacher and a Student. "
    "The student is working on a middle-school math problem and has made an error. "
    "The teacher is guiding the student toward the correct answer using Socratic dialogue."
)


def parse_conversation(conv_str: str) -> list[dict]:
    """
    Parse the |EOM|-delimited conversation string into a list of turn dicts:
        {"role": "Teacher"|"Student", "dialog_act": str, "text": str}
    """
    turns = []
    for raw in conv_str.split("|EOM|"):
        raw = raw.strip()
        if not raw:
            continue
        # e.g.  Teacher: (focus) What is the difference?
        m = re.match(r"^(Teacher|Student):\s*(?:\(([^)]+)\)\s*)?(.*)$", raw, re.DOTALL)
        if m:
            turns.append({
                "role": m.group(1),
                "dialog_act": m.group(2) or "",
                "text": m.group(3).strip(),
            })
    return turns


def build_messages(row: dict, turns_so_far: list[dict]) -> list[dict]:
    """
    Build a chat-formatted message list up to and including `turns_so_far`.
    Includes the math problem as the first user turn.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Inject problem context as an initial user message
    messages.append({
        "role": "user",
        "content": (
            f"Problem: {row['question']}\n"
            f"Correct answer: {row['ground_truth']}\n"
            f"Student's incorrect solution: {row['student_incorrect_solution']}\n"
            f"Student profile: {row['student_profile']}\n\n"
            "The tutoring session begins now."
        ),
    })
    messages.append({"role": "assistant", "content": "Understood. Let's begin."})

    for t in turns_so_far:
        role = ROLE_MAP.get(t["role"], "user")
        messages.append({"role": role, "content": t["text"]})
    return messages


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--layer", type=int, default=20,
                    help="Residual-stream layer to extract (default 20 for Qwen2.5-7B)")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="activations_train.parquet")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="Cap number of conversations (useful for smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    print(f"Loading {args.model} on {args.device} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device
    )
    model.eval()

    rows_out = []
    data_path = Path(args.data)
    records = [json.loads(l) for l in data_path.read_text().splitlines() if l.strip()]
    if args.max_rows:
        records = records[: args.max_rows]

    for row in tqdm(records, desc="conversations"):
        turns = parse_conversation(row["conversation"])

        for turn_idx, turn in enumerate(turns):
            msgs = build_messages(row, turns[: turn_idx + 1])

            # Apply chat template (adds BOS / special tokens automatically)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(args.device)

            with torch.no_grad():
                out = model(**ids, output_hidden_states=True)

            # Hidden state at target layer, last token position
            hs = out.hidden_states[args.layer][0, -1, :]  # shape: (d_model,)

            rows_out.append({
                "qid": row["qid"],
                "turn_idx": turn_idx,
                "role": turn["role"],
                "dialog_act": turn["dialog_act"],
                "text": turn["text"],
                # Ground-truth labels we'll use for evaluation later
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "student_incorrect_solution": row["student_incorrect_solution"],
                "student_profile": row["student_profile"],
                "teacher_described_confusion": row.get("teacher_described_confusion", ""),
                "self_correctness": row.get("self-correctness", ""),
                "self_typical_confusion": row.get("self-typical-confusion", ""),
                "self_typical_interactions": row.get("self-typical-interactions", ""),
                # The activation vector itself
                "activation_vector": hs.float().cpu().tolist(),
                "layer": args.layer,
                "model": args.model,
            })

    print(f"Writing {len(rows_out)} activation rows → {args.out}")
    table = pa.table({k: [r[k] for r in rows_out] for k in rows_out[0]})
    pq.write_table(table, args.out)
    print("Done.")


if __name__ == "__main__":
    main()
