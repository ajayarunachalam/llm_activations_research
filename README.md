# NLA × MathDial Pipeline

Evaluate **Natural Language Autoencoders** on the **MathDial** tutoring dataset.

## Overview

```
MathDial conversations
        │
        ▼
1_extract_activations.py  ── residual-stream vectors (parquet)
        │
        ▼
2_verbalize.py            ── NLA AV → natural-language explanations (parquet)
        │
        ▼
3_evaluate.py             ── 5-task LLM-judge scoring (CSV)
        │
        ▼
4_analyse.py              ── qualitative exploration + theme analysis
```

---

## Setup

```bash
pip install torch transformers pyarrow datasets tqdm \
            httpx orjson pyyaml anthropic pandas
pip install "sglang[all]>=0.5.6"
```

---

## Step 1 — Extract Activations

Runs the base LLM (same family as the NLA checkpoint) over every conversation
turn and saves the residual-stream hidden state at the target layer.

```bash
python 1_extract_activations.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --layer 20 \
    --data data/train.jsonl \
    --out activations_train.parquet \
    --max-rows 100   # omit for full dataset
```

**Model ↔ layer reference** (from the released checkpoints):

| NLA checkpoint | Base model | Layer |
|---|---|---|
| `kitft/nla-qwen2.5-7b-L20-av` | `Qwen/Qwen2.5-7B-Instruct` | 20 |
| `kitft/nla-gemma3-12b-L32-av` | `google/gemma-3-12b-it` | 32 |
| `kitft/nla-gemma3-27b-L41-av` | `google/gemma-3-27b-it` | 41 |
| `kitft/Llama-3.3-70B-NLA-L53-av` | `meta-llama/Llama-3.3-70B-Instruct` | 53 |

The output parquet contains one row per turn with all MathDial metadata plus
an `activation_vector` column.

---

## Step 2 — Verbalize (NLA AV Inference)

First, serve the AV with SGLang:

```bash
# In a separate terminal
python -m sglang.launch_server \
    --model-path kitft/nla-qwen2.5-7b-L20-av \
    --port 30000 --disable-radix-cache
```

Then run inference:

```bash
python 2_verbalize.py \
    --av-model  kitft/nla-qwen2.5-7b-L20-av \
    --sglang-url http://localhost:30000 \
    --in-parquet activations_train.parquet \
    --out-parquet explanations_train.parquet
```

Each row gains an `nla_explanation` column containing a ~200-300 token
natural-language description of what the model's activation vector encodes.

---

## Step 3 — Evaluate

Uses Claude as a lightweight judge to score NLA explanations on five tasks
adapted from the NLA paper's FVE suite:

| Task | Question | MathDial label used |
|---|---|---|
| **T1 Role** | Does the explanation predict Teacher vs Student? | `role` |
| **T2 Dialog Act** | Does it predict the communicative function? | `dialog_act` |
| **T3 Correctness** | Does it predict whether the student will solve correctly? | `self-correctness` |
| **T4 Confusion** | Does it mention the student's confusion themes? | `teacher_described_confusion` |
| **T5 Profile** | Does it reflect the student's specific misconception? | `student_profile` |

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python 3_evaluate.py \
    --in-parquet explanations_train.parquet \
    --out-csv evaluation_results.csv \
    --max-rows 200   # omit for full dataset
```

---

## Step 4 — Qualitative Analysis

```bash
# Run all analyses
python 4_analyse.py \
    --in-parquet explanations_train.parquet \
    --results-csv evaluation_results.csv

# Browse a specific conversation
python 4_analyse.py \
    --in-parquet explanations_train.parquet \
    --show-qid <qid>
```

This surfaces:
- **Confabulation audit** — NLA explanations that mention numbers not in context
- **Pedagogical theme counts** — how often themes like guidance/confusion/affect appear by role and dialog act
- **Unverbalized eval awareness** — turns where the NLA suggests the model suspects it is being tested

---

## What to look for

### Expected findings (from the NLA paper)
- **Role signal**: Teacher-turn explanations should mention guidance strategies; Student-turn explanations should reflect uncertainty or partial understanding.
- **Confusion surface**: NLA explanations at Student turns often name the *type* of misconception even when the student's utterance only shows the symptom.
- **Multi-token consistency**: Claims that appear in NLA explanations across several adjacent turns are more likely to be factually accurate (the paper's key confabulation heuristic).

### MathDial-specific hypotheses to test
1. Do NLA explanations at high-`self-typical-confusion` turns mention confusion more?
2. Does NLA capture the shift when a student is about to self-correct vs give up?
3. Do Teacher explanations at `(focus)` dialog-act turns mention attention/redirection?
4. Is there spurious eval-awareness in NLA explanations on this academic dataset?

---

## Checkpoint selection guide

Start with **Qwen2.5-7B** (smallest, fastest, well-documented). If you see
poor T4/T5 scores, try Gemma-27B or Llama-70B — deeper models tend to encode
richer semantic content at their 2/3-depth layer.
