"""
train_nla_from_scratch.py
═══════════════════════════════════════════════════════════════════════════════
Train a Natural Language Autoencoder (NLA) — Activation Verbalizer (AV) +
Activation Reconstructor (AR) — entirely from scratch on MathDial or any
text corpus, without relying on the Anthropic API or pre-generated explanations.

Pipeline
────────
  Stage 0  Harvest activations from the TARGET model on your corpus
  Stage 1  Bootstrap AV via self-supervised SFT
             • Generate seed explanations from context (no API needed)
             • Fine-tune AV to produce them conditioned on the injected vector
  Stage 2  Train AR via supervised regression (MSE on normalised activations)
  Stage 3  Joint RL (GRPO for AV, supervised for AR) with reward = -mse_norm

Architecture
────────────
  TARGET  any HF CausalLM  (we read its hidden states)
  AV      same architecture as TARGET, SFT-fine-tuned
           activation vector injected as a single token embedding at a special
           [ACTIVATION] slot in the prompt
  AR      TARGET backbone, last K+1 layers only, with a Linear(d_model, d_model)
           regression head on the final token

Hardware guide (Qwen2.5-7B reference)
──────────────────────────────────────
  Stage 0  1× GPU (inference only, bfloat16)
  Stage 1  2× GPU  (LoRA SFT, fits on 2×24GB)
  Stage 2  1× GPU  (AR is a small regression head + frozen backbone)
  Stage 3  4-8× GPU recommended for stable GRPO RL

Dependencies
────────────
  pip install torch transformers accelerate peft trl \
              pyarrow datasets tqdm numpy

Usage
─────
  # Full pipeline on MathDial
  python train_nla_from_scratch.py \
      --model Qwen/Qwen2.5-7B-Instruct \
      --layer 20 \
      --data  data/train.jsonl \
      --out-dir ./nla_checkpoints

  # Quick smoke-test (10 conversations, 5 SFT steps, 5 RL steps)
  python train_nla_from_scratch.py \
      --model Qwen/Qwen2.5-7B-Instruct \
      --layer 20 \
      --data  data/train.jsonl \
      --out-dir ./nla_smoke \
      --smoke-test
"""

import argparse
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class NLAConfig:
    # Model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    target_layer: int = 20          # residual-stream layer to extract/reconstruct
    d_model: int = 3584             # inferred automatically if 0
    injection_scale: float = 40.0   # scalar applied to injected activation vector

    # AR architecture
    ar_top_k_layers: int = 8        # use last K layers of backbone for AR

    # AV SFT
    av_sft_epochs: int = 3
    av_sft_lr: float = 2e-4
    av_sft_batch: int = 4
    av_max_new_tokens: int = 256
    av_lora_r: int = 16
    av_lora_alpha: int = 32

    # AR SFT
    ar_sft_epochs: int = 3
    ar_sft_lr: float = 1e-4
    ar_sft_batch: int = 8

    # RL
    rl_steps: int = 500
    rl_lr_av: float = 5e-6
    rl_lr_ar: float = 1e-4
    rl_batch: int = 4
    rl_grpo_group_size: int = 4     # number of candidate explanations per activation
    rl_kl_coeff: float = 0.05       # KL penalty weight

    # Paths
    out_dir: str = "./nla_checkpoints"
    activation_cache: str = "activations_cache.parquet"

    # Smoke test
    smoke_test: bool = False

    def __post_init__(self):
        if self.smoke_test:
            self.av_sft_epochs = 1
            self.ar_sft_epochs = 1
            self.rl_steps = 5
            self.av_sft_batch = 2
            self.ar_sft_batch = 2
            self.rl_batch = 2


# ══════════════════════════════════════════════════════════════════════════════
# Prompt templates
# ══════════════════════════════════════════════════════════════════════════════

INJECTION_TOKEN = "[ACTIVATION]"

AV_SYSTEM = (
    "You are an interpretability assistant. Given an activation vector "
    "extracted from a language model's residual stream, describe what "
    "information the vector likely encodes about the model's current context "
    "and reasoning state. Be specific about cognitive state, topics, roles, "
    "and any notable patterns."
)

# Seed explanation prompt — no injection, just context → explanation
# Used to bootstrap AV SFT without an external API
SEED_PROMPT_TEMPLATE = (
    "{system}\n\n"
    "The following is the conversation context the model was processing:\n"
    "<context>\n{context}\n</context>\n\n"
    "Describe what information the model's internal state likely encodes at "
    "this point in the conversation. Focus on: (1) the speaker's goal, "
    "(2) cognitive/reasoning state, (3) any confusion or uncertainty, "
    "(4) what the model is about to predict next."
)

# AV inference prompt — activation injected at [ACTIVATION]
AV_INFERENCE_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n"
    "Activation vector: {injection_token}\n"
    "Describe what this activation encodes.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

AR_SYSTEM = (
    "You are given a natural-language description of a language model's "
    "internal activation. Your task is to reconstruct the activation vector."
)


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def l2_norm(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v.float(), dim=-1)


def mse_norm(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Normalised MSE = 2(1 - cosine_similarity). Range [0, 4]."""
    return 2.0 * (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def parse_mathdial(data_path: str, max_rows: Optional[int] = None) -> list[dict]:
    records = []
    for line in Path(data_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(json.loads(line))
        if max_rows and len(records) >= max_rows:
            break
    return records


def parse_conversation(conv_str: str) -> list[dict]:
    turns = []
    for raw in conv_str.split("|EOM|"):
        raw = raw.strip()
        if not raw:
            continue
        m = re.match(r"^(Teacher|Student):\s*(?:\(([^)]+)\)\s*)?(.*)$", raw, re.DOTALL)
        if m:
            turns.append({
                "role": m.group(1),
                "dialog_act": m.group(2) or "",
                "text": m.group(3).strip(),
            })
    return turns


def build_context_string(row: dict, turns: list[dict]) -> str:
    lines = [
        f"Problem: {row['question']}",
        f"Correct answer: {row['ground_truth']}",
        f"Student's incorrect solution: {row['student_incorrect_solution']}",
        "---",
    ]
    for t in turns:
        act = f" [{t['dialog_act']}]" if t["dialog_act"] else ""
        lines.append(f"{t['role']}{act}: {t['text']}")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Stage 0 — Extract activations
# ══════════════════════════════════════════════════════════════════════════════

def extract_activations(
    cfg: NLAConfig,
    records: list[dict],
    device: str,
) -> list[dict]:
    """
    Run the target model over each conversation turn and collect:
      - the residual-stream hidden state at cfg.target_layer (last token)
      - the context string (for seed explanation generation)
      - MathDial metadata
    """
    cache_path = Path(cfg.out_dir) / cfg.activation_cache
    if cache_path.exists():
        print(f"[Stage 0] Loading cached activations from {cache_path}")
        df = pq.read_table(cache_path).to_pandas()
        rows = df.to_dict(orient="records")
        # Re-hydrate activation_vector from list of floats to list
        return rows

    print(f"[Stage 0] Extracting activations (layer {cfg.target_layer}) ...")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()

    # Infer d_model if needed
    if cfg.d_model == 0:
        cfg.d_model = model.config.hidden_size

    rows_out = []
    for row in tqdm(records, desc="extracting"):
        turns = parse_conversation(row["conversation"])
        for turn_idx, turn in enumerate(turns):
            context_str = build_context_string(row, turns[: turn_idx + 1])
            # Build chat prompt for the model
            msgs = [
                {"role": "system", "content": "You are observing a math tutoring session."},
                {"role": "user", "content": context_str},
            ]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(device)

            with torch.no_grad():
                out = model(**ids, output_hidden_states=True)

            hs = out.hidden_states[cfg.target_layer][0, -1, :].float().cpu()
            rows_out.append({
                "qid": row["qid"],
                "turn_idx": turn_idx,
                "role": turn["role"],
                "dialog_act": turn["dialog_act"],
                "text": turn["text"],
                "context_str": context_str,
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "student_profile": row.get("student_profile", ""),
                "teacher_described_confusion": row.get("teacher_described_confusion", ""),
                "self_correctness": row.get("self-correctness", ""),
                "activation_vector": hs.tolist(),
            })

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({k: [r[k] for r in rows_out] for k in rows_out[0]}),
        cache_path,
    )
    print(f"[Stage 0] Cached {len(rows_out)} activations → {cache_path}")

    del model
    torch.cuda.empty_cache()
    return rows_out


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — AV SFT
# ══════════════════════════════════════════════════════════════════════════════

def generate_seed_explanations(
    rows: list[dict],
    seed_model,
    tok,
    device: str,
    max_new_tokens: int = 200,
    batch_size: int = 4,
) -> list[str]:
    """
    Bootstrap seed explanations from the context string alone (no API required).
    We use the same base model in inference mode: context → explanation.
    This gives the AV something to imitate before RL kicks in.
    """
    explanations = []
    for i in tqdm(range(0, len(rows), batch_size), desc="seed explanations"):
        batch = rows[i : i + batch_size]
        prompts = []
        for r in batch:
            p = SEED_PROMPT_TEMPLATE.format(
                system=AV_SYSTEM,
                context=r["context_str"][-1500:],  # truncate long contexts
            )
            prompts.append(p)

        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)

        with torch.no_grad():
            out = seed_model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )

        for j, row_out in enumerate(out):
            # Decode only the newly generated tokens
            new_tokens = row_out[enc["input_ids"].shape[1]:]
            explanations.append(tok.decode(new_tokens, skip_special_tokens=True).strip())

    return explanations


def train_av_sft(
    cfg: NLAConfig,
    rows: list[dict],
    seed_explanations: list[str],
    device: str,
) -> nn.Module:
    """
    SFT the AV to produce seed explanations when conditioned on an injected
    activation vector. We use LoRA for memory efficiency.

    The training signal is:
        loss = cross_entropy(AV(prompt + [injection]), seed_explanation)

    The injection is simulated here by replacing [ACTIVATION] in the prompt
    with the actual activation vector embedded via the model's embedding table
    then overwritten with the raw activation (scaled).
    """
    print("[Stage 1] AV SFT ...")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=torch.bfloat16, device_map=device
    )
    d_model = base.config.hidden_size
    cfg.d_model = d_model

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.av_lora_r,
        lora_alpha=cfg.av_lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    av = get_peft_model(base, lora_cfg)
    av.print_trainable_parameters()

    # Find the injection token id
    inj_ids = tok(INJECTION_TOKEN, add_special_tokens=False)["input_ids"]
    inj_tok_id = inj_ids[0]  # use first sub-token as the injection slot

    optimizer = torch.optim.AdamW(av.parameters(), lr=cfg.av_sft_lr)
    total_steps = math.ceil(len(rows) / cfg.av_sft_batch) * cfg.av_sft_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    av.train()
    global_step = 0
    for epoch in range(cfg.av_sft_epochs):
        # Shuffle
        perm = np.random.permutation(len(rows))
        epoch_loss = 0.0

        for b_start in range(0, len(rows), cfg.av_sft_batch):
            idxs = perm[b_start : b_start + cfg.av_sft_batch]
            batch_rows = [rows[i] for i in idxs]
            batch_exps = [seed_explanations[i] for i in idxs]

            batch_loss = torch.tensor(0.0, device=device, requires_grad=True)

            for row, exp in zip(batch_rows, batch_exps):
                # Build the full prompt + target
                prompt = AV_INFERENCE_TEMPLATE.format(
                    system=AV_SYSTEM,
                    injection_token=INJECTION_TOKEN,
                )
                full_text = prompt + exp + tok.eos_token
                enc = tok(full_text, return_tensors="pt").to(device)
                input_ids = enc["input_ids"][0]

                # Tokenise prompt only to know how many tokens to mask in loss
                prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0]
                prompt_len = len(prompt_ids)

                # Build input embeddings; replace injection slot with raw activation
                embeds = av.get_input_embeddings()(input_ids.unsqueeze(0)).clone()
                act_vec = torch.tensor(
                    row["activation_vector"], dtype=torch.float32, device=device
                )
                act_vec = F.normalize(act_vec, dim=-1) * cfg.injection_scale
                # Find injection token position
                inj_positions = (input_ids == inj_tok_id).nonzero(as_tuple=True)[0]
                if len(inj_positions):
                    pos = inj_positions[0].item()
                    embeds[0, pos, :] = act_vec.to(embeds.dtype)

                # Forward with input_embeds
                labels = input_ids.clone()
                labels[:prompt_len] = -100  # mask prompt tokens

                out = av(inputs_embeds=embeds, labels=labels.unsqueeze(0))
                batch_loss = batch_loss + out.loss / len(batch_rows)

            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += batch_loss.item()
            global_step += 1
            if global_step % 50 == 0:
                print(f"  [AV SFT] step={global_step} loss={batch_loss.item():.4f}")

        print(f"[Stage 1] Epoch {epoch+1}/{cfg.av_sft_epochs}  avg_loss={epoch_loss/max(1,len(rows)//cfg.av_sft_batch):.4f}")

    out_path = Path(cfg.out_dir) / "av_sft"
    av.save_pretrained(out_path)
    tok.save_pretrained(out_path)
    print(f"[Stage 1] AV SFT checkpoint → {out_path}")
    del base
    torch.cuda.empty_cache()
    return av


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — AR SFT
# ══════════════════════════════════════════════════════════════════════════════

class ActivationReconstructorModel(nn.Module):
    """
    AR: last K layers of the base model + linear head.
    Input:  tokenised explanation text
    Output: predicted residual-stream activation vector (d_model)
    """
    def __init__(self, base_model: nn.Module, d_model: int, k_layers: int):
        super().__init__()
        self.d_model = d_model
        # We keep the embedding layer + last k_layers transformer blocks
        self.embed = base_model.get_input_embeddings()
        # Access the underlying transformer layers
        # Works for most HF models (Qwen, Llama, Gemma)
        all_layers = base_model.model.layers
        self.layers = nn.ModuleList(list(all_layers)[-k_layers:])
        self.norm = base_model.model.norm
        self.head = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.head.weight)  # initialise close to identity

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        # Build a position_ids compatible with just k layers
        seq_len = x.size(1)
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0)

        for layer in self.layers:
            layer_out = layer(
                x,
                attention_mask=attention_mask[:, None, None, :].to(x.dtype) * -1e4
                    * (1 - attention_mask[:, None, None, :].float()),
                position_ids=position_ids,
            )
            x = layer_out[0]

        x = self.norm(x)
        # Use last non-padding token
        last_token_idx = attention_mask.sum(dim=1) - 1
        last_hidden = x[torch.arange(x.size(0)), last_token_idx]
        return self.head(last_hidden)  # (batch, d_model)


def train_ar_sft(
    cfg: NLAConfig,
    rows: list[dict],
    seed_explanations: list[str],
    device: str,
) -> ActivationReconstructorModel:
    """
    Train the AR to reconstruct activation vectors from seed explanations.
    Loss: MSE on L2-normalised vectors (= 2*(1-cosine)).
    """
    print("[Stage 2] AR SFT ...")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=torch.float32, device_map=device
    )
    d_model = base.config.hidden_size
    cfg.d_model = d_model

    ar = ActivationReconstructorModel(base, d_model, cfg.ar_top_k_layers).to(device)
    # Freeze backbone, only train the head initially
    for p in ar.embed.parameters():
        p.requires_grad_(False)
    for p in ar.layers.parameters():
        p.requires_grad_(False)
    for p in ar.norm.parameters():
        p.requires_grad_(False)
    # head is trainable
    print(f"  AR trainable params: {sum(p.numel() for p in ar.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(ar.parameters(), lr=cfg.ar_sft_lr)
    total_steps = math.ceil(len(rows) / cfg.ar_sft_batch) * cfg.ar_sft_epochs

    ar.train()
    for epoch in range(cfg.ar_sft_epochs):
        perm = np.random.permutation(len(rows))
        epoch_loss = 0.0

        for b_start in range(0, len(rows), cfg.ar_sft_batch):
            idxs = perm[b_start : b_start + cfg.ar_sft_batch]
            exps = [seed_explanations[i] for i in idxs]
            targets = torch.stack([
                torch.tensor(rows[i]["activation_vector"], dtype=torch.float32)
                for i in idxs
            ]).to(device)
            targets = l2_norm(targets)

            enc = tok(
                exps,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)

            preds = ar(enc["input_ids"], enc["attention_mask"])
            preds = l2_norm(preds)

            loss = mse_norm(preds, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / max(1, len(rows) // cfg.ar_sft_batch)
        print(f"[Stage 2] Epoch {epoch+1}/{cfg.ar_sft_epochs}  avg_mse_norm={avg:.4f}")

    # Now unfreeze backbone for RL
    for p in ar.layers.parameters():
        p.requires_grad_(True)

    out_path = Path(cfg.out_dir) / "ar_sft.pt"
    torch.save(ar.state_dict(), out_path)
    print(f"[Stage 2] AR SFT checkpoint → {out_path}")
    del base
    torch.cuda.empty_cache()
    return ar


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 — Joint RL (GRPO for AV, supervised for AR)
# ══════════════════════════════════════════════════════════════════════════════

def av_generate_explanation(
    av: nn.Module,
    tok,
    row: dict,
    inj_tok_id: int,
    cfg: NLAConfig,
    device: str,
    do_sample: bool = True,
    temperature: float = 1.0,
) -> tuple[str, torch.Tensor]:
    """
    Run the AV forward, injecting the activation vector at the [ACTIVATION] slot.
    Returns (explanation_text, log_probs_tensor).
    """
    prompt = AV_INFERENCE_TEMPLATE.format(
        system=AV_SYSTEM,
        injection_token=INJECTION_TOKEN,
    )
    enc = tok(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"][0]

    embeds = av.get_input_embeddings()(input_ids.unsqueeze(0)).clone().detach()
    act_vec = torch.tensor(row["activation_vector"], dtype=torch.float32, device=device)
    act_vec = F.normalize(act_vec, dim=-1) * cfg.injection_scale
    inj_positions = (input_ids == inj_tok_id).nonzero(as_tuple=True)[0]
    if len(inj_positions):
        embeds[0, inj_positions[0].item(), :] = act_vec.to(embeds.dtype)

    with torch.no_grad():
        out = av.generate(
            inputs_embeds=embeds,
            max_new_tokens=cfg.av_max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            pad_token_id=tok.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    gen_ids = out.sequences[0][input_ids.shape[0]:]
    explanation = tok.decode(gen_ids, skip_special_tokens=True).strip()

    # Compute log-probs of generated tokens
    log_probs = torch.zeros(len(gen_ids), device=device)
    for step, (score, tok_id) in enumerate(zip(out.scores, gen_ids)):
        lp = F.log_softmax(score[0], dim=-1)
        log_probs[step] = lp[tok_id]

    return explanation, log_probs


def compute_grpo_loss(
    log_probs_list: list[torch.Tensor],
    rewards: list[float],
    ref_log_probs_list: list[torch.Tensor],
    kl_coeff: float = 0.05,
) -> torch.Tensor:
    """
    GRPO objective: maximise advantage-weighted log-probs minus KL penalty.
    Group size G = len(rewards).
    Advantage = (r - mean(r)) / (std(r) + 1e-8)
    """
    rewards_t = torch.tensor(rewards, dtype=torch.float32)
    mean_r = rewards_t.mean()
    std_r = rewards_t.std() + 1e-8
    advantages = (rewards_t - mean_r) / std_r

    total_loss = torch.tensor(0.0, requires_grad=True)
    for lp, ref_lp, adv in zip(log_probs_list, ref_log_probs_list, advantages):
        min_len = min(len(lp), len(ref_lp))
        lp = lp[:min_len]
        ref_lp = ref_lp[:min_len]
        seq_log_prob = lp.sum()
        kl = (ref_lp - lp).mean()
        total_loss = total_loss - (adv.item() * seq_log_prob - kl_coeff * kl)

    return total_loss / len(rewards)


def train_rl(
    cfg: NLAConfig,
    rows: list[dict],
    av: nn.Module,
    ar: ActivationReconstructorModel,
    device: str,
):
    """
    Joint RL loop:
      1. For each activation, sample G explanations from AV (GRPO group)
      2. Feed each explanation to AR, compute mse_norm reward = -mse_norm
      3. Update AV with GRPO loss
      4. Update AR with supervised MSE loss on the best explanation in the group
    """
    print("[Stage 3] Joint RL ...")
    tok = AutoTokenizer.from_pretrained(cfg.out_dir + "/av_sft")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    inj_ids = tok(INJECTION_TOKEN, add_special_tokens=False)["input_ids"]
    inj_tok_id = inj_ids[0]

    av_opt = torch.optim.AdamW(av.parameters(), lr=cfg.rl_lr_av)
    ar_opt = torch.optim.AdamW(ar.parameters(), lr=cfg.rl_lr_ar)

    perm = np.random.permutation(len(rows))
    step = 0
    ema_reward = None

    for step in range(cfg.rl_steps):
        idx = perm[step % len(perm)]
        row = rows[idx]

        target = l2_norm(
            torch.tensor(row["activation_vector"], dtype=torch.float32, device=device)
        )

        # ── Sample G explanations from AV ──
        group_exps = []
        group_lps = []
        group_ref_lps = []
        group_rewards = []

        for _ in range(cfg.rl_grpo_group_size):
            exp, lp = av_generate_explanation(
                av, tok, row, inj_tok_id, cfg, device,
                do_sample=True, temperature=1.0,
            )
            # Reference log-probs (AV in greedy / no-grad mode for KL baseline)
            _, ref_lp = av_generate_explanation(
                av, tok, row, inj_tok_id, cfg, device,
                do_sample=False, temperature=1.0,
            )
            group_exps.append(exp)
            group_lps.append(lp)
            group_ref_lps.append(ref_lp.detach())

            # Reward: AR reconstructs explanation → compare to target
            enc = tok(exp, return_tensors="pt", truncation=True, max_length=512).to(device)
            ar.eval()
            with torch.no_grad():
                pred = l2_norm(ar(enc["input_ids"], enc["attention_mask"]))
            ar.train()
            reward = -mse_norm(pred.unsqueeze(0), target.unsqueeze(0)).item()
            group_rewards.append(reward)

        # ── GRPO update for AV ──
        av_loss = compute_grpo_loss(
            group_lps, group_rewards, group_ref_lps, cfg.rl_kl_coeff
        )
        av_opt.zero_grad()
        av_loss.backward()
        torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
        av_opt.step()

        # ── Supervised update for AR using the best explanation ──
        best_idx = int(np.argmax(group_rewards))
        best_exp = group_exps[best_idx]
        enc = tok(best_exp, return_tensors="pt", truncation=True, max_length=512).to(device)
        pred = l2_norm(ar(enc["input_ids"], enc["attention_mask"]))
        ar_loss = mse_norm(pred, target.unsqueeze(0))
        ar_opt.zero_grad()
        ar_loss.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        ar_opt.step()

        mean_reward = float(np.mean(group_rewards))
        ema_reward = mean_reward if ema_reward is None else 0.95 * ema_reward + 0.05 * mean_reward
        if (step + 1) % 50 == 0 or step < 5:
            print(
                f"  [RL] step={step+1}/{cfg.rl_steps}  "
                f"reward_ema={ema_reward:.4f}  "
                f"av_loss={av_loss.item():.4f}  "
                f"ar_loss={ar_loss.item():.4f}  "
                f"best_exp={best_exp[:60]!r}"
            )

    # ── Save final checkpoints ──
    out_dir = Path(cfg.out_dir)
    av_path = out_dir / "av_final"
    ar_path = out_dir / "ar_final.pt"
    av.save_pretrained(av_path)
    tok.save_pretrained(av_path)
    torch.save(ar.state_dict(), ar_path)

    # Write nla_meta.yaml sidecar
    import yaml  # optional dep, graceful fallback
    meta = {
        "model_name": cfg.model_name,
        "target_layer": cfg.target_layer,
        "d_model": cfg.d_model,
        "injection_scale": cfg.injection_scale,
        "injection_token": INJECTION_TOKEN,
        "av_prompt_template": AV_INFERENCE_TEMPLATE,
        "ar_top_k_layers": cfg.ar_top_k_layers,
    }
    (av_path / "nla_meta.yaml").write_text(yaml.dump(meta))
    print(f"[Stage 3] Final AV → {av_path}")
    print(f"[Stage 3] Final AR → {ar_path}")
    print(f"[Stage 3] NLA meta → {av_path / 'nla_meta.yaml'}")


# ══════════════════════════════════════════════════════════════════════════════
# Inference helper — run a trained NLA on a single row
# ══════════════════════════════════════════════════════════════════════════════

def nla_explain(
    av_path: str,
    activation_vector: list[float],
    cfg: Optional[NLAConfig] = None,
    device: str = "cuda",
) -> str:
    """
    Convenience function: load a trained AV and explain one activation vector.

    Example:
        explanation = nla_explain("./nla_checkpoints/av_final", row["activation_vector"])
    """
    import yaml
    meta_path = Path(av_path) / "nla_meta.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(meta_path.read_text())
        injection_scale = meta.get("injection_scale", 40.0)
    else:
        injection_scale = 40.0

    tok = AutoTokenizer.from_pretrained(av_path)
    av = AutoModelForCausalLM.from_pretrained(
        av_path, torch_dtype=torch.bfloat16, device_map=device
    )
    av.eval()

    inj_ids = tok(INJECTION_TOKEN, add_special_tokens=False)["input_ids"]
    inj_tok_id = inj_ids[0]

    prompt = AV_INFERENCE_TEMPLATE.format(system=AV_SYSTEM, injection_token=INJECTION_TOKEN)
    enc = tok(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"][0]

    embeds = av.get_input_embeddings()(input_ids.unsqueeze(0)).clone()
    act_vec = torch.tensor(activation_vector, dtype=torch.float32, device=device)
    act_vec = F.normalize(act_vec, dim=-1) * injection_scale
    inj_positions = (input_ids == inj_tok_id).nonzero(as_tuple=True)[0]
    if len(inj_positions):
        embeds[0, inj_positions[0].item(), :] = act_vec.to(embeds.dtype)

    with torch.no_grad():
        out = av.generate(
            inputs_embeds=embeds,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )

    gen_ids = out[0][input_ids.shape[0]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Train NLA (AV + AR) from scratch on MathDial")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out-dir", default="./nla_checkpoints")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke-test", action="store_true",
                    help="Run 10 rows, minimal epochs — verifies the pipeline end-to-end")
    ap.add_argument("--skip-stage", nargs="*", type=int, default=[],
                    help="Skip stages e.g. --skip-stage 0 1  (if you have cached checkpoints)")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    cfg = NLAConfig(
        model_name=args.model,
        target_layer=args.layer,
        out_dir=args.out_dir,
        smoke_test=args.smoke_test,
    )

    max_rows = 10 if args.smoke_test else None
    print(f"Loading MathDial from {args.data} (max_rows={max_rows}) ...")
    records = parse_mathdial(args.data, max_rows=max_rows)
    print(f"Loaded {len(records)} conversations.")

    # ── Stage 0: Extract activations ──────────────────────────────────────────
    if 0 not in args.skip_stage:
        rows = extract_activations(cfg, records, args.device)
    else:
        cache_path = Path(cfg.out_dir) / cfg.activation_cache
        rows = pq.read_table(cache_path).to_pandas().to_dict(orient="records")
        print(f"[Stage 0] Skipped — loaded {len(rows)} rows from cache.")

    # ── Stage 1: AV SFT ───────────────────────────────────────────────────────
    if 1 not in args.skip_stage:
        # Load base model once for seed generation
        print("[Stage 1] Generating seed explanations ...")
        tok_seed = AutoTokenizer.from_pretrained(cfg.model_name)
        if tok_seed.pad_token is None:
            tok_seed.pad_token = tok_seed.eos_token
        seed_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=torch.bfloat16, device_map=args.device
        )
        seed_model.eval()

        seed_exps = generate_seed_explanations(
            rows, seed_model, tok_seed, args.device,
            max_new_tokens=cfg.av_max_new_tokens,
            batch_size=cfg.av_sft_batch,
        )
        del seed_model
        torch.cuda.empty_cache()

        av = train_av_sft(cfg, rows, seed_exps, args.device)
    else:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=torch.bfloat16, device_map=args.device
        )
        av = PeftModel.from_pretrained(base, Path(cfg.out_dir) / "av_sft")
        seed_exps = [""] * len(rows)   # placeholder; AR SFT will regenerate
        print(f"[Stage 1] Skipped — loaded AV from {cfg.out_dir}/av_sft")

    # ── Stage 2: AR SFT ───────────────────────────────────────────────────────
    if 2 not in args.skip_stage:
        # Re-generate explanations with the freshly trained AV for better AR targets
        tok_av = AutoTokenizer.from_pretrained(Path(cfg.out_dir) / "av_sft")
        if tok_av.pad_token is None:
            tok_av.pad_token = tok_av.eos_token
        inj_ids = tok_av(INJECTION_TOKEN, add_special_tokens=False)["input_ids"]
        inj_tok_id = inj_ids[0]
        print("[Stage 2] Re-generating explanations with trained AV for AR targets ...")
        av_exps = []
        av.eval()
        for row in tqdm(rows, desc="AV inference"):
            exp, _ = av_generate_explanation(
                av, tok_av, row, inj_tok_id, cfg, args.device, do_sample=False
            )
            av_exps.append(exp)
        ar = train_ar_sft(cfg, rows, av_exps, args.device)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=torch.float32, device_map=args.device
        )
        ar = ActivationReconstructorModel(base, base.config.hidden_size, cfg.ar_top_k_layers)
        ar.load_state_dict(torch.load(Path(cfg.out_dir) / "ar_sft.pt", map_location=args.device))
        ar = ar.to(args.device)
        print(f"[Stage 2] Skipped — loaded AR from {cfg.out_dir}/ar_sft.pt")

    # ── Stage 3: Joint RL ─────────────────────────────────────────────────────
    if 3 not in args.skip_stage:
        av.train()
        ar.train()
        train_rl(cfg, rows, av, ar, args.device)
    else:
        print("[Stage 3] Skipped.")

    print("\n✓ NLA training complete.")
    print(f"  AV checkpoint : {cfg.out_dir}/av_final")
    print(f"  AR checkpoint : {cfg.out_dir}/ar_final.pt")
    print(f"  NLA meta      : {cfg.out_dir}/av_final/nla_meta.yaml")
    print()
    print("To explain an activation vector:")
    print("  from train_nla_from_scratch import nla_explain")
    print(f"  explanation = nla_explain('{cfg.out_dir}/av_final', activation_vector)")


if __name__ == "__main__":
    main()
