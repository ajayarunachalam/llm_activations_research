"""
5_paper_numbers.py
══════════════════════════════════════════════════════════════════════════════
Produces EVERY quantitative value needed to fill the paper's [INSERT] and
[FILL IN] placeholders, from §4.2 (Dataset Statistics) through §5.5
(Pre-trained vs From-scratch NLA).

Inputs
──────
  --raw-data          path to train.jsonl (and optionally test.jsonl)
  --explanations      parquet produced by 2_verbalize.py  (≥1 condition)
  --results-csv       csv produced by 3_evaluate.py       (≥1 condition)
  --conditions        labels matching --explanations order, e.g. "pretrained scratch_sft scratch_rl"
  --out-dir           where to write all output CSVs + the master report

Each output file maps 1-to-1 with a paper table or figure:
  dataset_stats.csv          → §4.2  Table 2
  t1_t5_accuracy.csv         → §5.1  Table 3   (all conditions)
  t1_by_role.csv             → §5.1  T1 role breakdown
  t2_by_act.csv              → §5.1  T2 by dialog-act
  t3_by_correctness.csv      → §5.1  T3 by correctness class
  confabulation_stats.csv    → §5.2  Table 4
  theme_by_role.csv          → §5.3  Table 5 (role columns)
  theme_by_act.csv           → §5.3  Table 5 (dialog-act columns)
  eval_awareness.csv         → §5.4  Table 6
  condition_comparison.csv   → §5.5  Table 7
  paper_report.txt           → master copy-paste report (all numbers)

Usage (minimal — one condition, no test split)
──────────────────────────────────────────────
  python 5_paper_numbers.py \
      --raw-data data/train.jsonl \
      --explanations explanations_train.parquet \
      --results-csv  evaluation_results.csv \
      --conditions   pretrained \
      --out-dir      paper_numbers/

Usage (two conditions, train + test splits)
───────────────────────────────────────────
  python 5_paper_numbers.py \
      --raw-data       data/train.jsonl data/test.jsonl \
      --explanations   explanations_train.parquet explanations_train_scratch.parquet \
      --results-csv    eval_pretrained.csv eval_scratch.csv \
      --conditions     "Pre-trained NLA" "From-scratch NLA" \
      --out-dir        paper_numbers/
"""

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def ci95(series: pd.Series) -> float:
    """95 % Wilson-score confidence interval half-width for a binary series."""
    n = len(series)
    if n == 0:
        return float("nan")
    p = series.mean()
    z = 1.96
    return z * math.sqrt(p * (1 - p) / n)


def fmt(mean: float, ci: float) -> str:
    return f"{mean:.3f} ± {ci:.3f}"


def parse_mathdial(paths: list[str]) -> pd.DataFrame:
    """Load one or more jsonl files and return a flat DataFrame of conversations."""
    records = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def parse_turns(conv_str: str) -> list[dict]:
    turns = []
    for raw in str(conv_str).split("|EOM|"):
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


def load_results(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def valid_scores(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col].dropna()
    return s[s >= 0]


# ══════════════════════════════════════════════════════════════════════════════
# §4.2  Dataset Statistics  →  dataset_stats.csv
# ══════════════════════════════════════════════════════════════════════════════

def compute_dataset_stats(raw_df: pd.DataFrame) -> dict:
    """
    Computes every value in Table 2 (§4.2):
      - Total conversations
      - Train / Test split counts (if both provided)
      - Unique QIDs
      - Total turns, mean ± SD turns per conversation
      - Approximate vocabulary size
      - Self-correctness label distribution (%, absolute)
      - self-typical-confusion and self-typical-interactions distributions
      - Dialog-act distribution (top 10)
    """
    stats = {}

    stats["n_conversations"] = len(raw_df)
    stats["n_unique_qids"] = raw_df["qid"].nunique() if "qid" in raw_df.columns else "N/A"

    # Turn counts
    turn_counts = raw_df["conversation"].apply(lambda c: len(parse_turns(c)))
    stats["total_turns"] = int(turn_counts.sum())
    stats["mean_turns"] = round(turn_counts.mean(), 2)
    stats["sd_turns"] = round(turn_counts.std(), 2)
    stats["min_turns"] = int(turn_counts.min())
    stats["max_turns"] = int(turn_counts.max())

    # Vocabulary (rough token count from whitespace splitting)
    all_text = " ".join(raw_df["conversation"].astype(str))
    tokens = all_text.lower().split()
    stats["approx_vocab"] = len(set(tokens))
    stats["total_tokens_approx"] = len(tokens)

    # Self-correctness distribution
    if "self-correctness" in raw_df.columns:
        sc = raw_df["self-correctness"].fillna("Unknown")
        vc = sc.value_counts()
        total = len(raw_df)
        for label in ["Yes", "Yes, but I had to reveal the answer", "No"]:
            n = int(vc.get(label, 0))
            stats[f"self_correctness_{label}"] = f"{n}  ({100*n/total:.1f}%)"
    else:
        stats["self_correctness"] = "Column not found"

    # self-typical-confusion distribution
    for col_key, col_name in [
        ("self-typical-confusion", "self_typical_confusion"),
        ("self-typical-interactions", "self_typical_interactions"),
    ]:
        if col_key in raw_df.columns:
            vals = pd.to_numeric(raw_df[col_key], errors="coerce").dropna()
            stats[f"{col_name}_mean"] = round(vals.mean(), 2)
            stats[f"{col_name}_sd"] = round(vals.std(), 2)
            for v in [1, 2, 3, 4, 5]:
                n = int((vals == v).sum())
                stats[f"{col_name}_rating_{v}"] = f"{n}  ({100*n/len(vals):.1f}%)"

    # Dialog-act distribution (across all turns)
    all_turns = []
    for _, row in raw_df.iterrows():
        all_turns.extend(parse_turns(row["conversation"]))
    turns_df = pd.DataFrame(all_turns)
    if not turns_df.empty:
        da_counts = turns_df["dialog_act"].value_counts()
        stats["n_teacher_turns"] = int((turns_df["role"] == "Teacher").sum())
        stats["n_student_turns"] = int((turns_df["role"] == "Student").sum())
        stats["n_unique_dialog_acts"] = int((turns_df["dialog_act"] != "").sum() and
                                            turns_df["dialog_act"].nunique())
        for act, cnt in da_counts.head(10).items():
            stats[f"dialog_act_{act}"] = f"{cnt}  ({100*cnt/len(turns_df):.1f}%)"

    return stats


# ══════════════════════════════════════════════════════════════════════════════
# §5.1  Five-Task Accuracy  →  t1_t5_accuracy.csv, t1_by_role.csv,
#                              t2_by_act.csv, t3_by_correctness.csv
# ══════════════════════════════════════════════════════════════════════════════

TASKS = ["T1_role", "T2_dialog_act", "T3_correctness", "T4_confusion", "T5_profile"]
RANDOM_BASELINES = {
    "T1_role": 0.500,
    "T2_dialog_act": None,   # computed from data (1/K)
    "T3_correctness": 0.500,
    "T4_confusion": 0.500,
    "T5_profile": 0.500,
}


def task_accuracy(results_df: pd.DataFrame, condition_label: str) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        col = f"{task}_score"
        if col not in results_df.columns:
            rows.append({"condition": condition_label, "task": task,
                         "accuracy": float("nan"), "ci95": float("nan"), "n": 0})
            continue
        s = valid_scores(results_df, col)
        rows.append({
            "condition": condition_label,
            "task": task,
            "accuracy": round(s.mean(), 4) if len(s) else float("nan"),
            "ci95": round(ci95(s), 4) if len(s) else float("nan"),
            "n": len(s),
            "formatted": fmt(s.mean(), ci95(s)) if len(s) else "N/A",
        })
    return pd.DataFrame(rows)


def t1_by_role(results_df: pd.DataFrame, condition_label: str) -> pd.DataFrame:
    col = "T1_role_score"
    rows = []
    if col not in results_df.columns:
        return pd.DataFrame()
    for role in ["Teacher", "Student"]:
        s = valid_scores(results_df[results_df["role"] == role], col)
        rows.append({
            "condition": condition_label, "role": role,
            "accuracy": round(s.mean(), 4) if len(s) else float("nan"),
            "ci95": round(ci95(s), 4) if len(s) else float("nan"),
            "n": len(s),
        })
    return pd.DataFrame(rows)


def t2_by_act(results_df: pd.DataFrame, condition_label: str, top_k: int = 10) -> pd.DataFrame:
    col = "T2_dialog_act_score"
    if col not in results_df.columns or "dialog_act" not in results_df.columns:
        return pd.DataFrame()
    top_acts = results_df["dialog_act"].value_counts().head(top_k).index
    rows = []
    for act in top_acts:
        s = valid_scores(results_df[results_df["dialog_act"] == act], col)
        rows.append({
            "condition": condition_label, "dialog_act": act,
            "accuracy": round(s.mean(), 4) if len(s) else float("nan"),
            "ci95": round(ci95(s), 4) if len(s) else float("nan"),
            "n": len(s),
        })
    return pd.DataFrame(rows)


def t3_by_correctness(results_df: pd.DataFrame, condition_label: str) -> pd.DataFrame:
    col = "T3_correctness_score"
    sc_col = "self_correctness"
    if col not in results_df.columns or sc_col not in results_df.columns:
        return pd.DataFrame()
    rows = []
    for cls in results_df[sc_col].dropna().unique():
        s = valid_scores(results_df[results_df[sc_col] == cls], col)
        rows.append({
            "condition": condition_label, "correctness_class": cls,
            "accuracy": round(s.mean(), 4) if len(s) else float("nan"),
            "ci95": round(ci95(s), 4) if len(s) else float("nan"),
            "n": len(s),
        })
    return pd.DataFrame(rows)


def random_baseline_t2(results_df: pd.DataFrame) -> float:
    """1/K where K = number of unique dialog acts with non-null T2 scores."""
    if "dialog_act" not in results_df.columns:
        return float("nan")
    k = results_df[results_df["T2_dialog_act_score"].notna()]["dialog_act"].nunique()
    return round(1 / k, 4) if k > 0 else float("nan")


# ══════════════════════════════════════════════════════════════════════════════
# §5.2  Confabulation Analysis  →  confabulation_stats.csv
# ══════════════════════════════════════════════════════════════════════════════

def confabulation_stats(exp_df: pd.DataFrame, condition_label: str) -> pd.DataFrame:
    """
    For every turn compute:
      - n_novel_numbers: count of numbers in explanation absent from context
      - has_confab: whether ≥1 novel number
    Then aggregate by:
      - overall
      - role (Teacher / Student)
      - confusion level (self_typical_confusion ≥4 vs ≤2)
    """
    rows = []
    for _, row in exp_df.iterrows():
        exp_nums = set(re.findall(r"\b\d+\.?\d*\b", str(row.get("nla_explanation", ""))))
        ctx = str(row.get("question", "")) + " " + str(row.get("text", ""))
        ctx_nums = set(re.findall(r"\b\d+\.?\d*\b", ctx))
        novel = exp_nums - ctx_nums
        rows.append({
            "qid": row.get("qid"),
            "role": row.get("role"),
            "n_novel": len(novel),
            "has_confab": int(len(novel) > 0),
            "self_typical_confusion": pd.to_numeric(
                row.get("self_typical_confusion", float("nan")), errors="coerce"),
        })
    df = pd.DataFrame(rows)

    result_rows = []
    for label, mask in [
        ("Overall", pd.Series([True] * len(df))),
        ("Teacher turns", df["role"] == "Teacher"),
        ("Student turns", df["role"] == "Student"),
        ("High-confusion (≥4)", df["self_typical_confusion"] >= 4),
        ("Low-confusion (≤2)", df["self_typical_confusion"] <= 2),
    ]:
        sub = df[mask]
        if len(sub) == 0:
            continue
        result_rows.append({
            "condition": condition_label,
            "group": label,
            "n_turns": len(sub),
            "mean_novel_numbers": round(sub["n_novel"].mean(), 3),
            "sd_novel_numbers": round(sub["n_novel"].std(), 3),
            "pct_turns_with_confab": round(100 * sub["has_confab"].mean(), 1),
        })
    return pd.DataFrame(result_rows)


# ══════════════════════════════════════════════════════════════════════════════
# §5.3  Pedagogical Theme Analysis  →  theme_by_role.csv, theme_by_act.csv
# ══════════════════════════════════════════════════════════════════════════════

THEMES = {
    "confusion":      ["confus", "misunderstand", "mistake", "error", "incorrect"],
    "guidance":       ["guid", "hint", "scaffold", "prompt", "lead", "suggest"],
    "metacognition":  ["think", "reason", "strateg", "approach", "plan"],
    "affect":         ["frustrat", "discourag", "motivat", "confident", "anxious"],
    "correctness":    ["correct", "right answer", "solved", "accurate"],
    "number_sense":   ["calculat", "arithmetic", "number", "digit", "fraction"],
}


def theme_analysis(exp_df: pd.DataFrame, condition_label: str, top_acts: int = 6):
    """
    Returns two DataFrames:
      by_role  — mean theme prevalence per role
      by_act   — mean theme prevalence per top-N dialog acts
    """
    records = []
    for _, row in exp_df.iterrows():
        exp = str(row.get("nla_explanation", "")).lower()
        rec = {
            "role": row.get("role"),
            "dialog_act": row.get("dialog_act", ""),
        }
        for theme, kws in THEMES.items():
            rec[f"theme_{theme}"] = int(any(k in exp for k in kws))
        records.append(rec)

    df = pd.DataFrame(records)
    theme_cols = [f"theme_{t}" for t in THEMES]

    # by role
    by_role = (df.groupby("role")[theme_cols]
                 .mean()
                 .round(3)
                 .reset_index()
                 .assign(condition=condition_label))

    # by dialog act (top N most frequent acts)
    top_act_list = df["dialog_act"].value_counts().head(top_acts).index
    by_act = (df[df["dialog_act"].isin(top_act_list)]
                .groupby("dialog_act")[theme_cols]
                .mean()
                .round(3)
                .reset_index()
                .assign(condition=condition_label))

    return by_role, by_act


# ══════════════════════════════════════════════════════════════════════════════
# §5.4  Eval-Awareness  →  eval_awareness.csv
# ══════════════════════════════════════════════════════════════════════════════

EVAL_KEYWORDS = [
    "test", "evaluat", "assess", "monitor", "observed", "experiment",
    "benchmark", "graded", "scored", "being watched",
]


def eval_awareness_rate(exp_df: pd.DataFrame, condition_label: str) -> dict:
    """
    Computes:
      - Overall eval-awareness rate (fraction of turns with ≥1 keyword match)
      - Rate by role
      - Rate on 'rewritten' proxy (turns where dialog_act == "" — less formal register)
    """
    hits = exp_df["nla_explanation"].apply(
        lambda e: int(any(k in str(e).lower() for k in EVAL_KEYWORDS))
    )
    exp_df = exp_df.copy()
    exp_df["eval_hit"] = hits

    result = {"condition": condition_label}
    result["overall_rate"] = round(hits.mean(), 4)
    result["overall_n"] = len(hits)
    result["overall_ci95"] = round(ci95(hits), 4)

    for role in ["Teacher", "Student"]:
        sub = exp_df[exp_df["role"] == role]["eval_hit"]
        result[f"{role.lower()}_rate"] = round(sub.mean(), 4) if len(sub) else float("nan")
        result[f"{role.lower()}_n"] = len(sub)

    # Proxy for "less formal / rewritten" register: turns with no dialog-act annotation
    informal = exp_df[exp_df["dialog_act"] == ""]["eval_hit"]
    result["informal_proxy_rate"] = round(informal.mean(), 4) if len(informal) else float("nan")
    result["informal_proxy_n"] = len(informal)
    result["informal_proxy_ci95"] = round(ci95(informal), 4) if len(informal) else float("nan")

    return result


# ══════════════════════════════════════════════════════════════════════════════
# §4.5  Activation corpus stats  (from explanations parquet)
# ══════════════════════════════════════════════════════════════════════════════

def activation_corpus_stats(exp_df: pd.DataFrame, condition_label: str) -> dict:
    stats = {"condition": condition_label}
    stats["n_activation_rows"] = len(exp_df)
    stats["n_unique_conversations"] = exp_df["qid"].nunique() if "qid" in exp_df.columns else "N/A"
    if "activation_vector" in exp_df.columns:
        # Infer d_model from first row
        first = exp_df["activation_vector"].iloc[0]
        if isinstance(first, list):
            stats["d_model"] = len(first)
        else:
            stats["d_model"] = "see parquet schema"
    else:
        stats["d_model"] = "N/A (vector not stored in explanations parquet)"
    if "layer" in exp_df.columns:
        stats["layer"] = int(exp_df["layer"].iloc[0])
    return stats


# ══════════════════════════════════════════════════════════════════════════════
# Master report builder
# ══════════════════════════════════════════════════════════════════════════════

def build_report(
    ds_stats: dict,
    all_acc: pd.DataFrame,
    t1_role: pd.DataFrame,
    t2_act: pd.DataFrame,
    t3_corr: pd.DataFrame,
    confab: pd.DataFrame,
    theme_role: pd.DataFrame,
    theme_act: pd.DataFrame,
    eval_aw: list[dict],
    act_stats: list[dict],
    conditions: list[str],
) -> str:
    lines = []

    def section(title):
        lines.append("")
        lines.append("=" * 70)
        lines.append(title)
        lines.append("=" * 70)

    # ── §4.2 Dataset Statistics ─────────────────────────────────────────────
    section("§4.2  TABLE 2 — Dataset Statistics")
    for k, v in ds_stats.items():
        lines.append(f"  {k:<45s}: {v}")

    # ── §4.5 Activation Corpus ──────────────────────────────────────────────
    section("§4.5  Activation Corpus Stats (per condition)")
    for s in act_stats:
        lines.append(f"\n  Condition: {s['condition']}")
        for k, v in s.items():
            if k != "condition":
                lines.append(f"    {k:<40s}: {v}")

    # ── §5.1 Table 3: Task Accuracy ─────────────────────────────────────────
    section("§5.1  TABLE 3 — Five-Task Accuracy (mean ± 95% CI)")
    if not all_acc.empty:
        pivot = all_acc.pivot(index="task", columns="condition", values="formatted")
        lines.append(pivot.to_string())

    lines.append("")
    lines.append("  RANDOM BASELINES:")
    for task, base in RANDOM_BASELINES.items():
        if base is not None:
            lines.append(f"    {task}: {base}")
        else:
            lines.append(f"    {task}: 1/K (K = number of unique dialog acts) — see t2_by_act.csv")

    # ── §5.1 T1 by role ─────────────────────────────────────────────────────
    section("§5.1  T1 Role Accuracy by Actual Role")
    if not t1_role.empty:
        lines.append(t1_role.to_string(index=False))

    # ── §5.1 T2 by dialog act ───────────────────────────────────────────────
    section("§5.1  T2 Dialog-Act Accuracy by Act (top acts)")
    if not t2_act.empty:
        lines.append(t2_act.to_string(index=False))

    # ── §5.1 T3 by correctness class ────────────────────────────────────────
    section("§5.1  T3 Correctness Accuracy by Self-Correctness Class")
    if not t3_corr.empty:
        lines.append(t3_corr.to_string(index=False))

    # ── §5.2 Table 4: Confabulation ─────────────────────────────────────────
    section("§5.2  TABLE 4 — Confabulation Rates")
    if not confab.empty:
        lines.append(confab.to_string(index=False))

    # ── §5.3 Table 5: Pedagogical Themes ────────────────────────────────────
    section("§5.3  TABLE 5A — Pedagogical Theme Prevalence by Role")
    if not theme_role.empty:
        lines.append(theme_role.to_string(index=False))

    section("§5.3  TABLE 5B — Pedagogical Theme Prevalence by Dialog Act")
    if not theme_act.empty:
        lines.append(theme_act.to_string(index=False))

    # ── §5.4 Table 6: Eval Awareness ────────────────────────────────────────
    section("§5.4  TABLE 6 — Eval-Awareness Rates")
    for e in eval_aw:
        lines.append(f"\n  Condition: {e['condition']}")
        for k, v in e.items():
            if k != "condition":
                lines.append(f"    {k:<40s}: {v}")

    # ── §5.5 Table 7: Condition Comparison ──────────────────────────────────
    section("§5.5  TABLE 7 — Condition Comparison (all tasks)")
    if not all_acc.empty:
        pivot7 = all_acc.pivot(index="task", columns="condition", values="formatted")
        lines.append(pivot7.to_string())

    lines.append("")
    lines.append("=" * 70)
    lines.append("END OF REPORT — paste values into paper tables")
    lines.append("=" * 70)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Produce all quantitative paper numbers from §4.2 through §5.5"
    )
    ap.add_argument("--raw-data", nargs="+", required=True,
                    help="train.jsonl and/or test.jsonl")
    ap.add_argument("--explanations", nargs="+", required=True,
                    help="One explanations parquet per condition (from 2_verbalize.py)")
    ap.add_argument("--results-csv", nargs="+", required=True,
                    help="One evaluation CSV per condition (from 3_evaluate.py)")
    ap.add_argument("--conditions", nargs="+",
                    help="Human-readable label per condition (must match --explanations order)")
    ap.add_argument("--out-dir", default="paper_numbers",
                    help="Directory for output CSVs and report")
    args = ap.parse_args()

    n_cond = len(args.explanations)
    if len(args.results_csv) != n_cond:
        raise ValueError("--explanations and --results-csv must have the same number of entries")
    conditions = args.conditions if args.conditions else [f"condition_{i}" for i in range(n_cond)]
    if len(conditions) != n_cond:
        raise ValueError("--conditions length must match --explanations length")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load raw data ──────────────────────────────────────────────────────
    print("Loading raw MathDial data ...")
    raw_df = parse_mathdial(args.raw_data)
    print(f"  {len(raw_df)} conversations loaded.")

    # ── §4.2  Dataset stats ────────────────────────────────────────────────
    print("Computing dataset statistics (§4.2) ...")
    ds_stats = compute_dataset_stats(raw_df)
    pd.DataFrame([ds_stats]).T.rename(columns={0: "value"}).to_csv(
        out / "dataset_stats.csv"
    )
    print(f"  Saved → {out/'dataset_stats.csv'}")

    # ── Per-condition computations ─────────────────────────────────────────
    all_acc_frames = []
    all_t1_role = []
    all_t2_act = []
    all_t3_corr = []
    all_confab = []
    all_theme_role = []
    all_theme_act = []
    all_eval_aw = []
    all_act_stats = []

    for i, (exp_path, res_path, cond) in enumerate(
        zip(args.explanations, args.results_csv, conditions)
    ):
        print(f"\nProcessing condition '{cond}' ...")

        # Load
        exp_df = pq.read_table(exp_path).to_pandas()
        res_df = load_results(res_path)

        # Merge explanations metadata into results where needed for conditioning
        # (results csv already has role, dialog_act etc. from 3_evaluate.py)

        print(f"  {len(exp_df)} explanation rows loaded.")
        print(f"  {len(res_df)} evaluation rows loaded.")

        # §4.5
        act_s = activation_corpus_stats(exp_df, cond)
        all_act_stats.append(act_s)

        # §5.1 task accuracy
        acc = task_accuracy(res_df, cond)
        all_acc_frames.append(acc)

        r2 = random_baseline_t2(res_df)
        print(f"  T2 random baseline (1/K): {r2}")

        all_t1_role.append(t1_by_role(res_df, cond))
        all_t2_act.append(t2_by_act(res_df, cond))
        all_t3_corr.append(t3_by_correctness(res_df, cond))

        # §5.2 confabulation
        all_confab.append(confabulation_stats(exp_df, cond))

        # §5.3 themes
        tr, ta = theme_analysis(exp_df, cond)
        all_theme_role.append(tr)
        all_theme_act.append(ta)

        # §5.4 eval awareness
        all_eval_aw.append(eval_awareness_rate(exp_df, cond))

    # ── Concatenate and save ───────────────────────────────────────────────
    all_acc  = pd.concat(all_acc_frames,  ignore_index=True) if all_acc_frames  else pd.DataFrame()
    t1_role  = pd.concat(all_t1_role,     ignore_index=True) if all_t1_role     else pd.DataFrame()
    t2_act   = pd.concat(all_t2_act,      ignore_index=True) if all_t2_act      else pd.DataFrame()
    t3_corr  = pd.concat(all_t3_corr,     ignore_index=True) if all_t3_corr     else pd.DataFrame()
    confab   = pd.concat(all_confab,      ignore_index=True) if all_confab      else pd.DataFrame()
    t_role   = pd.concat(all_theme_role,  ignore_index=True) if all_theme_role  else pd.DataFrame()
    t_act    = pd.concat(all_theme_act,   ignore_index=True) if all_theme_act   else pd.DataFrame()

    for df_, fname in [
        (all_acc,  "t1_t5_accuracy.csv"),
        (t1_role,  "t1_by_role.csv"),
        (t2_act,   "t2_by_act.csv"),
        (t3_corr,  "t3_by_correctness.csv"),
        (confab,   "confabulation_stats.csv"),
        (t_role,   "theme_by_role.csv"),
        (t_act,    "theme_by_act.csv"),
        (pd.DataFrame(all_eval_aw), "eval_awareness.csv"),
        (pd.DataFrame(all_act_stats), "activation_corpus_stats.csv"),
    ]:
        df_.to_csv(out / fname, index=False)
        print(f"  Saved → {out / fname}")

    # ── Master report ──────────────────────────────────────────────────────
    report = build_report(
        ds_stats, all_acc, t1_role, t2_act, t3_corr,
        confab, t_role, t_act, all_eval_aw, all_act_stats, conditions
    )
    report_path = out / "paper_report.txt"
    report_path.write_text(report)
    print(f"\nMaster report → {report_path}")
    print(report)


if __name__ == "__main__":
    main()
