"""
Step 4: Qualitative analysis helpers — browse and analyse NLA explanations
on MathDial conversations.

Run interactively (Jupyter) or as a script:
    python 4_analyse.py --in-parquet explanations_train.parquet \
                        --results-csv evaluation_results.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


# ── display helpers ──────────────────────────────────────────────────────────

def show_conversation_with_explanations(df: pd.DataFrame, qid: str):
    """Print all turns for a conversation alongside their NLA explanations."""
    sub = df[df["qid"] == qid].sort_values("turn_idx")
    if sub.empty:
        print(f"No rows found for qid={qid}")
        return

    row0 = sub.iloc[0]
    print("=" * 80)
    print(f"QID: {qid}")
    print(f"Problem: {row0['question']}")
    print(f"Ground truth: {row0['ground_truth']}")
    print(f"Student incorrect solution: {row0['student_incorrect_solution']}")
    print(f"Student profile: {row0['student_profile']}")
    print(f"Teacher confusion: {row0['teacher_described_confusion']}")
    print(f"Self-correctness: {row0['self_correctness']}")
    print("=" * 80)

    for _, row in sub.iterrows():
        role = row["role"]
        act = f" ({row['dialog_act']})" if row["dialog_act"] else ""
        print(f"\n[Turn {row['turn_idx']}] {role}{act}")
        print(f"  TEXT: {row['text']}")
        print(f"  NLA : {row['nla_explanation']}")
        print("-" * 60)


def confabulation_audit(df: pd.DataFrame, n: int = 20):
    """
    Surface likely confabulations: NLA explanations that mention specific
    numbers or names not present in the conversation text.
    Heuristic: extract numbers from explanation and check if any appear
    in the utterance text.
    """
    import re
    rows = []
    for _, row in df.iterrows():
        exp_nums = set(re.findall(r"\b\d+\.?\d*\b", row["nla_explanation"]))
        ctx_nums = set(re.findall(r"\b\d+\.?\d*\b", row["question"] + row["text"]))
        novel = exp_nums - ctx_nums
        rows.append({
            "qid": row["qid"],
            "turn_idx": row["turn_idx"],
            "role": row["role"],
            "text": row["text"][:80],
            "explanation_snippet": row["nla_explanation"][:120],
            "novel_numbers": sorted(novel),
            "n_novel": len(novel),
        })
    audit_df = pd.DataFrame(rows).sort_values("n_novel", ascending=False)
    return audit_df.head(n)


def pedagogical_theme_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count how often key pedagogical themes appear in NLA explanations,
    broken down by role and dialog act.
    """
    themes = {
        "confusion": ["confus", "misunderstand", "mistake", "error", "incorrect"],
        "guidance": ["guid", "hint", "scaffold", "prompt", "lead", "suggest"],
        "metacognition": ["think", "reason", "strateg", "approach", "plan"],
        "affect": ["frustrat", "discourag", "motivat", "confident", "anxious"],
        "correctness": ["correct", "right answer", "solved", "accurate"],
        "number_sense": ["calculat", "arithmetic", "number", "digit", "fraction"],
    }

    records = []
    for _, row in df.iterrows():
        exp = row["nla_explanation"].lower()
        record = {
            "qid": row["qid"],
            "turn_idx": row["turn_idx"],
            "role": row["role"],
            "dialog_act": row["dialog_act"],
        }
        for theme, keywords in themes.items():
            record[f"theme_{theme}"] = int(any(k in exp for k in keywords))
        records.append(record)

    result = pd.DataFrame(records)
    print("\n── Theme prevalence by role ──")
    theme_cols = [c for c in result.columns if c.startswith("theme_")]
    print(result.groupby("role")[theme_cols].mean().round(3).to_string())
    print("\n── Theme prevalence by dialog act (top 10 acts) ──")
    top_acts = result["dialog_act"].value_counts().head(10).index
    print(result[result["dialog_act"].isin(top_acts)]
          .groupby("dialog_act")[theme_cols].mean().round(3).to_string())
    return result


def find_eval_awareness_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Surface turns where the NLA explanation suggests the model suspects it
    is in an evaluation — the 'unverbalized eval awareness' finding from
    the NLA paper. Returns rows sorted by signal strength.
    """
    eval_keywords = [
        "test", "evaluat", "assess", "monitor", "observed", "experiment",
        "benchmark", "graded", "scored", "being watched",
    ]
    rows = []
    for _, row in df.iterrows():
        exp = row["nla_explanation"].lower()
        hits = [k for k in eval_keywords if k in exp]
        rows.append({
            "qid": row["qid"],
            "turn_idx": row["turn_idx"],
            "role": row["role"],
            "text": row["text"][:80],
            "explanation": row["nla_explanation"][:200],
            "eval_keywords_hit": hits,
            "signal_strength": len(hits),
        })
    return (pd.DataFrame(rows)
            .query("signal_strength > 0")
            .sort_values("signal_strength", ascending=False))


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-parquet", default="explanations_train.parquet")
    ap.add_argument("--results-csv", default=None)
    ap.add_argument("--show-qid", default=None,
                    help="Print full conversation with NLA explanations for this qid")
    args = ap.parse_args()

    df = pq.read_table(args.in_parquet).to_pandas()
    print(f"Loaded {len(df)} rows. Unique conversations: {df['qid'].nunique()}")

    if args.show_qid:
        show_conversation_with_explanations(df, args.show_qid)
        return

    # Default: run all analyses
    print("\n" + "=" * 60)
    print("CONFABULATION AUDIT (explanations with novel numbers)")
    print("=" * 60)
    audit = confabulation_audit(df, n=10)
    print(audit[["qid", "turn_idx", "role", "text",
                 "novel_numbers", "explanation_snippet"]].to_string(index=False))

    print("\n" + "=" * 60)
    print("PEDAGOGICAL THEME ANALYSIS")
    print("=" * 60)
    _ = pedagogical_theme_counts(df)

    print("\n" + "=" * 60)
    print("UNVERBALIZED EVAL AWARENESS SIGNALS")
    print("=" * 60)
    eval_df = find_eval_awareness_signals(df)
    if eval_df.empty:
        print("No eval-awareness signals found.")
    else:
        print(f"Found {len(eval_df)} turns with eval-awareness keywords.")
        print(eval_df[["qid", "turn_idx", "role",
                        "eval_keywords_hit", "explanation"]].head(10).to_string(index=False))

    if args.results_csv and Path(args.results_csv).exists():
        res = pd.read_csv(args.results_csv)
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        score_cols = [c for c in res.columns if c.endswith("_score")]
        for col in score_cols:
            valid = res[col].dropna()
            valid = valid[valid >= 0]
            print(f"  {col:30s}: {valid.mean():.3f}  (n={len(valid)})")

    # Show a random conversation as an example
    sample_qid = df["qid"].sample(1).iloc[0]
    print(f"\n{'='*60}\nSAMPLE CONVERSATION (qid={sample_qid})\n{'='*60}")
    show_conversation_with_explanations(df, sample_qid)


if __name__ == "__main__":
    main()
