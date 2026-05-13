"""
Step 2: Verbalize activations with the NLA Activation Verbalizer (AV).

For each row in the activations parquet, we call the AV (served via SGLang)
and store the natural-language explanation alongside all metadata.

Prerequisites:
    # Serve the AV (in a separate terminal):
    python -m sglang.launch_server \
        --model-path kitft/nla-qwen2.5-7b-L20-av \
        --port 30000 --disable-radix-cache

Usage:
    pip install httpx orjson pyyaml pyarrow tqdm
    python 2_verbalize.py \
        --av-model kitft/nla-qwen2.5-7b-L20-av \
        --sglang-url http://localhost:30000 \
        --in-parquet activations_train.parquet \
        --out-parquet explanations_train.parquet
"""

import argparse, asyncio, json
from pathlib import Path

import httpx
import orjson
import yaml
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# ── NLA prompt template helpers ───────────────────────────────────────────────

def load_nla_meta(av_model_path: str) -> dict:
    """
    Load the nla_meta.yaml sidecar from the HF Hub or local path.
    Falls back to sensible defaults for Qwen2.5-7B L20.
    """
    try:
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(av_model_path, "nla_meta.yaml")
        with open(local) as f:
            return yaml.safe_load(f)
    except Exception:
        # Defaults from the paper / repo README for Qwen2.5-7B L20
        return {
            "injection_scale": 40.0,
            "prompt_template": (
                "<|im_start|>system\nYou are an interpretability assistant. "
                "Given an activation vector from a language model, describe what "
                "information it likely encodes about the model's current context "
                "and reasoning state.<|im_end|>\n"
                "<|im_start|>user\n[ACTIVATION]<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
        }


async def verbalize_batch(
    client: httpx.AsyncClient,
    sglang_url: str,
    activation_vectors: list[list[float]],
    meta: dict,
    max_new_tokens: int = 300,
    concurrency: int = 8,
) -> list[str]:
    """
    Send activation vectors to a running SGLang AV server and collect explanations.
    Uses input_embeds injection as described in the NLA repo.
    """
    sem = asyncio.Semaphore(concurrency)
    results = [""] * len(activation_vectors)

    async def _one(idx: int, vec: list[float]):
        async with sem:
            payload = {
                "model": "default",
                "input_embeds_activation": {
                    "vector": vec,
                    "injection_scale": meta.get("injection_scale", 40.0),
                },
                "prompt": meta.get("prompt_template", ""),
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
            }
            resp = await client.post(
                f"{sglang_url}/v1/completions",
                content=orjson.dumps(payload),
                headers={"Content-Type": "application/json"},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            results[idx] = data["choices"][0]["text"]

    await asyncio.gather(*[_one(i, v) for i, v in enumerate(activation_vectors)])
    return results


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--av-model", default="kitft/nla-qwen2.5-7b-L20-av")
    ap.add_argument("--sglang-url", default="http://localhost:30000")
    ap.add_argument("--in-parquet", default="activations_train.parquet")
    ap.add_argument("--out-parquet", default="explanations_train.parquet")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8,
                    help="Max simultaneous requests to SGLang")
    args = ap.parse_args()

    meta = load_nla_meta(args.av_model)
    print(f"NLA meta: injection_scale={meta.get('injection_scale')}")

    table = pq.read_table(args.in_parquet)
    df = table.to_pydict()
    n = len(df["activation_vector"])
    print(f"Loaded {n} activation rows from {args.in_parquet}")

    explanations = []
    with httpx.AsyncClient() as client:
        for start in tqdm(range(0, n, args.batch_size), desc="verbalizing"):
            batch = df["activation_vector"][start : start + args.batch_size]
            exps = asyncio.run(
                verbalize_batch(
                    client,
                    args.sglang_url,
                    batch,
                    meta,
                    max_new_tokens=args.max_new_tokens,
                    concurrency=args.concurrency,
                )
            )
            explanations.extend(exps)

    # Add explanations column and write out
    out_dict = {k: v for k, v in df.items() if k != "activation_vector"}
    out_dict["nla_explanation"] = explanations

    print(f"Writing {len(explanations)} explanations → {args.out_parquet}")
    pq.write_table(pa.table(out_dict), args.out_parquet)
    print("Done.")


if __name__ == "__main__":
    main()
