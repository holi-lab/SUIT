"""Precompute ZSRE neighborhood sequence targets with a reference model.

Usage:
    python -m scripts.build_zsre_seq_cache \\
        --ref_model Qwen/Qwen2.5-7B-Instruct \\
        --output data/zsre/qwen2.5/ref_tok4.json \\
        --token_count 4

The resulting JSON is consumed by ``--zsre_neighborhood_seq_targets_path`` in
``experiments.evaluate`` for reproducible zsRE neighborhood evaluation.
"""

import json
import random
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow direct execution (python scripts/build_zsre_seq_cache.py ...) by ensuring
# the project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dsets import MENDQADataset  # noqa: E402
from util.globals import DATA_DIR  # noqa: E402


def _select_records(
    records: List[Dict[str, Any]],
    dataset_size_limit: Optional[int],
    shuffle: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    if shuffle:
        rng = random.Random(seed)
        if dataset_size_limit is not None:
            return rng.sample(records, min(dataset_size_limit, len(records)))
        shuffled = records.copy()
        rng.shuffle(shuffled)
        return shuffled
    if dataset_size_limit is not None:
        return records[:dataset_size_limit]
    return records


def _format_base_prompt(record: Dict[str, Any]) -> str:
    neighborhood_prompts = record.get("neighborhood_prompts", [])
    if not neighborhood_prompts:
        return ""
    first_prompt = neighborhood_prompts[0]["prompt"]
    if "?" in first_prompt:
        base_prompt = first_prompt.split("?")[0] + "?"
    else:
        base_prompt = first_prompt
    if base_prompt.startswith("nq question: "):
        base_prompt = base_prompt[len("nq question: "):]
    return base_prompt.format(record["requested_rewrite"]) if "{" in base_prompt else base_prompt


def compute_reference_tokens(
    model_name: str,
    output_path: Path,
    dataset_size_limit: Optional[int],
    shuffle: bool,
    seed: int,
    token_count: int,
) -> None:
    if token_count <= 0:
        raise ValueError("token_count must be >= 1")

    print(f"[ZSRE-REF] Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name).cuda().eval()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds_full = MENDQADataset(DATA_DIR, tok=tok, size=None)
    records_all = [ds_full[i] for i in range(len(ds_full))]
    records = _select_records(records_all, dataset_size_limit, shuffle, seed)

    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    total_tokens = 0

    with torch.no_grad():
        for rec in records:
            base_prompt = _format_base_prompt(rec)
            if not base_prompt:
                print(f"[ZSRE-REF] case_id={rec.get('case_id', '?')} skip: no neighborhood_prompts")
                continue

            enc = tok([base_prompt], return_tensors="pt").to(device)
            input_len = enc["input_ids"].shape[1]
            pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

            generated = model.generate(
                **enc,
                max_new_tokens=token_count,
                do_sample=False,
                pad_token_id=pad_token_id,
            )
            gen_ids = generated[0, input_len: input_len + token_count].tolist()
            gen_tokens = [tok.decode([tid]) for tid in gen_ids]

            results.append(
                {
                    "case_id": rec.get("case_id"),
                    "base_prompt": base_prompt,
                    "token_count": token_count,
                    "neighborhood_seq_targets": gen_ids,
                    "neighborhood_seq_targets_decoded": gen_tokens,
                }
            )
            total_tokens += len(gen_ids)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(
        f"[ZSRE-REF] Saved {len(results)} records "
        f"({total_tokens} tokens) to {output_path}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Precompute ZSRE neighborhood_seq_targets using a reference model."
    )
    parser.add_argument(
        "--ref_model",
        required=True,
        help="Reference model name or path (e.g., meta-llama/Meta-Llama-3-8B-Instruct).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path to save precomputed tokens.",
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Limit dataset size (default: full dataset).",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle records before selecting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffle.",
    )
    parser.add_argument(
        "--token_count",
        type=int,
        default=4,
        help="Number of tokens to generate for neighborhood_seq_targets.",
    )
    args = parser.parse_args()

    compute_reference_tokens(
        model_name=args.ref_model,
        output_path=Path(args.output),
        dataset_size_limit=args.dataset_size_limit,
        shuffle=args.shuffle,
        seed=args.seed,
        token_count=args.token_count,
    )
