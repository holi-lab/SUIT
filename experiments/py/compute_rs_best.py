#!/usr/bin/env python3
import json
import argparse
import os
from typing import List, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.py.eval_utils_counterfact import rs_probability_topk


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def compute_and_inject_rs_best(
    model_name: str,
    dataset_path: str,
    inplace: bool = True,
    device: str = "cuda",
    overwrite: bool = False,
    convert_only: bool = False,
) -> int:
    device_obj = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device_obj)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.pad_token = tok.eos_token

    data = load_json(dataset_path)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a list of records")

    updated = 0
    for rec in data:
        try:
            rel = rec.get("relation_specific_prompts")
            if not isinstance(rel, list) or len(rel) == 0:
                continue
            rs_best = rec.get("rs_best")
            # convert_only: turn legacy integer rs_best lists into decoded strings.
            if convert_only and isinstance(rs_best, list) and rs_best and isinstance(rs_best[0], int):
                rec["rs_best"] = [tok.decode([int(x)]) for x in rs_best]
                updated += 1
                continue

            if overwrite:
                _, _, new_best = rs_probability_topk(model, tok, rel)
                rec["rs_best"] = [tok.decode([int(x)]) for x in new_best]
                updated += 1
            else:
                if not (isinstance(rs_best, list) and len(rs_best) == len(rel)):
                    _, _, new_best = rs_probability_topk(model, tok, rel)
                    rec["rs_best"] = [tok.decode([int(x)]) for x in new_best]
                    updated += 1
        except Exception as e:
            cid = rec.get("case_id", "?")
            print(f"[rs_best] Warning: failed for case_id={cid}: {e}")

    if inplace:
        bak = dataset_path + ".bak"
        if not os.path.exists(bak):
            try:
                with open(dataset_path, "r", encoding="utf-8") as rf, open(bak, "w", encoding="utf-8") as wf:
                    wf.write(rf.read())
            except Exception:
                pass
        save_json(dataset_path, data)
    else:
        out = dataset_path.replace(".json", "_with_rs_best.json")
        save_json(out, data)
        print(f"[rs_best] Wrote output to {out}")

    return updated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True, help="HF model path/name to use for rs_best")
    ap.add_argument("--dataset_path", required=True, help="JSON dataset path to update")
    ap.add_argument("--no_inplace", action="store_true", help="Write to *_with_rs_best.json instead of overwriting")
    ap.add_argument("--device", default="cuda", help="Device spec, e.g., cuda, cuda:1, or cpu")
    ap.add_argument("--overwrite", action="store_true", help="Recompute and replace rs_best even if it exists")
    ap.add_argument("--convert_only", action="store_true", help="Only convert existing integer rs_best to decoded strings")
    args = ap.parse_args()

    updated = compute_and_inject_rs_best(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        inplace=(not args.no_inplace),
        device=args.device,
        overwrite=args.overwrite,
        convert_only=args.convert_only,
    )
    print(f"[rs_best] Updated {updated} records with rs_best")


if __name__ == "__main__":
    main()


