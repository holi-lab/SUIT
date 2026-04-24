import json
import os
import random
import sys
from pathlib import Path
from typing import List, Dict, Any, Set

# Project root = two levels up from this file (experiments/py/... → project root).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = Path(os.environ.get("SUIT_DATA_DIR", _PROJECT_ROOT / "data"))


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_candidate_subjects(original_records: List[Dict[str, Any]]) -> List[str]:
    subjects: Set[str] = set()
    for rec in original_records:
        try:
            subject = rec["requested_rewrite"]["subject"]
        except Exception:
            continue
        if isinstance(subject, str) and subject:
            subjects.add(subject)
    return sorted(subjects)


def pick_random_others(subjects: List[str], self_subject: str, k: int) -> List[str]:
    pool = [s for s in subjects if s != self_subject]
    if len(pool) < k:
        random.shuffle(pool)
        return pool
    return random.sample(pool, k)


def transform_records(
    records: List[Dict[str, Any]],
    candidate_subjects: List[str],
    k: int = 20,
) -> List[Dict[str, Any]]:
    for rec in records:
        rr = rec.get("requested_rewrite", {})
        self_subject = rr.get("subject")
        if not isinstance(self_subject, str):
            continue
        new_targets = pick_random_others(candidate_subjects, self_subject, k)
        rr["target_subject"] = new_targets
        rec["requested_rewrite"] = rr
    return records


def main(seed: int = 42) -> None:
    src_with_targets = _DATA_DIR / "multi_counterfact_with_all_target_sbj.json"
    src_original = _DATA_DIR / "multi_counterfact_ori.json"
    dst_output = _DATA_DIR / "multi_counterfact_with_random_target_sbj.json"

    random.seed(seed)

    original_records = load_json(src_original)
    candidate_subjects = build_candidate_subjects(original_records)

    records_with_targets = load_json(src_with_targets)

    transformed = transform_records(records_with_targets, candidate_subjects, k=20)
    save_json(dst_output, transformed)

    print(f"Wrote {len(transformed)} records to: {dst_output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling target subjects")
    args = parser.parse_args()
    main(args.seed)



