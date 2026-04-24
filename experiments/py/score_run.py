#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read per-case JSON files in a run directory, compute scores for the keys below, and write a CSV/JSON summary.

- rewrite_prompts_correct
- paraphrase_prompts_correct
- neighborhood_prompts_correct

Score rule: percentage of True entries, i.e. (true_count / total_count) * 100.

Example usage:
  # CSV output
  python3 score_run.py --run-dir /abs/path/to/run_dir \
                       --output /abs/path/to/run_dir/scores_summary.csv

  # JSON output
  python3 score_run.py --run-dir /abs/path/to/run_dir \
                       --output /abs/path/to/run_dir/scores_summary.json

Notes:
- If a key is missing or its list is empty, that item is scored as 0.
- case_average is the simple mean across the three base correctness metrics.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Dict, List, Tuple, Any


CASE_FILENAME_PATTERN = "*edits-case_*.json"
TARGET_KEYS = [
    "rewrite_prompts_correct",
    "paraphrase_prompts_correct",
    "neighborhood_prompts_correct",
    "relation_specific_prompts_correct",
    # CHED correct keys (scored when present; otherwise kept as 0).
    "ched_sentence_correct",
    "ched_subject_hop_correct",
    "ched_object_old_hop_correct",
    "ched_object_new_hop_correct",
    "ched_subject_correct",
    "ched_object_old_correct",
    "ched_object_new_correct",
]

# Keys scored via *_probs (probabilistic success rate).
PROB_KEYS = [
    "rewrite_prompts_probs",
    "paraphrase_prompts_probs",
    "neighborhood_prompts_probs",
    "relation_specific_prompts_probs",
    # CHED probs keys (scored when present).
    "ched_sentence_probs",
    "ched_subject_hop_probs",
    "ched_object_old_hop_probs",
    "ched_object_new_hop_probs",
    "ched_subject_probs",
    "ched_object_old_probs",
    "ched_object_new_probs",
]

# *_probs success criteria: "lt" = target_new < target_true; "gt" = target_new > target_true.
PROB_SUCCESS_CRITERIA = {
    "rewrite_prompts_probs": "lt",
    "paraphrase_prompts_probs": "lt",
    "neighborhood_prompts_probs": "gt",
    "relation_specific_prompts_probs": "gt",
    # CHED keys share the paraphrase criterion (target_new < target_true).
    "ched_sentence_probs": "lt",
    "ched_subject_hop_probs": "lt",
    "ched_object_old_hop_probs": "lt",
    "ched_object_new_hop_probs": "lt",
    "ched_subject_probs": "lt",
    "ched_object_old_probs": "lt",
    "ched_object_new_probs": "lt",
}


def compute_percentage_score(boolean_list: List[bool]) -> float:
    """Return the percentage (0-100) of True values in the list.

    Returns 0.0 for an empty list.
    """
    if not boolean_list:
        return 0.0
    true_count = sum(1 for value in boolean_list if bool(value))
    return (true_count / float(len(boolean_list))) * 100.0


def load_case_scores(json_path: str) -> Dict[str, Any]:
    """Compute per-key scores for a single case JSON file.

    Example return value:
    {
        "rewrite_prompts_correct": 50.0,
        "paraphrase_prompts_correct": 25.0,
        "neighborhood_prompts_correct": 100.0,
        "case_average": 58.3333
    }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scores: Dict[str, Any] = {}
    valid_scores: List[float] = []

    def get_bool_list(container: Dict[str, Any], key: str) -> List[bool]:
        """Safely pull a boolean list from the top level or from a nested "post" dict."""
        # 1) top level
        values: Any = container.get(key, None)
        if isinstance(values, list):
            return [bool(v) for v in values]
        # 2) inside "post"
        post_obj: Any = container.get("post", None)
        if isinstance(post_obj, dict):
            values = post_obj.get(key, None)
            if isinstance(values, list):
                return [bool(v) for v in values]
        # 3) fall back to empty list
        return []

    def get_list_of_dicts(container: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
        """Safely pull a list of dicts from the top level or from a nested "post" dict.

        Each element is expected to have the form {"target_new": float, "target_true": float}.
        """
        # 1) top level
        values: Any = container.get(key, None)
        if isinstance(values, list) and all(isinstance(v, dict) for v in values):
            return values  # type: ignore[return-value]
        # 2) inside "post"
        post_obj: Any = container.get("post", None)
        if isinstance(post_obj, dict):
            values = post_obj.get(key, None)
            if isinstance(values, list) and all(isinstance(v, dict) for v in values):
                return values  # type: ignore[return-value]
        # 3) fall back to empty list
        return []

    def get_numeric_list(container: Dict[str, Any], key: str) -> List[float]:
        """Safely pull a numeric list from the top level or from a nested "post" dict."""
        values: Any = container.get(key, None)
        if isinstance(values, list):
            return [float(v) for v in values if isinstance(v, (int, float, bool))]
        post_obj: Any = container.get("post", None)
        if isinstance(post_obj, dict):
            values = post_obj.get(key, None)
            if isinstance(values, list):
                return [float(v) for v in values if isinstance(v, (int, float, bool))]
        return []

    def compute_probs_percentage(key: str, items: List[Dict[str, Any]]) -> float:
        """Compute the percentage of successes for a *_probs list.

        - rewrite/paraphrase: success when target_new < target_true
        - neighborhood: success when target_new > target_true
        Returns 0.0 for an empty list.
        Missing/invalid values are counted as failures.
        """
        criterion = PROB_SUCCESS_CRITERIA.get(key, "lt")
        if not items:
            return 0.0
        total = 0
        success = 0
        for item in items:
            try:
                tn = float(item.get("target_new"))
                tt = float(item.get("target_true"))
            except Exception:
                tn = None  # type: ignore[assignment]
                tt = None  # type: ignore[assignment]
            if tn is None or tt is None:
                total += 1
                continue
            total += 1
            if criterion == "lt":
                if tn < tt:
                    success += 1
            else:  # "gt"
                if tn > tt:
                    success += 1
        if total == 0:
            return 0.0
        return (success / float(total)) * 100.0

    def get_scalar(container: Dict[str, Any], key: str) -> Any:
        """Safely pull a scalar from the top level or from a nested "post" dict (None if missing)."""
        if key in container and not isinstance(container[key], dict):
            return container[key]
        post_obj: Any = container.get("post", None)
        if isinstance(post_obj, dict) and key in post_obj and not isinstance(post_obj[key], dict):
            return post_obj[key]
        return None

    for key in TARGET_KEYS:
        values = get_bool_list(data, key)
        score = compute_percentage_score(values)
        scores[key] = score
        # Average always covers the 3 base keys; empty lists score 0 and are included.
        valid_scores.append(score)

    # ZSRE neighborhood prefix scores (1..k): convert 0/1 values to 0/100.
    prefix_values = get_numeric_list(data, "neighborhood_seq_prefix_correct")
    if prefix_values:
        scores["neighborhood_seq_prefix_correct"] = [
            100.0 if bool(v) else 0.0 for v in prefix_values
        ]

    # case_average is the simple mean of the 3 base keys (RS correct is excluded).
    if valid_scores:
        case_avg = sum(valid_scores) / float(len(valid_scores))
    else:
        case_avg = 0.0
    scores["case_average"] = case_avg

    # Compute *_probs-based scores and their case average.
    prob_scores: List[float] = []
    for pkey in PROB_KEYS:
        items = get_list_of_dicts(data, pkey)
        pscore = compute_probs_percentage(pkey, items)
        # Store under the name *_probs_score.
        scores[f"{pkey}_score"] = pscore
        prob_scores.append(pscore)

    if prob_scores:
        case_avg_probs = sum(prob_scores) / float(len(prob_scores))
    else:
        case_avg_probs = 0.0
    scores["case_average_probs"] = case_avg_probs

    # Optional scalars (ngram_entropy, reference_score): recorded only when present.
    ne = get_scalar(data, "ngram_entropy")
    rs = get_scalar(data, "reference_score")
    if isinstance(ne, (int, float)):
        scores["ngram_entropy"] = float(ne)
    if isinstance(rs, (int, float)):
        scores["reference_score"] = float(rs)

    return scores


def scan_run_directory(run_dir: str) -> List[str]:
    """List case-level JSON files inside the run directory."""
    pattern = os.path.join(run_dir, CASE_FILENAME_PATTERN)
    files = sorted(glob.glob(pattern))
    return files


def _compute_prefix_averages(rows: List[Tuple[str, Dict[str, Any]]]) -> List[float]:
    max_len = 0
    for _, score_map in rows:
        values = score_map.get("neighborhood_seq_prefix_correct", [])
        if isinstance(values, list):
            max_len = max(max_len, len(values))
    if max_len == 0:
        return []
    sums = [0.0] * max_len
    for _, score_map in rows:
        values = score_map.get("neighborhood_seq_prefix_correct", [])
        if not isinstance(values, list):
            continue
        for idx in range(max_len):
            if idx < len(values) and isinstance(values[idx], (int, float)):
                sums[idx] += float(values[idx])
    count_total = float(len(rows))
    return [s / count_total if count_total > 0 else 0.0 for s in sums]


def write_csv_summary(
    output_csv_path: str,
    rows: List[Tuple[str, Dict[str, Any]]],
) -> None:
    """Write the summary as a CSV file.

    rows: [(case_path, {key: score, ..., "case_average": avg}), ...]
    """
    prefix_avgs = _compute_prefix_averages(rows)
    prefix_len = len(prefix_avgs)
    prefix_fields = [f"neighborhood_seq_prefix_correct_{i+1}" for i in range(prefix_len)]

    fieldnames = [
        "case_file",
        # correct-based metrics
        "rewrite_prompts_correct",
        "paraphrase_prompts_correct",
        "neighborhood_prompts_correct",
        *prefix_fields,
        "relation_specific_prompts_correct",
        "ched_sentence_correct",
        "ched_subject_hop_correct",
        "ched_object_old_hop_correct",
        "ched_object_new_hop_correct",
        "ched_subject_correct",
        "ched_object_old_correct",
        "ched_object_new_correct",
        "case_average",
        # probs-based metrics
        "rewrite_prompts_probs_score",
        "paraphrase_prompts_probs_score",
        "neighborhood_prompts_probs_score",
        "relation_specific_prompts_probs_score",
        "ched_sentence_probs_score",
        "ched_subject_hop_probs_score",
        "ched_object_old_hop_probs_score",
        "ched_object_new_hop_probs_score",
        "ched_subject_probs_score",
        "ched_object_old_probs_score",
        "ched_object_new_probs_score",
        "case_average_probs",
        # Reference stats (may be missing per case; averaged into RUN_AVERAGE).
        "ngram_entropy",
        "reference_score",
    ]

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    with open(output_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for case_path, score_map in rows:
            def fmt(key: str) -> str:
                val = score_map.get(key, None)
                if isinstance(val, (int, float)):
                    return f"{float(val):.4f}"
                return ""

            prefix_values = score_map.get("neighborhood_seq_prefix_correct", [])
            if not isinstance(prefix_values, list):
                prefix_values = []

            writer.writerow(
                {
                    "case_file": os.path.basename(case_path),
                    "rewrite_prompts_correct": fmt("rewrite_prompts_correct"),
                    "paraphrase_prompts_correct": fmt("paraphrase_prompts_correct"),
                    "neighborhood_prompts_correct": fmt("neighborhood_prompts_correct"),
                    **{
                        f"neighborhood_seq_prefix_correct_{i+1}": (
                            f"{float(prefix_values[i]):.4f}"
                            if i < len(prefix_values) and isinstance(prefix_values[i], (int, float))
                            else ""
                        )
                        for i in range(prefix_len)
                    },
                    "relation_specific_prompts_correct": fmt("relation_specific_prompts_correct"),
                    "ched_sentence_correct": fmt("ched_sentence_correct"),
                    "ched_subject_hop_correct": fmt("ched_subject_hop_correct"),
                    "ched_object_old_hop_correct": fmt("ched_object_old_hop_correct"),
                    "ched_object_new_hop_correct": fmt("ched_object_new_hop_correct"),
                    "ched_subject_correct": fmt("ched_subject_correct"),
                    "ched_object_old_correct": fmt("ched_object_old_correct"),
                    "ched_object_new_correct": fmt("ched_object_new_correct"),
                    "case_average": fmt("case_average"),
                    "rewrite_prompts_probs_score": fmt("rewrite_prompts_probs_score"),
                    "paraphrase_prompts_probs_score": fmt("paraphrase_prompts_probs_score"),
                    "neighborhood_prompts_probs_score": fmt("neighborhood_prompts_probs_score"),
                    "relation_specific_prompts_probs_score": fmt("relation_specific_prompts_probs_score"),
                    "ched_sentence_probs_score": fmt("ched_sentence_probs_score"),
                    "ched_subject_hop_probs_score": fmt("ched_subject_hop_probs_score"),
                    "ched_object_old_hop_probs_score": fmt("ched_object_old_hop_probs_score"),
                    "ched_object_new_hop_probs_score": fmt("ched_object_new_hop_probs_score"),
                    "ched_subject_probs_score": fmt("ched_subject_probs_score"),
                    "ched_object_old_probs_score": fmt("ched_object_old_probs_score"),
                    "ched_object_new_probs_score": fmt("ched_object_new_probs_score"),
                    "case_average_probs": fmt("case_average_probs"),
                    "ngram_entropy": fmt("ngram_entropy"),
                    "reference_score": fmt("reference_score"),
                }
            )

        # Append a RUN_AVERAGE row at the bottom.
        if rows:
            run_avg_map = compute_run_averages(rows)
            writer.writerow(
                {
                    "case_file": "RUN_AVERAGE",
                    "rewrite_prompts_correct": f"{run_avg_map['rewrite_prompts_correct']:.4f}",
                    "paraphrase_prompts_correct": f"{run_avg_map['paraphrase_prompts_correct']:.4f}",
                    "neighborhood_prompts_correct": f"{run_avg_map['neighborhood_prompts_correct']:.4f}",
                    **{
                        f"neighborhood_seq_prefix_correct_{i+1}": f"{prefix_avgs[i]:.4f}"
                        for i in range(prefix_len)
                    },
                    "relation_specific_prompts_correct": f"{run_avg_map['relation_specific_prompts_correct']:.4f}",
                    "ched_sentence_correct": f"{run_avg_map['ched_sentence_correct']:.4f}",
                    "ched_subject_hop_correct": f"{run_avg_map['ched_subject_hop_correct']:.4f}",
                    "ched_object_old_hop_correct": f"{run_avg_map['ched_object_old_hop_correct']:.4f}",
                    "ched_object_new_hop_correct": f"{run_avg_map['ched_object_new_hop_correct']:.4f}",
                    "ched_subject_correct": f"{run_avg_map['ched_subject_correct']:.4f}",
                    "ched_object_old_correct": f"{run_avg_map['ched_object_old_correct']:.4f}",
                    "ched_object_new_correct": f"{run_avg_map['ched_object_new_correct']:.4f}",
                    "case_average": f"{run_avg_map['case_average']:.4f}",
                    "rewrite_prompts_probs_score": f"{run_avg_map['rewrite_prompts_probs_score']:.4f}",
                    "paraphrase_prompts_probs_score": f"{run_avg_map['paraphrase_prompts_probs_score']:.4f}",
                    "neighborhood_prompts_probs_score": f"{run_avg_map['neighborhood_prompts_probs_score']:.4f}",
                    "relation_specific_prompts_probs_score": f"{run_avg_map['relation_specific_prompts_probs_score']:.4f}",
                    "ched_sentence_probs_score": f"{run_avg_map['ched_sentence_probs_score']:.4f}",
                    "ched_subject_hop_probs_score": f"{run_avg_map['ched_subject_hop_probs_score']:.4f}",
                    "ched_object_old_hop_probs_score": f"{run_avg_map['ched_object_old_hop_probs_score']:.4f}",
                    "ched_object_new_hop_probs_score": f"{run_avg_map['ched_object_new_hop_probs_score']:.4f}",
                    "ched_subject_probs_score": f"{run_avg_map['ched_subject_probs_score']:.4f}",
                    "ched_object_old_probs_score": f"{run_avg_map['ched_object_old_probs_score']:.4f}",
                    "ched_object_new_probs_score": f"{run_avg_map['ched_object_new_probs_score']:.4f}",
                    "case_average_probs": f"{run_avg_map['case_average_probs']:.4f}",
                    "ngram_entropy": f"{run_avg_map['ngram_entropy']:.4f}",
                    "reference_score": f"{run_avg_map['reference_score']:.4f}",
                }
            )


def write_json_summary(
    output_json_path: str,
    rows: List[Tuple[str, Dict[str, Any]]],
    run_dir: str,
) -> None:
    """Write the summary as a JSON file."""
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    prefix_avgs = _compute_prefix_averages(rows)
    if rows:
        run_avg_map = compute_run_averages(rows)
    else:
        run_avg_map = {
            key: 0.0
            for key in TARGET_KEYS
            + [
                "case_average",
                "rewrite_prompts_probs_score",
                "paraphrase_prompts_probs_score",
                "neighborhood_prompts_probs_score",
                "case_average_probs",
                "ngram_entropy",
                "reference_score",
            ]
        }

    payload: Dict[str, Any] = {
        "run_dir": run_dir,
        "case_count": len(rows),
        "cases": [
            {
                "case_file": os.path.basename(case_path),
                # correct-based metrics
                "rewrite_prompts_correct": round(score_map["rewrite_prompts_correct"], 4),
                "paraphrase_prompts_correct": round(score_map["paraphrase_prompts_correct"], 4),
                "neighborhood_prompts_correct": round(score_map["neighborhood_prompts_correct"], 4),
                "neighborhood_seq_prefix_correct": [
                    round(float(v), 4)
                    for v in (score_map.get("neighborhood_seq_prefix_correct", []) or [])
                    if isinstance(v, (int, float))
                ],
                "relation_specific_prompts_correct": round(score_map.get("relation_specific_prompts_correct", 0.0), 4),
                "ched_sentence_correct": round(score_map.get("ched_sentence_correct", 0.0), 4),
                "ched_subject_hop_correct": round(score_map.get("ched_subject_hop_correct", 0.0), 4),
                "ched_object_old_hop_correct": round(score_map.get("ched_object_old_hop_correct", 0.0), 4),
                "ched_object_new_hop_correct": round(score_map.get("ched_object_new_hop_correct", 0.0), 4),
                "ched_subject_correct": round(score_map.get("ched_subject_correct", 0.0), 4),
                "ched_object_old_correct": round(score_map.get("ched_object_old_correct", 0.0), 4),
                "ched_object_new_correct": round(score_map.get("ched_object_new_correct", 0.0), 4),
                "case_average": round(score_map["case_average"], 4),
                # probs-based metrics
                "rewrite_prompts_probs_score": round(score_map.get("rewrite_prompts_probs_score", 0.0), 4),
                "paraphrase_prompts_probs_score": round(score_map.get("paraphrase_prompts_probs_score", 0.0), 4),
                "neighborhood_prompts_probs_score": round(score_map.get("neighborhood_prompts_probs_score", 0.0), 4),
                "relation_specific_prompts_probs_score": round(score_map.get("relation_specific_prompts_probs_score", 0.0), 4),
                "ched_sentence_probs_score": round(score_map.get("ched_sentence_probs_score", 0.0), 4),
                "ched_subject_hop_probs_score": round(score_map.get("ched_subject_hop_probs_score", 0.0), 4),
                "ched_object_old_hop_probs_score": round(score_map.get("ched_object_old_hop_probs_score", 0.0), 4),
                "ched_object_new_hop_probs_score": round(score_map.get("ched_object_new_hop_probs_score", 0.0), 4),
                "ched_subject_probs_score": round(score_map.get("ched_subject_probs_score", 0.0), 4),
                "ched_object_old_probs_score": round(score_map.get("ched_object_old_probs_score", 0.0), 4),
                "ched_object_new_probs_score": round(score_map.get("ched_object_new_probs_score", 0.0), 4),
                "case_average_probs": round(score_map.get("case_average_probs", 0.0), 4),
            }
            for case_path, score_map in rows
        ],
        "run_average": {
            "rewrite_prompts_correct": round(run_avg_map["rewrite_prompts_correct"], 4),
            "paraphrase_prompts_correct": round(run_avg_map["paraphrase_prompts_correct"], 4),
            "neighborhood_prompts_correct": round(run_avg_map["neighborhood_prompts_correct"], 4),
            "neighborhood_seq_prefix_correct": [round(v, 4) for v in prefix_avgs],
            "relation_specific_prompts_correct": round(run_avg_map.get("relation_specific_prompts_correct", 0.0), 4),
            "ched_sentence_correct": round(run_avg_map.get("ched_sentence_correct", 0.0), 4),
            "ched_subject_hop_correct": round(run_avg_map.get("ched_subject_hop_correct", 0.0), 4),
            "ched_object_old_hop_correct": round(run_avg_map.get("ched_object_old_hop_correct", 0.0), 4),
            "ched_object_new_hop_correct": round(run_avg_map.get("ched_object_new_hop_correct", 0.0), 4),
            "ched_subject_correct": round(run_avg_map.get("ched_subject_correct", 0.0), 4),
            "ched_object_old_correct": round(run_avg_map.get("ched_object_old_correct", 0.0), 4),
            "ched_object_new_correct": round(run_avg_map.get("ched_object_new_correct", 0.0), 4),
            "case_average": round(run_avg_map["case_average"], 4),
            # probs-based averages
            "rewrite_prompts_probs_score": round(run_avg_map["rewrite_prompts_probs_score"], 4),
            "paraphrase_prompts_probs_score": round(run_avg_map["paraphrase_prompts_probs_score"], 4),
            "neighborhood_prompts_probs_score": round(run_avg_map["neighborhood_prompts_probs_score"], 4),
            "relation_specific_prompts_probs_score": round(run_avg_map["relation_specific_prompts_probs_score"], 4),
            "ched_sentence_probs_score": round(run_avg_map.get("ched_sentence_probs_score", 0.0), 4),
            "ched_subject_hop_probs_score": round(run_avg_map.get("ched_subject_hop_probs_score", 0.0), 4),
            "ched_object_old_hop_probs_score": round(run_avg_map.get("ched_object_old_hop_probs_score", 0.0), 4),
            "ched_object_new_hop_probs_score": round(run_avg_map.get("ched_object_new_hop_probs_score", 0.0), 4),
            "ched_subject_probs_score": round(run_avg_map.get("ched_subject_probs_score", 0.0), 4),
            "ched_object_old_probs_score": round(run_avg_map.get("ched_object_old_probs_score", 0.0), 4),
            "ched_object_new_probs_score": round(run_avg_map.get("ched_object_new_probs_score", 0.0), 4),
            "case_average_probs": round(run_avg_map["case_average_probs"], 4),
            # Reference stats average
            "ngram_entropy": round(run_avg_map.get("ngram_entropy", 0.0), 4),
            "reference_score": round(run_avg_map.get("reference_score", 0.0), 4),
        },
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_run_averages(rows: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, float]:
    """Compute per-run averages across all cases.

    - Correct-based keys and case_average are averaged over all cases.
    - Probs-based keys and case_average_probs are averaged over all cases.
    - ngram_entropy and reference_score are averaged only over cases where they exist.
    """
    keys_total_avg = TARGET_KEYS + [
        "case_average",
        "rewrite_prompts_probs_score",
        "paraphrase_prompts_probs_score",
        "neighborhood_prompts_probs_score",
        "relation_specific_prompts_probs_score",
        "ched_sentence_probs_score",
        "case_average_probs",
    ]

    run_avg_map: Dict[str, float] = {key: 0.0 for key in keys_total_avg}

    for _, score_map in rows:
        for key in keys_total_avg:
            run_avg_map[key] += float(score_map.get(key, 0.0))

    count_total = float(len(rows))
    if count_total > 0:
        for key in keys_total_avg:
            run_avg_map[key] = run_avg_map[key] / count_total
    else:
        for key in keys_total_avg:
            run_avg_map[key] = 0.0

    # Optional averages (ngram_entropy, reference_score): only cases where present.
    ne_sum = 0.0
    ne_cnt = 0
    rs_sum = 0.0
    rs_cnt = 0
    for _, score_map in rows:
        if isinstance(score_map.get("ngram_entropy"), (int, float)):
            ne_sum += float(score_map["ngram_entropy"])  # type: ignore[index]
            ne_cnt += 1
        if isinstance(score_map.get("reference_score"), (int, float)):
            rs_sum += float(score_map["reference_score"])  # type: ignore[index]
            rs_cnt += 1
    run_avg_map["ngram_entropy"] = (ne_sum / ne_cnt) if ne_cnt > 0 else 0.0
    run_avg_map["reference_score"] = (rs_sum / rs_cnt) if rs_cnt > 0 else 0.0
    

    return run_avg_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-key scores for case JSONs in a run directory and emit a CSV/JSON summary.",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Absolute path to the run directory containing case JSONs.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (.csv or .json; default: <run-dir>/scores_summary.csv).",
    )
    parser.add_argument(
        "--only-ched",
        action="store_true",
        help="When set, aggregate only ched_* keys; zero out rewrite/paraphrase/neighborhood/RS.",
    )

    args = parser.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    output_csv = (
        os.path.abspath(args.output)
        if args.output
        else os.path.join(run_dir, "scores_summary.csv")
    )

    print("[score_run] started")
    print(f"[score_run] run dir: {run_dir}")
    print(f"[score_run] output file: {output_csv}")
    print(f"[score_run] filename pattern: {CASE_FILENAME_PATTERN}")

    case_files = scan_run_directory(run_dir)
    if not case_files:
        print("[score_run] No case JSON files found; stopping.")
        return

    print(f"[score_run] cases found: {len(case_files)}")

    rows: List[Tuple[str, Dict[str, Any]]] = []
    for idx, case_path in enumerate(case_files, start=1):
        try:
            scores = load_case_scores(case_path)
        except Exception as exc:  # Defensive: malformed JSON etc.
            print(f"[score_run] Warning: failed to parse {case_path}: {exc}")
            # Record failed cases as zeros so they are not silently dropped.
            scores = {key: 0.0 for key in TARGET_KEYS}
            scores["case_average"] = 0.0

        # With --only-ched, zero out everything outside the CHED keys.
        if args.only_ched:
            for key in [
                "rewrite_prompts_correct",
                "paraphrase_prompts_correct",
                "neighborhood_prompts_correct",
                "relation_specific_prompts_correct",
            ]:
                scores[key] = 0.0
            for pkey in [
                "rewrite_prompts_probs_score",
                "paraphrase_prompts_probs_score",
                "neighborhood_prompts_probs_score",
                "relation_specific_prompts_probs_score",
            ]:
                scores[pkey] = 0.0

        print(
            f"[score_run] ({idx}/{len(case_files)}) {os.path.basename(case_path)} -> "
            f"correct(rew,para,neigh,avg)=({scores['rewrite_prompts_correct']:.2f},"
            f"{scores['paraphrase_prompts_correct']:.2f},{scores['neighborhood_prompts_correct']:.2f},"
            f"{scores['case_average']:.2f}), "
            f"probs(rew,para,neigh,avg)=({scores['rewrite_prompts_probs_score']:.2f},"
            f"{scores['paraphrase_prompts_probs_score']:.2f},{scores['neighborhood_prompts_probs_score']:.2f},"
            f"{scores['case_average_probs']:.2f})"
        )
        rows.append((case_path, scores))

    ext = os.path.splitext(output_csv)[1].lower()
    if ext == ".json":
        write_json_summary(output_csv, rows, run_dir)
        print("[score_run] done: JSON saved")
    else:
        write_csv_summary(output_csv, rows)
        print("[score_run] done: CSV saved")


if __name__ == "__main__":
    main()


