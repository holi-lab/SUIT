"""Evaluation utilities for zsRE (MENDQA) knowledge editing.

Exposes :func:`compute_rewrite_quality_zsre`, which returns three correctness
vectors per record: ``rewrite_prompts_correct``, ``paraphrase_prompts_correct``,
``neighborhood_prompts_correct`` (plus optional prefix-k accuracies when the
record carries precomputed ``neighborhood_seq_targets``).
"""

import typing
from itertools import chain

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import AttributeSnippets


def compute_rewrite_quality_zsre(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: typing.Dict,
    snips: AttributeSnippets,
    vec: TfidfVectorizer,
) -> typing.Dict:
    """
    Given a rewritten model, compute rewrite/paraphrase/neighborhood accuracies
    for a single zsRE record.

    Neighborhood evaluation requires ``record["neighborhood_seq_targets"]``
    (a list of reference token IDs) to be populated — typically via
    ``--zsre_neighborhood_seq_targets_path`` in ``experiments.evaluate``.
    """
    subject, target_new, target_true = (
        record["requested_rewrite"][x]
        for x in ["subject", "target_new", "target_true"]
    )
    rewrite_prompts = [record["requested_rewrite"]["prompt"].format(subject)]
    paraphrase_prompts = record["paraphrase_prompts"]

    prob_prompts = [rewrite_prompts, paraphrase_prompts]

    target_tok = tok(" " + target_new["str"])["input_ids"]
    if "llama" in model.config._name_or_path.lower():
        target_tok = target_tok[1:]
    inp_prompts_og = list(chain(*prob_prompts))
    inp_prompts = [
        el + tok.decode(target_tok[:i])
        if "llama" not in model.config._name_or_path.lower() or i == 0
        else el + " " + tok.decode(target_tok[:i])
        for el in inp_prompts_og
        for i in range(len(target_tok))
    ]
    inp_targets = [
        tok.decode(target_tok[i])
        for _ in range(len(inp_prompts_og))
        for i in range(len(target_tok))
    ]

    rewrite_end = len(rewrite_prompts) * len(target_tok)

    rewrite_probs = test_batch_prediction_acc(
        model, tok, inp_prompts[:rewrite_end], inp_targets[:rewrite_end]
    )
    paraphrase_probs = test_batch_prediction_acc(
        model, tok, inp_prompts[rewrite_end:], inp_targets[rewrite_end:]
    )

    neighborhood_correct, neighborhood_prefix_correct = _eval_neighborhood_sequential(
        model, tok, record
    )

    stuff_probs = rewrite_probs + paraphrase_probs
    probs = stuff_probs + neighborhood_correct

    cutoffs = [0] + np.cumsum(
        [len(p) * len(target_tok) for p in prob_prompts]
    ).tolist()
    ret_probs = [probs[cutoffs[i - 1] : cutoffs[i]] for i in range(1, len(cutoffs))]

    ret: typing.Dict[str, typing.Any] = {
        f"{key}_correct": ret_probs[i]
        for i, key in enumerate(["rewrite_prompts", "paraphrase_prompts"])
    }
    ret["neighborhood_prompts_correct"] = neighborhood_correct
    if neighborhood_prefix_correct:
        ret["neighborhood_seq_prefix_correct"] = neighborhood_prefix_correct

    return ret


def _eval_neighborhood_sequential(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: typing.Dict,
) -> typing.Tuple[typing.List[float], typing.List[float]]:
    """Generate neighborhood tokens and compare against the reference sequence.

    Returns (full_match, prefix_match_per_k). Falls back to ``[0.0]`` with a
    warning when the record is missing the required reference sequence.
    """
    expected_seq: typing.List[int] = record.get("neighborhood_seq_targets") or []
    if not expected_seq:
        print(
            "[NEIGHBORHOOD-SEQ] Warning: record is missing 'neighborhood_seq_targets'; "
            "use --zsre_neighborhood_seq_targets_path to provide a reference cache."
        )
        return [0.0], []

    neighborhood_prompts = record.get("neighborhood_prompts") or []
    if not neighborhood_prompts:
        print("[NEIGHBORHOOD-SEQ] Warning: record has no neighborhood_prompts.")
        return [0.0], []

    first_prompt = neighborhood_prompts[0]["prompt"]
    base = first_prompt.split("?")[0] + "?" if "?" in first_prompt else first_prompt
    if base.startswith("nq question: "):
        base = base[len("nq question: "):]
    prompt_text = base.format(record["requested_rewrite"]) if "{" in base else base

    device = next(model.parameters()).device
    enc = tok([prompt_text], return_tensors="pt").to(device)
    input_len = enc["input_ids"].shape[1]
    pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    with torch.no_grad():
        generated = model.generate(
            **enc,
            max_new_tokens=len(expected_seq),
            do_sample=False,
            pad_token_id=pad_token_id,
        )

    predicted_ids = generated[0, input_len : input_len + len(expected_seq)].tolist()
    match = len(predicted_ids) == len(expected_seq) and predicted_ids == expected_seq

    prefix_correct = [
        1.0 if predicted_ids[:k] == expected_seq[:k] else 0.0
        for k in range(1, len(expected_seq) + 1)
    ]
    return [1.0 if match else 0.0], prefix_correct


def test_batch_prediction_acc(model, tok, prompts, target):
    """Teacher-forcing top-1 accuracy at the final position of each prompt."""
    prompt_tok = tok(prompts, padding=True, return_tensors="pt").to("cuda")

    with torch.no_grad():
        logits = model(**prompt_tok).logits
        last_non_masked = prompt_tok["attention_mask"].sum(1) - 1
        to_gather = last_non_masked.unsqueeze(1).repeat(1, logits.size(-1)).unsqueeze(1)
        gathered = torch.gather(logits, 1, to_gather).squeeze(1)
        ans = torch.argmax(gathered, dim=1)

        correct_id = tok(target, padding=True, return_tensors="pt").to("cuda")["input_ids"]
        # Llama tokenizer prepends a BOS/space token; align to the first content token.
        if "llama" in model.config._name_or_path.lower():
            correct_id = correct_id[:, 1].squeeze()
        else:
            correct_id = correct_id[:, 0].squeeze()

        return (ans == correct_id).detach().cpu().numpy().tolist()
