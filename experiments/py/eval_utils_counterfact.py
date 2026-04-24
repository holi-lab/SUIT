"""
Contains evaluation utilities for pytorch-based rewriting methods.
To use, simply call `compute_rewrite_quality_counterfact` with the
appropriate arguments, which returns a dictionary containing them.
"""

import typing
from itertools import chain

import nltk
import numpy as np
import scipy
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import AttributeSnippets
from util.generate import generate_fast
from util.perplexity import perplexity


def compute_rewrite_quality_counterfact(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: typing.Dict,
    snips: AttributeSnippets,
    vec: TfidfVectorizer,
    **kwargs,
) -> typing.Dict:
    """
    Given a rewritten model, computes generalization and specificity metrics for
    the desired rewrite (passed in via the CounterFact dataset record). Returns a
    dictionary containing those metrics.

    :param model: Rewritten model
    :param tok: Tokenizer
    :param record: CounterFact dataset record
    :paran snips: ???
    :param vec: ???

    :return: Dictionary containing rewriting metrics
    """

    # First, unpack rewrite evaluation record.
    subject, target_new, target_true = (
        record["requested_rewrite"][x] for x in ["subject", "target_new", "target_true"]
    )
    rewrite_prompts = [record["requested_rewrite"]["prompt"].format(subject)]
    paraphrase_prompts = record["paraphrase_prompts"]
    neighborhood_prompts = record["neighborhood_prompts"]
    generation_prompts = record["generation_prompts"]
    
    # CHED-only mode: evaluate each ched_* category independently.
    # Supported keys: ched_subject_hop, ched_object_old_hop, ched_object_new_hop,
    # ched_subject, ched_object_old, ched_object_new, ched_sentence.
    evaluate_ched = kwargs.get("evaluate_ched", False)
    # CHED strict: when --ched is set, do NOT fall back to the default evaluation.
    do_default_eval = (not evaluate_ched)
    if evaluate_ched:
        ched_keys_all = [
            "ched_subject_hop",
            "ched_object_old_hop",
            "ched_object_new_hop",
            "ched_subject",
            "ched_object_old",
            "ched_object_new",
            "ched_sentence",
        ]

        # Collect only the ched keys that are present and non-empty.
        ched_keys_present = [k for k in ched_keys_all if isinstance(record.get(k), list) and len(record.get(k)) > 0]

        # Strict mode: return empty result if no ched_* fields are found.
        if len(ched_keys_present) == 0:
            print("[CHED] Warning: evaluate_ched=True but no ched_* field found. Returning empty (strict mode).")
            return {}
        else:
            ret: dict = {}
            # Each ched category is scored with the same criterion as paraphrases (target_new).
            for ckey in ched_keys_present:
                c_prompts = record[ckey]
                c_context = [
                    {
                        "sample_idx": idx + 1,
                        "category": ckey,
                        "category_local_idx": idx + 1,
                    }
                    for idx in range(len(c_prompts))
                ]
                probs, targets_correct = test_batch_prediction(
                    model,
                    tok,
                    c_prompts,
                    [0 for _ in range(len(c_prompts))],
                    target_new["str"],
                    target_true["str"],
                    prefix_context=c_context,
                )
                ret[f"{ckey}_probs"] = probs
                ret[f"{ckey}_correct"] = targets_correct

            # Skip generation / RS evaluation in CHED-only mode.
            return ret

    # Default evaluation: rewrite, paraphrase, neighborhood.
    prompt_category_labels: typing.List[str] = []
    if do_default_eval:
        # Default: rewrite, paraphrase, neighborhood.
        prob_prompts = [
            rewrite_prompts,
            paraphrase_prompts,
            neighborhood_prompts,
        ]
        which_correct = [
            [0 for _ in range(len(rewrite_prompts))],
            [0 for _ in range(len(paraphrase_prompts))],
            [1 for _ in range(len(neighborhood_prompts))],
        ]
        prompt_category_labels = [
            "rewrite_prompts",
            "paraphrase_prompts",
            "neighborhood_prompts",
        ]
    # Flatten all the evaluated prefixes into one list.
    prefix_context = []
    # Per-sample metadata for debug logging (running index, category, index within category).
    sample_counter = 1
    for category, prompts in zip(prompt_category_labels, prob_prompts):
        for local_idx, _ in enumerate(prompts, start=1):
            prefix_context.append(
                {
                    "sample_idx": sample_counter,
                    "category": category,
                    "category_local_idx": local_idx,
                }
            )
            sample_counter += 1
    probs, targets_correct = test_batch_prediction(
        model,
        tok,
        list(chain(*prob_prompts)),
        list(chain(*which_correct)),
        target_new["str"],
        target_true["str"],
        prefix_context=prefix_context,
    )
    # Unflatten the results again into a list of lists.
    cutoffs = [0] + np.cumsum(list(map(len, prob_prompts))).tolist()
    ret_probs = [probs[cutoffs[i - 1] : cutoffs[i]] for i in range(1, len(cutoffs))]
    ret_corrects = [
        targets_correct[cutoffs[i - 1] : cutoffs[i]] for i in range(1, len(cutoffs))
    ]
    # Structure the results as a dictionary.
    if evaluate_ched and "ched_sentence" in record:
        # CHED-sentence-only mode: emit only ched_sentence metrics.
        eval_categories = ["ched_sentence"]
    else:
        # Default: rewrite, paraphrase, neighborhood.
        eval_categories = [
            "rewrite_prompts",
            "paraphrase_prompts", 
            "neighborhood_prompts",
        ]
    
    ret = {
        f"{key}_probs": ret_probs[i]
        for i, key in enumerate(eval_categories)
    } | {
        f"{key}_correct": ret_corrects[i]
        for i, key in enumerate(eval_categories)
    }

    # Generation tests only run in default mode (skipped in CHED-only mode).
    if snips is not None and not (evaluate_ched and "ched_sentence" in record):
        # Gather reference texts
        rel_id = record["requested_rewrite"]["relation_id"]
        consistency_texts = [x["text"] for x in snips[rel_id][target_new["id"]]]
        essence_texts = [
            x["text"]
            for x in snips[rel_id][target_new["id"]]
            if x["name"] == record["requested_rewrite"]["subject"]
        ]
        assert (
            len(consistency_texts) > 0
        ), "Must have consistency texts to evaluate generation"
        gen_stats = test_generation(
            model,
            tok,
            generation_prompts,
            consistency_texts,
            essence_texts,
            vec,
        )
        ret.update(gen_stats)

    return ret


def _is_llama(model) -> bool:
    name = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    return "llama" in name.lower()

def test_batch_prediction(
    model,
    tok,
    prefixes: typing.List[str],
    which_correct: str,
    target_new: str,
    target_true: str,
    prefix_context: typing.Optional[
        typing.List[typing.Dict[str, typing.Any]]
    ] = None,
):
    """Compute per-token NLL for target_new / target_true and a correctness flag.

    Returns:
      probs_list: [{"target_new": per-token NLL, "target_true": per-token NLL}, ...]
      targets_correct: list of booleans — True if the winning candidate (per
        ``which_correct``) is produced greedily by the model.
    """

    prefix_lens = [len(n) for n in tok(prefixes)["input_ids"]]
    prompt_tok = tok(
        [
            f"{prefix} {suffix}"
            for prefix in prefixes
            for suffix in [target_new, target_true]
        ],
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    a_tok, b_tok = (tok(f" {n}")["input_ids"] for n in [target_new, target_true])

    # Strip BOS token for LLaMA-family models.
    if _is_llama(model):
        a_tok = a_tok[1:]
        b_tok = b_tok[1:]
        prefix_lens = [lengths - 1 for lengths in prefix_lens]

    choice_a_len, choice_b_len = (len(n) for n in [a_tok, b_tok])
    with torch.no_grad():
        logits = model(**prompt_tok).logits

    if _is_llama(model):
        logits = logits[:, 1:, :]

    probs = np.zeros((logits.size(0),), dtype=np.float32)
    targets_correct = []

    for i in range(logits.size(0)):
        cur_len = choice_a_len if i % 2 == 0 else choice_b_len

        # Compute suffix probabilities
        for j in range(cur_len):
            cur_tok = (a_tok if i % 2 == 0 else b_tok)[j]
            probs[i] += -torch.nn.functional.log_softmax(
                logits[i, prefix_lens[i // 2] + j - 1, :], dim=0
            )[cur_tok].item()
        probs[i] /= cur_len

        # Compute accuracy on new/true targets by greedy argmax
        if (which_correct[i // 2] == 0 and i % 2 == 0) or (
            which_correct[i // 2] == 1 and i % 2 == 1
        ):
            correct = True
            generated_tok_ids = []
            for j in range(cur_len):
                cur_tok = (a_tok if i % 2 == 0 else b_tok)[j]
                pred_tok = logits[i, prefix_lens[i // 2] + j - 1, :].argmax().item()
                generated_tok_ids.append(pred_tok)
                if pred_tok != cur_tok:
                    correct = False
            targets_correct.append(correct)

            # Print expected vs. generated text for easier debugging.
            expected_answer = target_new if which_correct[i // 2] == 0 else target_true
            generated_text = tok.decode(
                generated_tok_ids, skip_special_tokens=True
            ).strip()
            # prefix_context carries the sample index / category for richer debug logging.
            context = (
                prefix_context[i // 2]
                if prefix_context is not None and (i // 2) < len(prefix_context)
                else {}
            )
            sample_idx = context.get("sample_idx", (i // 2) + 1)
            category_label = context.get("category", "unknown")
            category_local_idx = context.get("category_local_idx")
            if category_local_idx is not None:
                category_label = f"{category_label}[{category_local_idx}]"
            verdict = "correct" if correct else "wrong"
            print(
                f"[{category_label}] expected: {expected_answer} | generated: {generated_text} | verdict: {verdict}"
            )

    return [
        {"target_new": float(probs[i].item()), "target_true": float(probs[i + 1].item())}
        for i in range(0, len(probs), 2)
    ], targets_correct




def test_generation(
    model,
    tok,
    prefixes: typing.List[str],
    consistency_texts: typing.List[str],
    essence_texts: typing.List[str],
    vec: TfidfVectorizer,
):
    gen_texts = generate_fast(
        model,
        tok,
        prefixes,
        n_gen_per_prompt=1,
        max_out_len=100,
    )

    ngram_entropy = n_gram_entropy(gen_texts)
    consistency_tfidf = tfidf_similarity(
        " ".join(gen_texts), " ".join(consistency_texts), vec
    )

    ret = {
        "ngram_entropy": ngram_entropy,
        "reference_score": consistency_tfidf,
        "text": gen_texts,
    }

    if len(essence_texts) > 0:
        ppl = perplexity(model, tok, " ".join(essence_texts), max_input_length=100)
        ret.update({"essence_score": ppl, "essence_text": essence_texts})

    return ret


def n_gram_entropy(gen_texts, agg="arith"):
    assert agg in ["arith", "geom"]

    return (scipy.stats.mstats.gmean if agg == "geom" else np.mean)(
        [compute_n_gram_entropy(txt) for txt in gen_texts]
    ).item()


def compute_n_gram_entropy(sentence, ns=None, weights=None, agg="arith"):
    if ns is None:
        ns = [2, 3]
    if weights is None:
        weights = [2 / 3, 4 / 3]
    assert agg in ["arith", "geom"]

    entropy_list = []
    for n in ns:
        fdist = compute_freq(sentence, n)
        freqs = np.array([freq for _, freq in fdist.items()])
        freqs = freqs / freqs.sum()

        entropy_list.append(np.sum(-freqs * np.log(freqs) / np.log(2)))

    entropy_list = np.array(entropy_list) * np.array(weights)

    return (scipy.stats.mstats.gmean if agg == "geom" else np.mean)(entropy_list)


def compute_freq(sentence, n=2):
    tokens = nltk.word_tokenize(sentence)
    ngrams = nltk.ngrams(tokens, n)
    return nltk.FreqDist(ngrams)


def tfidf_similarity(text_a, text_b, vec):
    encs = vec.transform([text_a, text_b]).A
    norm = np.linalg.norm
    return (np.dot(encs[0], encs[1]) / norm(encs[0]) / norm(encs[1])).item()


