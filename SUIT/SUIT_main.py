import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome.layer_stats import layer_stats
from util import nethook
from util.generate import generate_fast
from util.globals import *

from .SUIT_hparams import SUITHyperParams
from .compute_ks import compute_ks
from .compute_z import (
    compute_z,
    find_fact_lookup_idx,
    get_module_input_output_at_words,
)

CONTEXT_TEMPLATES_CACHE = None
COV_CACHE = {}
RESID_NORM_HISTORY = {}


def apply_SUIT_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: SUITHyperParams,
    cache_template: Optional[str] = None,
    cache_c: torch.Tensor = None,
    P: torch.Tensor = None,
    Q: torch.Tensor = None,
) -> Tuple[AutoModelForCausalLM, torch.Tensor]:
    """
    Applies SUIT edits to the model. Requires the null-space projector P and
    the energy-weighted projection Q prepared by experiments.suit_utils.prepare_P_Q.
    """
    if P is None:
        raise ValueError("SUIT requires null-space projector P.")
    if Q is None:
        raise ValueError("SUIT requires projection Q; ensure prepare_P_Q produced it.")

    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        if request["target_new"]["str"][0] != " ":
            requests[i]["target_new"]["str"] = " " + request["target_new"]["str"]
    for request in requests[:10]:
        print(
            f"SUIT request sample: "
            f"[{request['prompt'].format(request['subject'])}] -> "
            f"[{request['target_new']['str']}]"
        )

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }

    context_templates = get_context_templates(model, tok)
    z_layer = hparams.layers[-1]
    z_list = []

    for request in requests:
        cache_fname = (
            Path(
                str(cache_template).format(
                    z_layer, hparams.clamp_norm_factor, request["case_id"]
                )
            )
            if cache_template is not None
            else None
        )
        data_loaded = False
        if cache_fname is not None and cache_fname.exists():
            try:
                data = np.load(cache_fname)
                z_list.append(torch.from_numpy(data["v_star"]).to("cuda"))
                data_loaded = True
            except Exception as e:
                print(f"Error reading cache file due to {e}. Recomputing...")

        if not data_loaded:
            cur_z = compute_z(
                model,
                tok,
                request,
                hparams,
                z_layer,
                context_templates,
            )
            z_list.append(cur_z)

            if cache_fname is not None:
                cache_fname.parent.mkdir(exist_ok=True, parents=True)
                np.savez(
                    cache_fname,
                    **{"v_star": cur_z.detach().cpu().numpy()},
                )
                print(f"Cached k/v pair at {cache_fname}")

    zs = torch.stack(z_list, dim=1)

    for i, layer in enumerate(hparams.layers):
        print(f"\n\nLAYER {layer}\n")

        layer_ks = compute_ks(
            model, tok, requests, hparams, layer, context_templates
        ).T
        # SUIT: apply energy-weighted projection Q to k-vectors.
        layer_ks = Q[i, :, :].cuda() @ layer_ks

        print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

        cur_zs = get_module_input_output_at_words(
            model,
            tok,
            z_layer,
            context_templates=[request["prompt"] for request in requests],
            words=[request["subject"] for request in requests],
            module_template=hparams.layer_module_tmp,
            fact_token_strategy=hparams.fact_token,
        )[1].T
        targets = zs - cur_zs
        print("z error", torch.linalg.norm(targets, dim=0).mean())

        repeat_factor = layer_ks.size(1) // targets.size(1)
        targets = targets.repeat_interleave(repeat_factor, dim=1)
        resid = targets / (len(hparams.layers) - i)

        # Residual norm clamping to contain outliers in sequential/batch edits.
        RESID_CLAMP_RATIO = 5.0
        resid_norms = torch.linalg.norm(resid, dim=0)

        if resid_norms.numel() > 1:
            median_resid = resid_norms.median()
            outlier_threshold = median_resid * RESID_CLAMP_RATIO
            clamped = resid_norms > outlier_threshold
            if clamped.any():
                scale = torch.ones_like(resid_norms)
                scale[clamped] = median_resid / (resid_norms[clamped] + 1e-8)
                resid = resid * scale.unsqueeze(0)
                print(
                    f"[ResidClamp] {clamped.sum().item()} outlier(s) clamped "
                    f"(median={median_resid.item():.2f}, "
                    f"threshold={outlier_threshold.item():.2f})"
                )
        else:
            history = RESID_NORM_HISTORY.setdefault(layer, [])
            cur = resid_norms.item()
            if len(history) >= 10:
                med = float(np.median(history[-200:]))
                if cur > med * RESID_CLAMP_RATIO:
                    resid = resid * (med / (cur + 1e-8))
                    print(f"[ResidClamp-bs1] layer {layer}: {cur:.2f} -> {med:.2f}")
                    cur = med
            history.append(cur)

        print("############### Computing upd_matrix ###############")
        upd_matrix = torch.linalg.solve(
            P[i, :, :].cuda() @ (layer_ks @ layer_ks.T + cache_c[i, :, :].cuda())
            + hparams.L2
            * torch.eye(layer_ks.shape[0], dtype=torch.float, device="cuda"),
            P[i, :, :].cuda() @ layer_ks @ resid.T,
        )
        weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)
        print("orig norm", torch.linalg.norm(weights[weight_name]))
        print("upd norm", torch.linalg.norm(upd_matrix))
        with torch.no_grad():
            weights[weight_name][...] = weights[weight_name] + upd_matrix

        for x in [layer_ks, cur_zs, targets, upd_matrix]:
            x.cpu()
            del x
        torch.cuda.empty_cache()

    for i, layer in enumerate(hparams.layers):
        layer_ks = compute_ks(
            model, tok, requests, hparams, layer, context_templates
        ).T
        layer_ks = Q[i, :, :].cuda() @ layer_ks
        cache_c[i, :, :] += layer_ks.cpu() @ layer_ks.cpu().T

    print(f"Deltas successfully computed for {list(weights.keys())}")
    return model, cache_c


def get_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: int,
    mom2_dtype: str,
) -> torch.Tensor:
    """Retrieves (and caches) second-moment covariance statistics."""
    model_name = model.config._name_or_path.replace("/", "_")
    key = (model_name, layer_name)

    print(f"Retrieving covariance statistics for {model_name} @ {layer_name}.")
    if key not in COV_CACHE:
        stat = layer_stats(
            model,
            tok,
            layer_name,
            STATS_DIR,
            mom2_dataset,
            to_collect=["mom2"],
            sample_size=mom2_n_samples,
            precision=mom2_dtype,
        )
        COV_CACHE[key] = stat.mom2.moment().float().to("cpu")

    return COV_CACHE[key].to("cuda")


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    else:
        raise ValueError(
            "Update matrix computed by SUIT does not match original weight shape."
        )


def get_context_templates(model, tok):
    global CONTEXT_TEMPLATES_CACHE

    if CONTEXT_TEMPLATES_CACHE is None:
        CONTEXT_TEMPLATES_CACHE = [["{}"]] + [
            [
                f.replace("{", " ").replace("}", " ") + ". {}"
                for f in generate_fast(
                    model,
                    tok,
                    ["The", "Therefore", "Because", "I", "You"],
                    n_gen_per_prompt=n_gen // 5,
                    max_out_len=length,
                )
            ]
            for length, n_gen in [(10, 5)]
        ]
        print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")

    return CONTEXT_TEMPLATES_CACHE
