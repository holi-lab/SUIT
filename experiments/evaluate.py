import os
import json
import random
from itertools import islice
from time import time
from typing import Tuple, Union, List, Iterable, Optional, Dict
import copy
import sys
import atexit
from datetime import datetime, timedelta
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
from pathlib import Path
import subprocess
import re

from baselines.ft import FTHyperParams, apply_ft_to_model
from baselines.mend import MENDHyperParams, MendRewriteExecutor
from dsets import (
    AttributeSnippets,
    CounterFactDataset,
    MENDQADataset,
    MultiCounterFactDataset,
    MQUAKEDataset,
    get_tfidf_vectorizer,
    KnownsDataset,
)
from experiments.py.eval_utils_counterfact import compute_rewrite_quality_counterfact
from experiments.py.eval_utils_zsre import compute_rewrite_quality_zsre
from experiments.py.eval_utils_mquake import compute_rewrite_quality_mquake
from baselines.memit import MEMITHyperParams
from baselines.memit.compute_z import get_module_input_output_at_words, compute_z
from baselines.memit.memit_main import apply_memit_to_model, get_context_templates
from baselines.memit.memit_seq_main import apply_memit_seq_to_model
from baselines.memit.memit_rect_main import apply_memit_rect_to_model
from baselines.AlphaEdit import AlphaEditHyperParams
from baselines.AlphaEdit.AlphaEdit_main import apply_AlphaEdit_to_model, get_cov
from baselines.AlphaEdit.compute_ks import compute_ks
from SUIT import SUITHyperParams, apply_SUIT_to_model
from baselines.rome import ROMEHyperParams, apply_rome_to_model
from util import nethook
from util.globals import *
from baselines.nse import NSEHyperParams
from baselines.nse.nse_main import apply_nse_to_model
from baselines.pmet.pmet_hparams import PMETHyperParams
from baselines.pmet.pmet_main import apply_pmet_to_model
from glue_eval.glue_eval import GLUEEval
from experiments.utils import (
    _enable_run_logging,
    log_run_arguments,
    prepare_run_directory,
    register_run_summary_hook,
    resolve_hparams_path,
    set_seed,
)
from experiments.suit_utils import prepare_P_Q

ALG_DICT = {
    "AlphaEdit": (AlphaEditHyperParams, apply_AlphaEdit_to_model),
    "SUIT": (SUITHyperParams, apply_SUIT_to_model),
    "MEMIT_seq": (MEMITHyperParams, apply_memit_seq_to_model),
    "MEMIT_prune": (MEMITHyperParams, apply_memit_to_model),
    "MEMIT_rect": (MEMITHyperParams, apply_memit_rect_to_model),
    "NSE": (NSEHyperParams, apply_nse_to_model),
    "MEMIT": (MEMITHyperParams, apply_memit_to_model),
    "ROME": (ROMEHyperParams, apply_rome_to_model),
    "PMET": (PMETHyperParams, apply_pmet_to_model),
    "FT": (FTHyperParams, apply_ft_to_model),
    "MEND": (MENDHyperParams, MendRewriteExecutor().apply_to_model),
}

DS_DICT = {
    "mcf": (MultiCounterFactDataset, compute_rewrite_quality_counterfact),
    "cf": (CounterFactDataset, compute_rewrite_quality_counterfact),
    "zsre": (MENDQADataset, compute_rewrite_quality_zsre),
    "mquake": (MQUAKEDataset, compute_rewrite_quality_mquake),
}
def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    ds_name: str,
    mcf_ds_path: str,
    dataset_size_limit: int,
    continue_from_run: str,
    skip_generation_tests: bool,
    generation_test_interval: int,
    conserve_memory: bool,
    dir_name: str,
    run_name: str = None,
    num_edits: int = 1,
    use_cache: bool = False,
    P_loc: str = None,
    seed: int = 42,
    shuffle: bool = False,
    evaluate_only: bool = False,
    force_llama_fix: bool = False,
    downstream_eval_steps: int = 0,
    skip_initial_glue: bool = True,
    evaluate_only_glue: bool = False,
    evaluate_only_with_glue: bool = False,
    glue_only_mmlu: bool = False,
    U_PARALEL: bool = False,
    save_U_S: bool = False,
    save_U_S_only: bool = False,
    model_save: bool = False,
    run_glue_all: bool = False,
    ched: bool = False,
    zsre_neighborhood_seq_targets_path: Optional[str] = None,
    U_nullspace_threshold: Optional[float] = None,
):
    # Set algorithm-specific variables
    params_class, apply_algo = ALG_DICT[alg_name]

    run_dir, continue_from_run = prepare_run_directory(
        RESULTS_DIR,
        dir_name,
        run_name,
        continue_from_run,
    )
    # Enable per-run logging (run_log.txt) as soon as the run directory is resolved.
    _enable_run_logging(run_dir)

    run_start_dt = register_run_summary_hook(
        run_dir,
        analyze_run_log_and_append_results,
    )
    try:
        print(f"[run] start: {run_start_dt.isoformat(timespec='seconds')}")
    except Exception:
        pass

    log_run_arguments(
        [
            ("alg_name", alg_name),
            ("model_name", model_name),
            ("hparams_fname", hparams_fname),
            ("ds_name", ds_name),
            ("zsre_neighborhood_seq_targets_path", zsre_neighborhood_seq_targets_path),
            ("mcf_ds_path", mcf_ds_path),
            ("dataset_size_limit", dataset_size_limit),
            ("continue_from_run", continue_from_run),
            ("dir_name", dir_name),
            ("run_name", run_name),
            ("num_edits", num_edits),
            ("use_cache", use_cache),
            ("P_loc", P_loc),
            ("seed", seed),
            ("shuffle", shuffle),
            ("evaluate_only", evaluate_only),
            ("force_llama_fix", force_llama_fix),
            ("evaluate_only_glue", evaluate_only_glue),
            ("evaluate_only_with_glue", evaluate_only_with_glue),
            ("save_U_S", save_U_S),
            ("save_U_S_only", save_U_S_only),
            ("model_save", model_save),
        ]
    )

    print(f"Results will be stored at {run_dir}")
    hparams, _ = resolve_hparams_path(
        alg_name,
        hparams_fname,
        run_dir,
        continue_from_run,
        HPARAMS_DIR,
        params_class,
    )
    # CLI overrides for hparams (sweep/ablation). Both SUIT and AlphaEdit code paths
    # read hparams.U_nullspace_threshold directly.
    if U_nullspace_threshold is not None:
        try:
            setattr(hparams, "U_nullspace_threshold", float(U_nullspace_threshold))
            print(f"[hparams-override] U_nullspace_threshold={float(U_nullspace_threshold)} (from CLI)")
        except Exception as exc:
            print(f"[hparams-override] Warning: failed to set U_nullspace_threshold due to: {exc}")
    print(f"Executing {alg_name} with parameters {hparams}")

    # Fix random seeds for reproducibility.
    set_seed(seed)



    # Instantiate vanilla model
    if type(model_name) is str:
        print("Instantiating model")
        model = AutoModelForCausalLM.from_pretrained(model_name).cuda()
        tok = AutoTokenizer.from_pretrained(model_name)
        tok.pad_token = tok.eos_token
    else:
        model, tok = model_name
        model_name = model.config._name_or_path


    # Force-enable LLaMA-specific evaluation adjustments when requested
    # This is useful when loading from a local weights directory whose path
    # does not contain the substring 'llama', while the underlying model is LLaMA.
    if force_llama_fix:
        try:
            # Force model_type='llama' so LLaMA-specific token/logit adjustments trigger.
            if str(getattr(model.config, "model_type", "")).lower() != "llama":
                model.config.model_type = "llama"
            # Insert 'llama' into _name_or_path so legacy logic recognises the family.
            name_or_path = str(getattr(model.config, "_name_or_path", ""))
            if "llama" not in name_or_path.lower():
                model.config._name_or_path = (name_or_path + "_llama").strip("_")
        except Exception:
            pass

    # Load data
    print("Loading dataset, attribute snippets, tf-idf data")
    snips = AttributeSnippets(DATA_DIR) if not skip_generation_tests else None
    vec = get_tfidf_vectorizer(DATA_DIR) if not skip_generation_tests else None

    if num_edits > 1:
        assert ds_name != "cf", f"{ds_name} does not support multiple edits"

    ds_class, ds_eval_method = DS_DICT[ds_name]

    def _select_dataset_records(record_list: List[dict]) -> List[dict]:
        """Shared shuffle / sampling helper."""
        if shuffle:
            if dataset_size_limit is not None:
                return random.sample(record_list, min(dataset_size_limit, len(record_list)))
            shuffled = record_list.copy()
            random.shuffle(shuffled)
            return shuffled
        if dataset_size_limit is not None:
            return record_list[: dataset_size_limit]
        return record_list

    selected_case_ids: Optional[List[int]] = None
    external_neighborhood_cache: Dict[int, Dict[str, Optional[Union[int, List[int], List[str]]]]] = {}

    # ------------------------------------------------------------
    # ZSRE: load precomputed neighborhood_seq_targets (required for zsre eval).
    # Build the cache with: scripts/build_zsre_seq_cache.py
    # ------------------------------------------------------------
    if ds_name == "zsre":
        if not zsre_neighborhood_seq_targets_path:
            raise ValueError(
                "[ZSRE] --zsre_neighborhood_seq_targets_path is required for zsre evaluation. "
                "Build one with: python -m scripts.build_zsre_seq_cache "
                "--ref_model <model> --output <path> --token_count 4"
            )
        seq_path = Path(zsre_neighborhood_seq_targets_path)
        if not seq_path.exists():
            raise FileNotFoundError(
                f"[ZSRE] neighborhood seq-targets JSON does not exist: {seq_path}"
            )
        with seq_path.open("r", encoding="utf-8") as f:
            seq_data = json.load(f)
        if not isinstance(seq_data, list):
            raise ValueError("[ZSRE] Expected a JSON list of records.")
        for entry in seq_data:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("case_id")
            seq_ids = entry.get("neighborhood_seq_targets")
            if cid is None or seq_ids is None:
                continue
            external_neighborhood_cache[int(cid)] = {
                "seq_ids": seq_ids,
                "seq_decoded": entry.get("neighborhood_seq_targets_decoded"),
                "token_limit": entry.get("token_count"),
            }
        if not external_neighborhood_cache:
            raise ValueError(
                f"[ZSRE] No usable records found in {seq_path}; each entry must have "
                "'case_id' and 'neighborhood_seq_targets'."
            )
        print(
            f"[ZSRE] Loaded {len(external_neighborhood_cache)} reference records from {seq_path}."
        )

    # ------------------------------------------------------------
    # Load the full dataset, then apply --shuffle / --dataset_size_limit:
    #   1) full load (size=None)
    #   2) shuffle / sample
    # ------------------------------------------------------------
    # For mcf, prefer the user-supplied JSON path; otherwise fall back to the default loader.
    if ds_name == "mcf" and mcf_ds_path is not None:
        custom_path = Path(mcf_ds_path)
        if not custom_path.exists():
            raise FileNotFoundError(f"{custom_path} does not exist.")
        with open(custom_path, "r") as f:
            ds_full_raw = json.load(f)
        print(f"Loaded mcf dataset from {custom_path} with {len(ds_full_raw)} elements")
        records_all = [copy.deepcopy(rec) for rec in ds_full_raw]
    else:
        ds_full_obj = ds_class(DATA_DIR, tok=tok, size=None)
        records_all = [copy.deepcopy(ds_full_obj[i]) for i in range(len(ds_full_obj))]

    if selected_case_ids is not None:
        id_to_record = {rec["case_id"]: rec for rec in records_all}
        ds = [
            copy.deepcopy(id_to_record[cid])
            for cid in selected_case_ids
            if cid in id_to_record
        ]
        print(f"[ZSRE] reusing {len(ds)} records selected by the reference model.")
    else:
        if shuffle and seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            try:
                torch.manual_seed(seed)
            except Exception:
                pass
        ds = _select_dataset_records(records_all)
        selected_case_ids = [rec["case_id"] for rec in ds]
        if shuffle:
            print(f"[shuffle] selected {len(ds)} of {len(records_all)} records")
            for record in ds:
                try:
                    print(f"[shuffle] {record['case_id']}: {record['requested_rewrite']}")
                except Exception:
                    pass

    # Result filename template (also used in evaluate-only mode).
    case_result_template = str(run_dir / "{}_edits-case_{}.json")

    if external_neighborhood_cache:
        for rec in ds:
            cache_entry = external_neighborhood_cache.get(rec.get("case_id"))
            if not cache_entry:
                continue
            if cache_entry.get("seq_ids") is not None:
                rec["neighborhood_seq_targets"] = copy.deepcopy(cache_entry["seq_ids"])
            if cache_entry.get("seq_decoded") is not None:
                rec["neighborhood_seq_targets_decoded"] = copy.deepcopy(cache_entry["seq_decoded"])
            if cache_entry.get("token_limit") is not None:
                rec["neighborhood_token_limit"] = cache_entry["token_limit"]

    # Get cache templates
    cache_template = None
    if use_cache:
        if any(alg in alg_name for alg in ["MEMIT","AlphaEdit", "SUIT", "MEMIT_seq", "MEMIT_prune", "MEMIT_rect"]):
            cache_template = (
                KV_DIR
                / f"{model_name.replace('/', '_')}_MEMIT"
                / f"{ds_name}_layer_{{}}_clamp_{{}}_case_{{}}.npz"
            )
        else:
            cache_template = (
                KV_DIR
                / f"{model_name.replace('/', '_')}_{alg_name}"
                / f"{ds_name}_layer_{{}}_clamp_{{}}_case_{{}}.npz"
            )
        print(f"Will load cache from {cache_template}")
    if alg_name == "NSE":
        cache_template = (
                KV_DIR
                / f"{model_name.replace('/', '_')}_{alg_name}"
                / f"{ds_name}_layer_{{}}_clamp_{{}}_case_{{}}.npz"
        )
        for record in ds:
            # Retrieve k/v pair if already stored in cache
            cache_fname = (
                Path(
                    str(cache_template).format(
                        hparams.layers[-1], hparams.clamp_norm_factor, record["case_id"]
                    )
                )
                if cache_template is not None
                else None
            )
            data_loaded = False
            if (
                cache_fname is not None  # Require cache template
                and cache_fname.exists()  # Cache file must exist
            ):
                continue
            # Compute k/v pair if not loaded from cache
            if not data_loaded:
                context_templates = get_context_templates(model, tok)
                cur_z = compute_z(
                    model,
                    tok,
                    {"case_id": record["case_id"], **record["requested_rewrite"]},
                    hparams,
                    hparams.layers[-1],
                    context_templates,
                )
                if cache_fname is not None:
                    cache_fname.parent.mkdir(exist_ok=True, parents=True)
                    np.savez(
                        cache_fname,
                        **{
                            "v_star": cur_z.detach().cpu().numpy(),
                        },
                    )
                    print(f"Cached k/v pair at {cache_fname}")
                    
    if evaluate_only:
        # Skip editing and evaluate the supplied model weights as-is.
        edited_model = model
        exec_time = 0.0
        cnt = 0
        print("[evaluate_only] skipping the edit stage; evaluating the given model weights directly.")
    elif any(alg in alg_name for alg in ["AlphaEdit", "SUIT", "MEMIT_seq", "MEMIT_prune", "NSE"]):
        # Iterate through dataset
        W_out = nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
        model_name_lower = str(hparams.model_name).lower()

        if model_name_lower == "gpt2-xl":
            cache_c = torch.zeros((len(hparams.layers), W_out.shape[0], W_out.shape[0]), device="cpu")
            if alg_name in ("AlphaEdit", "SUIT"):
                P = torch.zeros((len(hparams.layers), W_out.shape[0], W_out.shape[0]), device="cpu")
                if alg_name == "SUIT":
                    Q = torch.zeros_like(P)
                    print(f"[Q-Init] initialized Q tensor: {tuple(Q.shape)} (gpt2-xl)")
        elif any(
            pattern in model_name_lower
            for pattern in ["gpt-j", "llama", "phi", "qwen"]
        ):
            cache_c = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
            if alg_name in ("AlphaEdit", "SUIT"):
                P = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
                if alg_name == "SUIT":
                    Q = torch.zeros_like(P)
                    print(
                        "[Q-Init] initialized Q tensor: "
                        f"{tuple(Q.shape)} (matching patterns: gpt-j/llama/phi/qwen)"
                    )
        else:
            # Default path for unknown models.
            cache_c = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
            if alg_name in ("AlphaEdit", "SUIT"):
                P = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
                print(f"Warning: model_name '{hparams.model_name}' not recognized, using default initialization")
                if alg_name == "SUIT":
                    Q = torch.zeros_like(P)
                    print(f"[Q-Init] initialized Q tensor: {tuple(Q.shape)} (unknown model)")
        del W_out
    # Default: Q is not used unless set above.
    Q = locals().get("Q", None)
    P_source = Q_source = U_source = S_source = "none"

    if not evaluate_only and alg_name in ("AlphaEdit", "SUIT"):
        if "P" not in locals():
            raise RuntimeError(
                f"null-space projector P required by {alg_name} is not initialized. "
                "Check the model/layer branching logic and the hparams (e.g. layers)."
            )

        P, Q, prep_meta = prepare_P_Q(
            model=model,
            tok=tok,
            hparams=hparams,
            model_name=str(model_name),
            ds=ds,
            P=P,
            Q=Q,
            get_project_fn=get_project,
            compute_ks_fn=compute_ks,
            get_context_templates_fn=get_context_templates,
            P_loc=P_loc,
            U_PARALEL=U_PARALEL,
            force_auto_save=bool(save_U_S or save_U_S_only),
        )
        P_source = prep_meta.get("P_source", "none")
        Q_source = prep_meta.get("Q_source", "none")
        U_source = prep_meta.get("U_source", "none")
        S_source = prep_meta.get("S_source", "none")

        if save_U_S_only:
            print("[U-Save] --save_U_S_only is set: computing/saving U/S only, then exiting.")
            print(f"[U-Save]   P_source={P_source}, U_source={U_source}, S_source={S_source}, Q_source={Q_source}")
            return
    # hs = get_module_input_output_at_words(
    #         model,
    #         tok,
    #         hparams.layers[-1],
    #         context_templates=[request["template"] for request in eval_ds],
    #         words=[request["subject"] for request in eval_ds],
    #         module_template=hparams.layer_module_tmp,
    #         fact_token_strategy=hparams.fact_token,
    #     )[1].T
    # torch.save(hs, "pre_edit_hs.pt")
    # del hs
    glue_save_location = str(run_dir) + '/' + 'glue_eval/'
    os.makedirs(glue_save_location, exist_ok=True)

    # evaluate_only + GLUE: run GLUE once. Exit when glue-only; otherwise continue.
    if evaluate_only and (evaluate_only_glue or evaluate_only_with_glue):
        glue_results = {"edit_num": -1}
        out_file = glue_save_location + "evaluate_only.json"
        glue_eval = GLUEEval(model, tok, number_of_tests=(None if run_glue_all else 100))
        glue_results = glue_eval.evaluate(
            glue_results,
            out_file,
            nli_flag=(False if glue_only_mmlu else True),
            sst_flag=(False if glue_only_mmlu else True),
            cola_flag=(False if glue_only_mmlu else True),
            rte_flag=(False if glue_only_mmlu else True),
            mmlu_flag=True,
            mrpc_flag=(False if glue_only_mmlu else True),
        )
        output_filename = out_file.replace('.json', '_glue.json')
        with open(output_filename, "w") as f:
            json.dump(glue_results, f, indent=4)
        if evaluate_only_glue and not evaluate_only_with_glue:
            return
    if not evaluate_only:
        cnt = 0
        for record_chunks in chunks(ds, num_edits):
            print(f"=================================================================={cnt+1}_edit==================================================================")
            # Is the chunk already done?
            already_finished = True
            for record in record_chunks:
                if not Path(
                    case_result_template.format(num_edits, record["case_id"])
                ).exists():
                    already_finished = False
                    break
            if already_finished:
                continue
            
            # Compute weight changes + record weights that changed
            case_ids = [record["case_id"] for record in record_chunks]
            args_conserve_memory = (
                dict(return_orig_weights_device=("cpu" if conserve_memory else "cuda"))
                if conserve_memory
                else dict()
            )
            etc_args = dict(cache_template=cache_template) if any(alg in alg_name for alg in ["ROME", "MEMIT","AlphaEdit", "SUIT", "MEMIT_seq", "MEMIT_prune", "NSE"]) else dict()
            seq_args = dict(cache_c=cache_c) if any(alg in alg_name for alg in ["AlphaEdit", "SUIT", "MEMIT_seq", "NSE"]) else dict()
            if alg_name == "FT":
                # Pass num_edits as batch size for FT only.
                etc_args["batch_size"] = num_edits
            # AlphaEdit receives P only; SUIT receives both P and Q.
            if alg_name in ("AlphaEdit", "SUIT"):
                if alg_name == "SUIT":
                    nc_args = dict(P=P, Q=Q)
                else:
                    nc_args = dict(P=P)
                print(f"[apply] passing P{' and Q' if alg_name == 'SUIT' else ''} to {alg_name}:")
                print(f"[apply]   P shape: {tuple(P.shape) if P is not None else 'None'}")
                print(f"[apply]   P source: {P_source}")
                print(f"[apply]   U source: {U_source}")
                print(f"[apply]   S source: {S_source}")
                if alg_name == "SUIT" and Q is not None:
                    print(f"[apply]   Q shape: {tuple(Q.shape)}")
                    print(f"[apply]   Q formula: I - U U^T")
                    print(f"[apply]   Q source: {Q_source}")
                    # Per-layer Q rank summary (disabled: exact rank computation is slow).
                    # q_ranks = []
                    # for layer_idx in range(Q.shape[0]):
                    #     try:
                    #         rank_i = torch.linalg.matrix_rank(Q[layer_idx,:,:]).item()
                    #         q_ranks.append(rank_i)
                    #     except Exception:
                    #         q_ranks.append("N/A")
                    # print(f"[apply]   Q ranks: {q_ranks}")
                    
                    # Fast alternative: Q trace (approximate rank proxy).
                    q_traces = []
                    for layer_idx in range(Q.shape[0]):
                        try:
                            trace_i = float(torch.trace(Q[layer_idx,:,:]).item())
                            q_traces.append(f"{trace_i:.1f}")
                        except Exception:
                            q_traces.append("N/A")
                    print(f"[apply]   Q traces (rank proxy): {q_traces}")
                elif alg_name == "SUIT":
                    print(f"[apply]   Q: None (SUIT expected Q; check prepare_P_Q)")
                    print(f"[apply]   Q source: {Q_source}")
            else:
                nc_args = dict()
            if cnt == 0 and downstream_eval_steps > 0 and not skip_initial_glue:#do initial GLUE EVAL WITH ORIGINAL MODEL
                glue_results = {'edit_num': -1}

                out_file = glue_save_location + "base.json"
                
                glue_eval = GLUEEval(model, tok, number_of_tests=(None if run_glue_all else 100))
                glue_results = glue_eval.evaluate(
                    glue_results,
                    out_file,
                    nli_flag=(False if glue_only_mmlu else True),
                    sst_flag=(False if glue_only_mmlu else True),
                    cola_flag=(False if glue_only_mmlu else True),
                    rte_flag=(False if glue_only_mmlu else True),
                    mmlu_flag=True,
                    mrpc_flag=(False if glue_only_mmlu else True),
                )

                #store the individual overall result file
                output_filename = out_file.replace('.json', '_glue.json')
                with open(output_filename, "w") as f:
                    json.dump(glue_results, f, indent=4)
            start = time()
            if any(alg in alg_name for alg in ["AlphaEdit", "SUIT", "MEMIT_seq", "NSE"]):
                edited_model, cache_c = apply_algo(
                    model,
                    tok,
                    [
                        {"case_id": record["case_id"], **rewrite_dict}
                        for record in record_chunks
                        for rewrite_dict in (
                            record["requested_rewrite"]
                            if isinstance(record["requested_rewrite"], list)
                            else [record["requested_rewrite"]]
                        )
                    ],
                    hparams,
                    **args_conserve_memory,
                    **etc_args,
                    **seq_args,
                    **nc_args,
                )
            elif alg_name == "MEMIT_prune":
                if cnt == 0:
                    edited_model, weights_copy = apply_algo(
                        model,
                        tok,
                        [
                            {"case_id": record["case_id"], **rewrite_dict}
                            for record in record_chunks
                            for rewrite_dict in (
                                record["requested_rewrite"]
                                if isinstance(record["requested_rewrite"], list)
                                else [record["requested_rewrite"]]
                            )
                        ],
                        hparams,
                        return_orig_weights=True,
                        **args_conserve_memory,
                        **etc_args,
                    )
                    # Initialize the upd_matrix dictionary
                    upd_matrix = {}
                else:
                    edited_model, _ = apply_algo(
                        model,
                        tok,
                        [
                            {"case_id": record["case_id"], **rewrite_dict}
                            for record in record_chunks
                            for rewrite_dict in (
                                record["requested_rewrite"]
                                if isinstance(record["requested_rewrite"], list)
                                else [record["requested_rewrite"]]
                            )
                        ],
                        hparams,
                        return_orig_weights=False,
                        **args_conserve_memory,
                        **etc_args,
                    )
                if cnt == (dataset_size_limit/num_edits) - 1:
                # Calculate the weight update matrix
                    with torch.no_grad():
                        for k, v in weights_copy.items():
                            current_weight = nethook.get_parameter(model, k)
                            upd_matrix[k] = current_weight - v.to("cuda")
                            # Calculate max singular value of the original weight
                            _, S_orig, _ = torch.svd(v)
                            max_sigma = S_orig.max().item()

                            # Adjust the upd_matrix singular values
                            U_upd, S_upd, V_upd = torch.svd(upd_matrix[k])
                            adjusted_S = torch.where(
                                S_upd > max_sigma,
                                torch.log(S_upd) - torch.log(torch.tensor(max_sigma, device='cuda')) + max_sigma,
                                S_upd
                            )
                            upd_matrix[k] = torch.matmul(U_upd, torch.matmul(torch.diag(adjusted_S), V_upd.t()))

                    # Apply the adjusted updates to the model
                    with torch.no_grad():
                        for k in upd_matrix:
                            original_weight = nethook.get_parameter(model, k)
                            adjusted_weight = original_weight + upd_matrix[k]
                            original_weight.copy_(adjusted_weight)
            else:
                edited_model, _ = apply_algo(
                    model,
                    tok,
                    [
                        {"case_id": record["case_id"], **rewrite_dict}
                        for record in record_chunks
                        for rewrite_dict in (
                            record["requested_rewrite"]
                            if isinstance(record["requested_rewrite"], list)
                            else [record["requested_rewrite"]]
                        )
                    ],
                    hparams,
                    return_orig_weights=False,
                    **args_conserve_memory,
                    **etc_args,
                )
            exec_time = time() - start
            cnt+=1
            print("Execution took", exec_time)
            # Evaluate new model
        
            if downstream_eval_steps > 0 and cnt % downstream_eval_steps == 0:
                glue_results = {
                            'edit_num': cnt*num_edits,
                            'case_id': case_ids
                            }

                out_file = glue_save_location + "case_{}.json".format(record["case_id"])#stores the last case ID of the batch

                glue_eval = GLUEEval(model, tok, number_of_tests=(None if run_glue_all else 100))
                glue_results = glue_eval.evaluate(
                    glue_results,
                    out_file,
                    nli_flag=(False if glue_only_mmlu else True),
                    sst_flag=(False if glue_only_mmlu else True),
                    cola_flag=(False if glue_only_mmlu else True),
                    rte_flag=(False if glue_only_mmlu else True),
                    mmlu_flag=True,
                    mrpc_flag=(False if glue_only_mmlu else True),
                )
                        
                #store the individual overall result file
                output_filename = out_file.replace('.json', '_glue.json')
                with open(output_filename, "w") as f:
                    json.dump(glue_results, f, indent=4)
    # hs = get_module_input_output_at_words(
    #         edited_model,
    #         tok,
    #         hparams.layers[-1],
    #         context_templates=[request["template"] for request in eval_ds],
    #         words=[request["subject"] for request in eval_ds],
    #         module_template=hparams.layer_module_tmp,
    #         fact_token_strategy=hparams.fact_token,
    #     )[1].T
    # torch.save(hs, "post_edit_hs_memit.pt")
    # Optionally save the fully edited model (accumulated edits) under run_dir/weights.
    # AlphaEdit edits the model in place, so `model` at loop end already reflects all edits.
    if model_save and not evaluate_only:
        weights_dir = run_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        try:
            model.save_pretrained(weights_dir)
            tok.save_pretrained(weights_dir)
            print(f"Saved final edited model (with all accumulated edits) to {weights_dir}")
        except Exception as e:
            print(f"Failed to save final edited model to {weights_dir} due to: {e}")
    start = time()
    gen_test_vars = [snips, vec]
    for record in ds:
        out_file = Path(case_result_template.format(num_edits, record["case_id"]))
        if out_file.exists():
            print(f"Skipping {out_file}; already exists")
            continue
        grouped_ids = (
            [record["case_id"]] if evaluate_only else case_ids
        )
        metrics = {
            "case_id": record["case_id"],
            "grouped_case_ids": grouped_ids,
            "num_edits": num_edits,
            "requested_rewrite": record["requested_rewrite"],
            "time": exec_time,
        }

        # Forward the CHED evaluation flag via kwargs (used only by CounterFact-style evaluators).
        # When --ched is set, ched_sentence is scored with the same criterion as paraphrase_prompts.
        eval_kwargs = {}
        if ds_name in ["mcf", "cf"] and ched:
            eval_kwargs["evaluate_ched"] = True
            
        metrics["post"] = ds_eval_method(
            edited_model,
            tok,
            record,
            *(
                gen_test_vars
                if record["case_id"] % generation_test_interval == 0
                else [None, None]
            ),
            **eval_kwargs,
        )
        # Dump metrics in .json
        with open(out_file, "w") as f:
            json.dump(metrics, f, indent=1)

        # Restore original weights
        # with torch.no_grad():
        #     for k, v in weights_copy.items():
        #         nethook.get_parameter(model, k)[...] = v.to("cuda")

        print("Evaluation took", time() - start)
    # ------------------------------------------------------------------
    # After the run, auto-invoke the score-summary script by default.
    # Output is written to <run_dir>/_scores_summary.json.
    # ------------------------------------------------------------------
    try:
        score_script = (Path(__file__).resolve().parent / "py" / "score_run.py").as_posix()
        run_dir_str = str(run_dir)
        output_path = str((run_dir / "_scores_summary.json"))
        cmd = [
            sys.executable if sys.executable else "python3",
            score_script,
            "--run-dir",
            run_dir_str,
            "--output",
            output_path,
        ]
        print(f"[auto-score] running score summary: {' '.join(cmd)}")
        subprocess.run(cmd, check=False)
        print(f"[auto-score] done: {output_path}")
    except Exception as e:
        print(f"[auto-score] Warning: auto score-summary failed: {e}")
        
def get_project(model, tok, layer, hparams):
    cov = get_cov(
        model,
        tok,
        hparams.rewrite_module_tmp.format(layer),
        hparams.mom2_dataset,
        hparams.mom2_n_samples,
        hparams.mom2_dtype,
    )
    U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    threshold = hparams.nullspace_threshold
    small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
    print(len(small_singular_indices))
    projector = U[:, small_singular_indices] @ U[:, small_singular_indices].T
    return projector.cpu()

def window(seq, n=2):
    "Returns a sliding window (of width n) over data from the iterable"
    "   s -> (s0,s1,...s[n-1]), (s1,s2,...,sn), ...                   "
    it = iter(seq)
    result = tuple(islice(it, n))
    if len(result) == n:
        yield result
    for elem in it:
        result = result[1:] + (elem,)
        yield result


def chunks(arr, n):
    """Yield successive n-sized chunks from arr."""
    for i in range(0, len(arr), n):
        yield arr[i : i + n]


def extract_values_from_log(log_file_path: str) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Extract key numerical values from run_log.txt.
    
    Args:
        log_file_path: path to run_log.txt.
        
    Returns:
        Tuple[List[float], List[float], List[float], List[float]]: 
        - (init_norms, target_norms, coefficients, cosine_similarities)
    """
    init_norms = []
    target_norms = []
    coefficients = []
    cosine_similarities = []
    
    # Regex patterns.
    norm_pattern = r'Init norm ([\d.]+) \| Delta norm [\d.]+ \| Target norm ([\d.]+)'
    # Multi-line-aware tensor pattern.
    tensor_pattern = r'tensor\(\[([^\]]+)\],\s*device=[^)]*requires_grad=True\)'
    cosine_pattern = r'Cosine similarity: ([\d.]+)'
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Extract Init norm and Target norm.
        norm_matches = re.findall(norm_pattern, content)
        for init_norm, target_norm in norm_matches:
            init_norms.append(float(init_norm))
            target_norms.append(float(target_norm))
        
        # Extract Coefficients tensor values (supports multi-line tensors).
        tensor_matches = re.findall(tensor_pattern, content, re.DOTALL)
        for tensor_content in tensor_matches:
            # Pull the numeric values out of the tensor body.
            numbers = re.findall(r'([+-]?[\d.]+)', tensor_content.replace('\n', ' ').replace('\r', ' '))
            for num_str in numbers:
                try:
                    coefficients.append(float(num_str))
                except ValueError:
                    continue
        
        # Extract cosine similarity values.
        cosine_matches = re.findall(cosine_pattern, content)
        for cosine in cosine_matches:
            cosine_similarities.append(float(cosine))
            
    except Exception as e:
        print(f"error while reading file: {e}")
        return [], [], [], []
    
    return init_norms, target_norms, coefficients, cosine_similarities


def calculate_averages(init_norms: List[float], target_norms: List[float], 
                      coefficients: List[float], cosine_similarities: List[float]) -> Tuple[float, float, float, int]:
    """
    Compute the three requested average values.
    
    Args:
        init_norms: list of Init norm values.
        target_norms: list of Target norm values.
        coefficients: list of coefficient tensor values.
        cosine_similarities: list of cosine similarity values.
        
    Returns:
        Tuple[float, float, float, int]: 
        - (init_target_diff_avg, coefficients_avg, cosine_avg, total_sets)
    """
    if not init_norms or not target_norms or not coefficients or not cosine_similarities:
        print("Warning: missing data; cannot compute averages.")
        return 0.0, 0.0, 0.0, 0
    
    # 1) Mean of |Init norm - Target norm|.
    init_target_diffs = [abs(init - target) for init, target in zip(init_norms, target_norms)]
    init_target_diff_avg = sum(init_target_diffs) / len(init_target_diffs)
    
    # 2) Mean of per-tensor means across coefficients.
    coefficients_avg = sum(coefficients) / len(coefficients)
    
    # 3) Mean cosine similarity.
    cosine_avg = sum(cosine_similarities) / len(cosine_similarities)
    
    # Total set count (assumes all lists have the same length).
    total_sets = len(init_norms)
    
    return init_target_diff_avg, coefficients_avg, cosine_avg, total_sets


def analyze_run_log_and_append_results(run_dir: Path):
    """
    Analyse run_log.txt, compute averages, and append the summary to the file.
    
    Args:
        run_dir: path to the run directory.
    """
    log_file_path = run_dir / "run_log.txt"
    
    if not log_file_path.exists():
        print(f"Warning: run_log.txt not found: {log_file_path}")
        return
    
    try:
        print(f"[log-analysis] analysing file: {log_file_path}")
        
        # Extract values.
        init_norms, target_norms, coefficients, cosine_similarities = extract_values_from_log(str(log_file_path))
        
        if not init_norms:
            print("[log-analysis] Warning: no data found in the log file.")
            return
        
        print(f"[log-analysis] extracted data:")
        print(f"  - Init/Target norm pairs: {len(init_norms)}")
        print(f"  - coefficients: {len(coefficients)}")
        print(f"  - cosine similarities: {len(cosine_similarities)}")
        
        # Compute averages.
        init_target_diff_avg, coefficients_avg, cosine_avg, total_sets = calculate_averages(
            init_norms, target_norms, coefficients, cosine_similarities
        )
        
        # Compose the summary string.
        result_text = f"""
=== Analysis summary ===
Total set count: {total_sets}
1. Mean |Init norm - Target norm|: {init_target_diff_avg:.6f}
2. Mean of coefficient tensor values: {coefficients_avg:.6f}
3. Mean cosine similarity: {cosine_avg:.6f}
"""
        
        # Append the summary to the log file.
        with open(log_file_path, 'a', encoding='utf-8') as f:
            f.write(result_text)
            
        print(f"[log-analysis] summary appended to {log_file_path}")
        print(result_text.strip())
        
    except Exception as e:
        print(f"[log-analysis] error: {e}")


if __name__ == "__main__":
    import argparse

    # Debug check for --U_PARALEL (informational only; does not gate execution).
    import sys
    if "--U_PARALEL" in sys.argv:
        print("--U_PARALEL flag is set.")
    else:
        print("--U_PARALEL flag is not set (informational; continuing).")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alg_name",
        choices=["SUIT","AlphaEdit","MEMIT_rect", "MEMIT_seq","MEMIT_prune", "MEMIT", "ROME", "PMET", "FT", "MEND","NSE"],
        default="ROME",
        help="Editing algorithm to use. Results are saved in results/<alg_name>/<run_id> (or results/<alg_name>/<run_name> if --run_name is provided), "
        "where a new run_id is generated on each run. "
        "If continuing from previous run, specify the run_id in --continue_from_run.",
        required=True,
    )
    # --number_of_tests removed: fixed to 100 unless --run_glue_all is set (full sample).
    parser.add_argument(
        "--run_glue_all",
        dest="run_glue_all",
        action="store_true",
        help="If set, evaluate GLUE/MMLU on the full dataset without a sample cap.",
    )
    parser.add_argument(
        "--model_name",
        default="gpt2-xl",
        help="Model to edit.",
        required=True,
    )
    parser.add_argument(
        "--hparams_fname",
        type=str,
        default="Llama3-8B.json",
        help="Name of hyperparameters file, located in the hparams/<alg_name> folder.",
        required=True,
    )
    parser.add_argument(
        "--ds_name",
        choices=["mcf", "cf", "zsre", "mquake"],
        default="mcf",
        help="Dataset to perform evaluations on. Options: MultiCounterFact (mcf), CounterFact (cf), zsRE (zsre), mQuAKE (mquake).",
    )
    parser.add_argument(
        "--zsre_neighborhood_seq_targets_path",
        type=str,
        default=None,
        help="Path to the JSON produced by scripts/build_zsre_seq_cache.py, "
             "containing neighborhood_seq_targets per case_id. Required when --ds_name=zsre.",
    )
    parser.add_argument(
        "--mcf_ds_path",
        type=str,
        default=None,
        help="When ds_name is 'mcf', path to a JSON dataset file to load instead of the default loader.",
    )
    parser.add_argument(
        "--continue_from_run",
        type=str,
        default=None,
        help="If continuing from previous run, set to run_id. Otherwise, leave as None.",
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Truncate CounterFact to first n records.",
    )
    parser.add_argument(
        "--skip_generation_tests",
        dest="skip_generation_tests",
        action="store_true",
        help="Only run fast probability-based tests without slow generation tests. "
        "Useful for quick debugging and hyperparameter sweeps.",
    )
    parser.add_argument(
        "--generation_test_interval",
        type=int,
        default=1,
        help="One generation test is performed every [flag_value] iterations. If -1, generation tests are skipped.",
    )
    parser.add_argument(
        "--conserve_memory",
        dest="conserve_memory",
        action="store_true",
        help="Reduce memory usage during evaluation at the cost of a minor slowdown. "
        "Backs up model weights on CPU instead of GPU.",
    )
    parser.add_argument(
        "--num_edits",
        type=int,
        default=1,
        help="Number of rewrites to perform simultaneously.",
    )
    parser.add_argument(
        "--use_cache",
        dest="use_cache",
        action="store_true",
        help="Use cached k/v pairs",
    )
    parser.add_argument(
        "--downstream_eval_steps",
        type=int,
        default=0,
        help="If we want to do sequential editing or not",
    )
    parser.add_argument(
        "--skip_initial_glue",
        dest="skip_initial_glue",
        action="store_false",
        help="Run an initial (pre-edit) GLUE evaluation. Default skips it; this flag enables it.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Custom folder name under results/<alg_name> for saving outputs (e.g., my_experiment). If omitted, uses run_XXX.",
    )
    parser.add_argument(
        "--P_loc",
        type=str,
        default=None,
        help="Path to precomputed null-space projector tensor (e.g., null_space_project.pt) to use for AlphaEdit. If set, skips computing P.",
    )
    parser.add_argument(
        "--shuffle",
        dest="shuffle",
        action="store_true",
        help="Shuffle the dataset before sampling. Combined with --dataset_size_limit, picks k random samples.",
    )
    parser.add_argument(
        "--evaluate_only",
        dest="evaluate_only",
        action="store_true",
        help="Skip the edit stage and evaluate the provided model weights directly.",
    )
    parser.add_argument(
        "--evaluate_only_glue",
        dest="evaluate_only_glue",
        action="store_true",
        help="With --evaluate_only, run GLUE once and skip other evaluations.",
    )
    parser.add_argument(
        "--evaluate_only_with_glue",
        dest="evaluate_only_with_glue",
        action="store_true",
        help="With --evaluate_only, run GLUE once and then continue with the main dataset evaluation (MCF/CF/...).",
    )
    parser.add_argument(
        "--glue_only_mmlu",
        dest="glue_only_mmlu",
        action="store_true",
        help="During GLUE evaluation, run only MMLU and skip the other tasks.",
    )
    parser.add_argument(
        "--U_PARALEL",
        dest="U_PARALEL",
        action="store_true",
        help="If set, use PARALEL-suffixed U/S files (e.g., *_PARALEL.pt).",
    )
    parser.add_argument(
        "--U_nullspace_threshold",
        type=float,
        default=None,
        help="(SUIT/AlphaEdit) U-based null-space energy threshold. Accepts a percent (10-90) or a 0-1 ratio.",
    )
    parser.add_argument(
        "--save_U_S",
        dest="save_U_S",
        action="store_true",
        help="If set, compute and save U/S matrices even if they don't exist.",
    )
    parser.add_argument(
        "--save_U_S_only",
        dest="save_U_S_only",
        action="store_true",
        help="If set, compute U/S (with optional Q) and exit immediately after saving.",
    )
    # --test_sangwoo removed: that behaviour is now the default.
    parser.add_argument(
        "--model_save",
        dest="model_save",
        action="store_true",
        help="After the loop, save the fully edited model and tokenizer to run_dir/weights.",
    )
    parser.add_argument(
        "--force_llama_fix",
        dest="force_llama_fix",
        action="store_true",
        help="Force LLaMA-specific token/logit adjustments even when model_name is a local path lacking 'llama'.",
    )
    parser.add_argument(
        "--ched",
        dest="ched",
        action="store_true",
        help="Score ched_sentence with the same criterion as paraphrase_prompts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for sampling alignment with edit_eval.py",
    )
    parser.set_defaults(skip_generation_tests=False, conserve_memory=False, shuffle=False, skip_initial_glue=True, ched=False)
    args = parser.parse_args()

    main(
        args.alg_name,
        args.model_name,
        args.hparams_fname,
        args.ds_name,
        args.mcf_ds_path,
        args.dataset_size_limit,
        args.continue_from_run,
        args.skip_generation_tests,
        args.generation_test_interval,
        args.conserve_memory,
        dir_name=args.alg_name,
        run_name=args.run_name,
        num_edits=args.num_edits,
        use_cache=args.use_cache,
        P_loc=args.P_loc,
        seed=args.seed,
        shuffle=args.shuffle,
        evaluate_only=args.evaluate_only,
        force_llama_fix=args.force_llama_fix,
        downstream_eval_steps=args.downstream_eval_steps,
        skip_initial_glue=args.skip_initial_glue,
        evaluate_only_glue=args.evaluate_only_glue,
        evaluate_only_with_glue=args.evaluate_only_with_glue,
        glue_only_mmlu=args.glue_only_mmlu,
        U_PARALEL=args.U_PARALEL,
        save_U_S=args.save_U_S,
        save_U_S_only=args.save_U_S_only,
        model_save=args.model_save,
        run_glue_all=args.run_glue_all,
        ched=args.ched,
        zsre_neighborhood_seq_targets_path=args.zsre_neighborhood_seq_targets_path,
        U_nullspace_threshold=args.U_nullspace_threshold,
    )
