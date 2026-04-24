import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch

# Project-root-relative precomputation locations. Resolved from this file's path
# so that the code works regardless of where the repo is checked out.
_SUIT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SUIT_PRECOMP_ROOT = _SUIT_PROJECT_ROOT / "_precomputation"
SUIT_US_DEFAULT_ROOT = _SUIT_PRECOMP_ROOT / "suit_U_S"
SUIT_P_DEFAULT_ROOT = _SUIT_PRECOMP_ROOT / "P_null_space_threshold"


def _select_columns_by_energy(
    U_src: torch.Tensor,
    S_vec: torch.Tensor,
    layer_idx: int,
    *,
    threshold: float,
    ) -> torch.Tensor:
    S_vec = S_vec.to(U_src.device)

    thr = float(threshold)
    if thr > 1.0:
        thr = thr / 100.0
    thr = max(0.0, min(1.0, thr))

    S_abs = S_vec.abs()
    print("########## Energy-weighted column selection ##########")
    S_sq = S_abs * S_abs
    total = S_sq.sum()
    if total <= 0 or S_sq.numel() == 0:
        print(
            f"[Q-Build] layer {layer_idx}: invalid S (sum={total.item() if torch.is_tensor(total) else total}); using full U"
        )
        return U_src

    vals, idx = torch.sort(S_sq, descending=True)
    target = thr * total
    csum = torch.cumsum(vals, dim=0)
    k = torch.searchsorted(csum, target, right=True).item()
    if k == 0:
        k = 1
    sel_idx = idx[:k]
    coverage = (vals[:k].sum() / total).item()
    print(
        f"[Q-Build] layer {layer_idx}: selected {k}/{S_sq.numel()} cols (coverage ~ {coverage*100:.2f}% for threshold={thr*100:.2f}%)"
    )
    return U_src[:, sel_idx]


def prepare_P_Q(
    *,
    model: Any,
    tok: Any,
    hparams: Any,
    model_name: str,
    ds: Sequence[Dict[str, Any]],
    P: torch.Tensor,
    Q: Optional[torch.Tensor],
    get_project_fn: Callable[[Any, Any, int, Any], torch.Tensor],
    compute_ks_fn: Callable[..., torch.Tensor],
    get_context_templates_fn: Callable[[Any, Any], Any],
    P_loc: Optional[str] = None,
    U_PARALEL: bool = False,
    force_auto_save: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, str]]:
    """Prepare the P/U/S/Q tensors required for SUIT updates (Q = I - U Uᵀ from energy-selected U columns)."""

    if P is None:
        raise RuntimeError(
            "null-space projector P is not initialized. "
            "Check the model/layer branch logic and hparams (e.g. `layers`)."
        )

    meta: Dict[str, str] = {
        "P_source": "computed",
        "Q_source": "none",
        "U_source": "none",
        "S_source": "none",
    }

    def _format_threshold_for_filename(threshold: float) -> str:
        """Format nullspace_threshold for use in filenames.

        Examples: 0.001 -> "0p001", 0.01 -> "0p01", 2e-2 -> "0p02", 0.005 -> "0p005".
        """
        # Normalise scientific notation to a plain decimal string.
        threshold_float = float(threshold)
        
        # Keep up to 6 decimal places (enough for values like 0.000001).
        threshold_str = f"{threshold_float:.6f}".rstrip('0').rstrip('.')
        
        if '.' in threshold_str:
            # Decimal case: "0.001" -> "0p001".
            parts = threshold_str.split('.')
            if len(parts) == 2:
                integer_part = parts[0]
                decimal_part = parts[1]  # Preserve leading zeros ("0.001" -> "001").
                if integer_part == '0' or integer_part == '':
                    return f"0p{decimal_part}"
                else:
                    return f"{integer_part}p{decimal_part}"
        
        # Integer case.
        return str(int(threshold_float))

    def _compute_and_cache_P() -> None:
        """Compute P and save it under a filename keyed by nullspace_threshold."""
        for idx, layer in enumerate(hparams.layers):
            P[idx, :, :] = get_project_fn(model, tok, layer, hparams)
        
        # Encode nullspace_threshold in the filename.
        threshold = getattr(hparams, "nullspace_threshold", None)
        if threshold is not None:
            threshold_str = _format_threshold_for_filename(threshold)
            SUIT_P_DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)

            save_path = SUIT_P_DEFAULT_ROOT / f"P_null_{threshold_str}.pt"
            torch.save(P, save_path)
            print(f"[P-Save] saved null-space projector P to: {save_path}")
            print(f"[P-Save]   nullspace_threshold={threshold}")
            print(f"[P-Save]   P shape: {tuple(P.shape)}")
        else:
            fallback_path = SUIT_P_DEFAULT_ROOT / "P_null_space_project.pt"
            SUIT_P_DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
            torch.save(P, fallback_path)
            print(f"[P-Save] Warning: nullspace_threshold unset; saved to fallback path: {fallback_path}")

    # P resolution precedence:
    #   1) explicit --P_loc if the file exists
    #   2) default path derived from nullspace_threshold (auto-resolve)
    #   3) compute from scratch and save to the default path
    threshold = getattr(hparams, "nullspace_threshold", None)
    default_P_path: Optional[Path] = None
    if threshold is not None:
        default_P_path = SUIT_P_DEFAULT_ROOT / f"P_null_{_format_threshold_for_filename(threshold)}.pt"

    if P_loc is not None and os.path.exists(P_loc):
        P = torch.load(P_loc, map_location="cpu")
        meta["P_source"] = f"loaded from {P_loc}"
        print(f"[P-Load] loaded P via --P_loc: {P_loc}  shape={tuple(P.shape)}")
    elif default_P_path is not None and default_P_path.exists():
        P = torch.load(default_P_path, map_location="cpu")
        meta["P_source"] = f"loaded from {default_P_path}"
        print(f"[P-Load] auto-loaded P from default path: {default_P_path}  shape={tuple(P.shape)}")
    else:
        if P_loc is not None:
            print(f"[P-Compute] Warning: --P_loc '{P_loc}' does not exist; computing P.")
        elif default_P_path is not None:
            print(f"[P-Compute] No P at default path '{default_P_path}'; computing fresh.")
        else:
            print("[P-Compute] nullspace_threshold not set; computing P and saving to fallback path.")
        _compute_and_cache_P()
        if default_P_path is not None:
            meta["P_source"] = f"computed and saved to {default_P_path}"
        else:
            meta["P_source"] = f"computed and saved to {SUIT_P_DEFAULT_ROOT / 'P_null_space_project.pt'}"

    suffix = "_PARALEL" if U_PARALEL else ""

    def _resolve_u_directory() -> Path:
        model_name_lower = str(model_name).lower()
        if "llama" in model_name_lower and "13b" in model_name_lower:
            u_dir = "U_llama2-13b_5_6_7"
        elif "llama" in model_name_lower:
            u_dir = "U_llama"
        elif "gpt-j-6b" in model_name_lower:
            u_dir = "U_gpt-j-6b"
        elif "gpt2-xl" in model_name_lower:
            u_dir = "U_gpt2-xl"
        elif "qwen" in model_name_lower:
            u_dir = "U_qwen"
        elif "phi-1_5" in model_name_lower or "phi" in model_name_lower:
            u_dir = "U_phi-1_5"
        else:
            u_dir = "U"
        # Build a per-model subdirectory under the default suit_U_S root.
        return SUIT_US_DEFAULT_ROOT / u_dir

    U_loc = _resolve_u_directory() / f"U_all_layers{suffix}.pt"
    S_loc = U_loc.parent / f"S_all_layers{suffix}.pt"

    U_tensor: Optional[torch.Tensor] = None
    S_list_loaded: Optional[Sequence[torch.Tensor]] = None

    def _build_Q_from_US(
        U_stack: torch.Tensor,
        S_stack: Optional[Sequence[torch.Tensor]],
        init_log_prefix: str,
        meta_label: str,
        failure_msg: str,
    ) -> Optional[str]:
        nonlocal Q
        try:
            if Q is None:
                Q = torch.zeros_like(P)
                print(f"{init_log_prefix} initialized Q tensor: {tuple(Q.shape)}")
            for layer_idx in range(len(hparams.layers)):
                U_src = U_stack[layer_idx, :, :]
                if S_stack is not None:
                    try:
                        U_layer = _select_columns_by_energy(
                            U_src,
                            S_stack[layer_idx],
                            layer_idx,
                            threshold=getattr(hparams, "U_nullspace_threshold", 0.0),
                        )
                    except Exception as exc:
                        U_layer = U_src
                        print(f"[Q-Build] layer {layer_idx}: selection failed due to {exc}; using full U")
                else:
                    U_layer = U_src

                d = U_layer.shape[0]
                I_cpu = torch.eye(d, dtype=torch.float32)
                Q[layer_idx, :, :] = I_cpu - (U_layer @ U_layer.T)
                print(
                    f"[Q-Build] layer {layer_idx}: Q = I - U U^T (built from newly computed U)"
                )
                print(f"[Q-Build]   U_layer shape: {tuple(U_layer.shape)}")
                print(f"[Q-Build]   Q[{layer_idx}] shape: {tuple(Q[layer_idx, :, :].shape)}")
                print(f"[Q-Build]   Q[{layer_idx}] trace: {torch.trace(Q[layer_idx, :, :]).item():.1f}")

            print("[Q-Build] Q for all layers built from newly computed U.")
            return meta_label
        except Exception as exc:
            print(f"{failure_msg} {exc}")
            return None

    def _prompt_user_for_us_build(reason: str) -> bool:
        print(f"[U-Save] {reason}")
        print("[U-Save] auto-accepting U/S computation.")
        return True

    if U_loc.exists():
        U_tensor = torch.load(U_loc, map_location="cpu")
        meta["U_source"] = f"loaded from {U_loc}"
        print("[U-Load] loaded U from the existing path.")
        print(f"[U-Load]   path: {U_loc}")
        print(f"[U-Load]   shape: {tuple(U_tensor.shape)}")
        print(f"[U-Load]   file size: {U_loc.stat().st_size / (1024*1024):.2f} MB")

        try:
            if S_loc.exists():
                S_list_loaded = torch.load(S_loc, map_location="cpu")
                meta["S_source"] = f"loaded from {S_loc}"
                print("[U-Load] also loaded matching S singular values.")
                print(f"[U-Load]   S path: {S_loc}")
                print(f"[U-Load]   S file size: {S_loc.stat().st_size / (1024*1024):.2f} MB")
            else:
                S_list_loaded = None
                print("[U-Load] Info: S_all_layers.pt not found; using full U without threshold filtering")
        except Exception as exc:
            S_list_loaded = None
            print(f"[U-Load] Warning: failed to load S_all_layers.pt due to {exc}; using full U")

        label = _build_Q_from_US(
            U_tensor,
            S_list_loaded,
            "[Q-Init][U-Load]",
            f"computed from U loaded from {U_loc}",
            "[SUIT] Warning: failed to build Q from loaded U due to",
        )
        if label is not None:
            meta["Q_source"] = label
    else:
        should_build = _prompt_user_for_us_build(
            f"[U] U file does not exist at: {U_loc}"
        )
        if not should_build:
            raise RuntimeError(
                "SUIT requires U/S data and on-the-fly computation was declined. "
                "Provide the precomputed files at the expected path or permit computation, then retry."
            )

        print(f"[U-Save] starting U/S/Q computation. Target path: {U_loc}")

        from util import nethook  # Local import to avoid circular dependencies.

        W_out = nethook.get_parameter(
            model,
            f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight",
        )
        model_name_lower = str(hparams.model_name).lower().replace("/", "_").replace("-", "_")
        if model_name_lower == "gpt2_xl":
            U_tensor = torch.zeros((len(hparams.layers), W_out.shape[0], W_out.shape[0]), device="cpu")
        elif any(pattern in model_name_lower for pattern in ["gpt_j", "llama", "phi", "qwen"]):
            U_tensor = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
        else:
            raise ValueError(
                f"Unsupported model_name '{hparams.model_name}' in U initialization. "
                "Supported patterns: gpt2-xl, gpt-j, llama, phi models"
            )
        del W_out

        try:
            u_root = U_loc.parent
            u_root.mkdir(parents=True, exist_ok=True)
            print(f"[U-Save] Using directory: {u_root}")
        except Exception as exc:
            print(f"[U-Save] Warning: failed to prepare save dir due to {exc}")

        S_list: List[torch.Tensor] = []
        compute_time_records: List[Tuple[Any, float]] = []
        svd_compute_time_records: List[Tuple[Any, float]] = []
        S_loc = u_root / f"S_all_layers{suffix}.pt"

        def _build_u_requests() -> List[Dict[str, Any]]:
            """Load (prompt, subject) triples from the project-default file used to form k-vectors for SVD."""
            source_path = _SUIT_PROJECT_ROOT / "data" / "PARALEL10000_sbj.json"

            if not source_path.exists():
                raise FileNotFoundError(
                    "[U-Save] Could not find the subject data file required for SUIT U/S: "
                    f"{source_path}. Place the file at this location."
                )

            try:
                with open(source_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception as exc:
                raise RuntimeError(
                    f"[U-Save] Exception while reading {source_path}."
                ) from exc

            if isinstance(raw, list) and raw:
                if all(isinstance(x, dict) and "requested_rewrite" in x for x in raw):
                    tmp: List[Dict[str, Any]] = []
                    for item in raw:
                        rr = item.get("requested_rewrite")
                        if isinstance(rr, list):
                            tmp.extend(rr)
                        elif isinstance(rr, dict):
                            tmp.append(rr)
                    print(
                        f"[U-Save] using {len(tmp)} requested_rewrite entries from {source_path}."
                    )
                    return tmp
                if all(isinstance(x, dict) and ("prompt" in x and "subject" in x) for x in raw):
                    print(
                        f"[U-Save] using {len(raw)} prompt/subject entries from {source_path}."
                    )
                    return raw

            raise ValueError(
                f"[U-Save] Unrecognized format in {source_path}. "
                "Expected a list of requested_rewrite entries or prompt/subject entries."
            )

        u_requests = _build_u_requests()

        context_templates = get_context_templates_fn(model, tok)
        print(f"[U-Save] computing U over {len(u_requests)} requests.")

        for idx, layer in enumerate(hparams.layers):
            try:
                print(f"[U-Save] computing ks at layer {layer}...")
                cuda_available = torch.cuda.is_available()
                if cuda_available:
                    torch.cuda.synchronize()
                ks_start = time.perf_counter()
                layer_ks = compute_ks_fn(model, tok, u_requests, hparams, layer, context_templates).T
                if cuda_available and layer_ks.is_cuda:
                    torch.cuda.synchronize()
                ks_elapsed = time.perf_counter() - ks_start
                compute_time_records.append((layer, ks_elapsed))
                print(f"[U-Save][Timing] layer={layer} compute_ks_fn took {ks_elapsed:.2f}s")
                try:
                    layer_ks = (P[idx, :, :].cuda() @ layer_ks)
                    print(f"[U-Save] Applied P @ ks at layer index {idx} (layer={layer})")
                except Exception as exc:
                    print(f"[U-Save] Warning: failed to apply P @ ks at layer index {idx}: {exc}")
                print(
                    f"[U-Save] layer={layer} layer_ks shape={tuple(layer_ks.shape)} "
                    f"(d={layer_ks.shape[0]}, n={layer_ks.shape[1]})"
                )

                print(f"[U-Save] computing SVD at layer {layer}...")
                svd_uses_cuda = layer_ks.is_cuda and torch.cuda.is_available()
                if svd_uses_cuda:
                    torch.cuda.synchronize()
                    svd_start_event = torch.cuda.Event(enable_timing=True)
                    svd_end_event = torch.cuda.Event(enable_timing=True)
                    svd_start_event.record()
                svd_cpu_start = time.perf_counter()
                U_pre, S_pre, Vh_pre = torch.linalg.svd(layer_ks, full_matrices=True)
                if svd_uses_cuda:
                    svd_end_event.record()
                    torch.cuda.synchronize()
                    svd_compute_elapsed = svd_start_event.elapsed_time(svd_end_event) / 1000.0
                else:
                    svd_compute_elapsed = 0.0
                svd_cpu_elapsed = time.perf_counter() - svd_cpu_start
                if not svd_uses_cuda:
                    svd_compute_elapsed = svd_cpu_elapsed
                svd_compute_time_records.append((layer, svd_compute_elapsed))
                print(f"[U-Save][Timing] layer={layer} torch.linalg.svd took {svd_compute_elapsed:.4f}s")
                print(f"[U-Save][SVD] U={tuple(U_pre.shape)}, S={tuple(S_pre.shape)}, Vh={tuple(Vh_pre.shape)}")
                print(f"[U-Save][SVD] Singular values range: {S_pre.min().item():.6f} ~ {S_pre.max().item():.6f}")
                print(f"[U-Save][SVD] Non-zero singular values: {(S_pre > 1e-10).sum().item()}")

                U_tensor[idx, :, :] = U_pre.detach().cpu()
                S_list.append(S_pre.detach().cpu())
                print(f"[U-Save] U[{idx}] shape: {tuple(U_tensor[idx, :, :].shape)} (d x d matrix)")
            except Exception as exc:
                print(f"[U-Save] Warning: layer {layer} save failed due to {exc}")
                compute_time_records.append((layer, float("nan")))
                svd_compute_time_records.append((layer, float("nan")))
            finally:
                try:
                    layer_ks = layer_ks.cpu()
                    del layer_ks, U_pre, S_pre, Vh_pre
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        try:
            torch.save(U_tensor, U_loc)
            meta["U_source"] = f"newly computed and saved to {U_loc}"
            print("[U-Save] saved newly computed U matrix.")
            print(f"[U-Save]   path: {U_loc}")
            print(f"[U-Save]   U shape: {tuple(U_tensor.shape)}")
            print(f"[U-Save]   U file size: {U_loc.stat().st_size / (1024*1024):.2f} MB")
        except Exception as exc:
            print(f"[U-Save] Error saving U: {exc}")
            print(f"[U-Save] U is None: {U_tensor is None}")
            if U_tensor is not None:
                print(f"[U-Save] U type: {type(U_tensor)}")
            raise

        try:
            torch.save(S_list, S_loc)
            meta["S_source"] = f"newly computed and saved to {S_loc}"
            print("[U-Save] also saved matching S singular values.")
            print(f"[U-Save]   S path: {S_loc}")
            print(f"[U-Save]   number of S layers: {len(S_list)}")
            print(f"[U-Save]   S file size: {S_loc.stat().st_size / (1024*1024):.2f} MB")
        except Exception as exc:
            print(f"[U-Save] Warning: failed to save S due to {exc}")

        time_log_path = u_root / f"time_log{suffix}.txt"
        try:
            with open(time_log_path, "a", encoding="utf-8") as f:
                now = datetime.now().isoformat(timespec="seconds")
                f.write(f"[{now}] U/S computation timing log\n")
                f.write("  [compute_ks_fn] per-layer seconds\n")
                total_compute = 0.0
                total_svd_compute = 0.0
                for layer_tag, secs in compute_time_records:
                    if secs == secs:  # NaN guard
                        total_compute += secs
                    f.write(f"    layer={layer_tag}: {secs:.4f}\n")
                f.write("  [torch.linalg.svd] per-layer seconds\n")
                for layer_tag, secs in svd_compute_time_records:
                    if secs == secs:
                        total_svd_compute += secs
                    f.write(f"    layer={layer_tag}: {secs:.4f}\n")
                f.write(f"  total_compute_ks_time={total_compute:.4f}\n")
                f.write(f"  total_svd_time={total_svd_compute:.4f}\n")
                f.write("\n")
            print(f"[U-Save][Timing] wrote timing log to: {time_log_path}")
        except Exception as exc:
            print(f"[U-Save][Timing] Warning: failed to write timing log: {exc}")

        label = _build_Q_from_US(
            U_tensor,
            S_list,
            "[Q-Init][U-Compute]",
            f"computed from newly calculated U (saved to {U_loc})",
            "[SUIT] Warning: failed to build Q from computed U due to",
        )
        if label is not None:
            meta["Q_source"] = label

    return P, Q, meta

