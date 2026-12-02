![SUIT](image/suit-banner.png)

# SUIT: Knowledge Editing with Subspace-Aware Key-Value Mappings

[![ICLR 2026](https://img.shields.io/badge/ICLR-2026-blue)](https://openreview.net/forum?id=qz3BkyyHWJ)
[![arXiv](https://img.shields.io/badge/arXiv-2509.24502-b31b1b)](https://arxiv.org/abs/2509.24502)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official implementation of **SUIT** (**SU**bspace knowledge ed**IT**), accepted at **ICLR 2026**.

- Paper: [arXiv:2509.24502](https://arxiv.org/abs/2509.24502)
- ICLR 2026 page: [iclr.cc/virtual/2026/poster/10007192](https://iclr.cc/virtual/2026/poster/10007192)
- Authors: Haewon Park, Sangwoo Kim, Yohan Jo

SUIT computes key and value vectors **only within the subspace of edit-critical features**, minimizing unintended perturbations to preserved knowledge while maintaining editing performance. On LLaMA-3, GPT-J, and Qwen2.5, SUIT improves knowledge preservation over prior editors at matched edit success.

## News

- **2026.04**: Code released.
- SUIT has been accepted at **ICLR 2026**.

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Supported Models](#supported-models)
- [Datasets](#datasets)
- [Quick Start](#quick-start)
- [Results layout](#results-layout)
- [Evaluation Metrics](#evaluation-metrics)
- [Analysis](#analysis)
- [Configuration](#configuration)
- [Repository Structure](#repository-structure)
- [Troubleshooting](#troubleshooting)
- [Related Repositories](#related-repositories)
- [Citation](#citation)
- [Acknowledgment](#acknowledgment)

## Requirements

A single GPU with at least 40 GB of VRAM is recommended.

```
torch==2.6.0
einops==0.8.1
higher==0.2.1
hydra-core==1.3.2
transformers==4.51.3
datasets==2.21.0
matplotlib==3.10.3
spacy==3.4.1
scipy==1.15.2
scikit-learn==1.6.1
nltk==3.9.1
```

## Installation

```bash
git clone https://github.com/holi-lab/SUIT.git
cd SUIT
pip install -r requirements.txt
```

`meta-llama/Meta-Llama-3-8B-Instruct` is a gated model on Hugging Face. Request access on its model page and log in with `huggingface-cli login` before the first run.

## Supported Models

| Model | `--model_name` | `--hparams_fname` |
|---|---|---|
| GPT-J-6B | `EleutherAI/gpt-j-6B` | `GPT-J-6B.json` |
| LLaMA-3-8B-Instruct | `meta-llama/Meta-Llama-3-8B-Instruct` | `Llama3-8B.json` |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `Qwen2.5-7B.json` |

Per-model settings are summarized in [`hparams/SUIT/README.md`](hparams/SUIT/README.md).

## Datasets

Evaluation data is included under [`data/`](data/). Select a dataset with `--ds_name`:

| `--ds_name` | Dataset |
|---|---|
| `mcf` | MultiCounterFact |
| `cf` | CounterFact |
| `zsre` | zsRE |
| `mquake` | MQuAKE |

For `mcf`, `--mcf_ds_path` loads a specific JSON file instead of the default loader. Per-model subsets are in `data/mcf_known/<model>/`. See [`data/README.md`](data/README.md) for a description of each file.

## Quick Start

### 1. Edit LLaMA-3-8B on counterfact using SUIT

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m experiments.evaluate \
  --alg_name=SUIT \
  --model_name=meta-llama/Meta-Llama-3-8B-Instruct \
  --hparams_fname=Llama3-8B.json \
  --ds_name=mcf \
  --mcf_ds_path=data/mcf_known/llama3/random_1000.json \
  --dataset_size_limit=1000 \
  --num_edits=100 \
  --seed=42 \
  --run_name=llama3_suit \
  --U_PARALEL \
  --skip_generation_tests
```

For the other models, change `--model_name`, `--hparams_fname` and `--mcf_ds_path`:

```bash
# GPT-J-6B
CUDA_VISIBLE_DEVICES=0 python3 -m experiments.evaluate \
--alg_name=SUIT \
--model_name=EleutherAI/gpt-j-6B \
--hparams_fname=GPT-J-6B.json \
--ds_name=mcf \
--mcf_ds_path=data/mcf_known/gpt-j/random_1000.json \
--dataset_size_limit=1000 \
--num_edits=100 \
--seed=42 \
--run_name=gptj_suit \
--U_PARALEL \
--skip_generation_tests

# Qwen2.5-7B-Instruct
CUDA_VISIBLE_DEVICES=0 python3 -m experiments.evaluate \
--alg_name=SUIT \
--model_name=Qwen/Qwen2.5-7B-Instruct \
--hparams_fname=Qwen2.5-7B.json \
--ds_name=mcf \
--mcf_ds_path=data/mcf_known/qwen2.5/random_1000.json \
--dataset_size_limit=1000 \
--num_edits=100 \
--seed=42 \
--run_name=qwen_suit \
--U_PARALEL \
--skip_generation_tests
```

### 2. Precomputed artifacts

SUIT requires three tensors that are **resolved automatically** on the first run for a given model (and, for `P`, the `nullspace_threshold`); re-runs load them from disk.

| Tensor | Role | Default location |
|---|---|---|
| `P` | null-space projector (inherited from AlphaEdit) | `_precomputation/P_null_space_threshold/P_null_{threshold}.pt` |
| `U` | left singular vectors of subject k-vectors | `_precomputation/suit_U_S/U_<model>/U_all_layers_PARALEL.pt` |
| `S` | corresponding singular values | `_precomputation/suit_U_S/U_<model>/S_all_layers_PARALEL.pt` |
| `Q = I − U Uᵀ` | energy-weighted projection applied to layer keys | computed at runtime from `U`, `S` |

**Resolution order**:
1. For `P`: use `--P_loc` if provided; otherwise load from the default path if it exists; otherwise compute from scratch and save to the default path.
2. For `U`/`S`: load from the default path if it exists; otherwise compute from scratch and save there.

To **only** precompute U/S (no editing), use:
```bash
python3 -m experiments.evaluate --alg_name=SUIT ... --U_PARALEL --save_U_S_only
```

### 3. SUIT hyperparameters

Model-specific configs live under [`hparams/SUIT/`](hparams/SUIT/). SUIT-specific fields (beyond AlphaEdit's):

| Field | Meaning |
|---|---|
| `U_nullspace_threshold` | Cumulative energy percentage (0–100) used to pick the top-k columns of `U` when building `Q`. E.g. `40` keeps columns covering 40% of the edit-critical energy. |
| `ortho_factor` | Weight on the orthogonality penalty between the two basis vectors `w_0`, `w_1` used in SUIT's rank-2 value parameterization. |

All standard AlphaEdit fields (`layers`, `nullspace_threshold`, `L2`, `v_lr`, `clamp_norm_factor`, `kl_factor`, …) apply as-is.

### 4. Command-line arguments

Main options of `experiments.evaluate` used above:

| Argument | Description |
|---|---|
| `--alg_name` | Editing algorithm (`SUIT`, `AlphaEdit`, `MEMIT`, `ROME`, `PMET`, `FT`, `MEND`, `NSE`, ...). |
| `--model_name` | Model to edit (Hugging Face model ID or local path). |
| `--hparams_fname` | Hyperparameter file in `hparams/<alg_name>/`. |
| `--ds_name` | Dataset: `mcf` (MultiCounterFact), `cf` (CounterFact), `zsre` (zsRE), `mquake` (MQuAKE). |
| `--mcf_ds_path` | For `mcf`, a JSON file to load instead of the default loader. |
| `--dataset_size_limit` | Use only the first *n* records. |
| `--num_edits` | Number of edits applied simultaneously. |
| `--seed` | Random seed. |
| `--run_name` | Output folder name under `results/<alg_name>/`. |
| `--U_PARALEL` | Use the `*_PARALEL.pt` U/S files. |
| `--skip_generation_tests` | Run only the fast probability-based tests (skip generation tests). |
| `--conserve_memory` | Reduce memory usage at the cost of a minor slowdown. |

Run `python3 -m experiments.evaluate --help` for the full list.

## Results layout

Each run creates a directory under `results/<alg_name>/<run_name>/`:
```
results/
└── SUIT/
    └── llama3_suit/
        ├── params.json        # resolved hyperparameters
        ├── run_log.txt        # full stdout/stderr
        ├── 100_edits-case_<case_id>.json   # per-case eval results
        ├── ...
        └── _scores_summary.json            # aggregated metrics
```

To summarize multiple runs:
```bash
python3 -m experiments.summarize --dir_name=SUIT --runs=run1,run2
```

## Evaluation Metrics

`experiments.summarize` reports the following metrics for each run:

| Metric | Summary keys | Meaning |
|---|---|---|
| Efficacy | `*_rewrite_success`, `*_rewrite_acc` | The new fact is predicted for the edit prompt. |
| Generalization | `*_paraphrase_success`, `*_paraphrase_acc` | The edit also holds for paraphrased prompts. |
| Specificity | `*_neighborhood_success`, `*_neighborhood_acc` | Facts about neighboring, unrelated subjects stay unchanged. |
| Fluency | `ngram_entropy` | n-gram entropy of generated text. |
| Consistency | `reference_score` | Similarity between generated text and reference text about the new object. |

Fluency and Consistency require generation tests, so they are not computed with `--skip_generation_tests`.

## Analysis

[`analysis/analysis_inpaper.ipynb`](analysis/analysis_inpaper.ipynb) reproduces the analysis tables/figures of the paper (main results, ablations, and Figures 1/5 come from `experiments.evaluate`).

**Mapping** (notebook section headers match the paper labels, e.g. `## Table 2.`):

| Paper | What it computes |
|---|---|
| Table 2 | Variance of $k_s$ / $k_{\neg s}$ over 5,000 subjects. |
| Table 3 | Share of each method's update hitting entity-agnostic components (layer 4). |
| Table 4 | Steering with $\delta_{\parallel W}$ / $\delta_{\perp W}$. |
| Figure 2 | Token-level L2-norm perturbations in the residual stream. |
| Figure 3 | MLP-output norm difference at the subject's last token. |
| Figure 4 | Logit effect of $\Delta w_1$, $\Delta w_2$. |

**Prerequisites:** precomputed U/S (see [Quick Start §2](#2-precomputed-artifacts)), `data/multi_counterfact.json`, `data/zsre_mend_eval.json`, and — for Table 3 — MEMIT/AlphaEdit/SUIT deltas from a prior edit run.

**Model:** hard-coded to LLaMA-3-8B-Instruct. For GPT-J-6B / Qwen2.5-7B, switch `hparams_dir` / `model_name` and the U/S path in the first cell.

## Configuration

Global paths (`DATA_DIR`, `STATS_DIR`, `RESULTS_DIR`, `HPARAMS_DIR`, `KV_DIR`) are read from [`globals.yml`](globals.yml). Any of them can be overridden at runtime via an environment variable, e.g.:

```bash
export SUIT_STATS_DIR=/shared/stats_cache
export SUIT_RESULTS_DIR=/mnt/fast/results
```

Relative paths in `globals.yml` are interpreted relative to the repository root.

## Repository Structure

```
SUIT/          # SUIT implementation (editing loop, key/value computation, hyperparameter class)
baselines/     # baseline editors (e.g., MEND)
experiments/   # evaluation, summarization and sweep entry points
dsets/         # dataset loaders (CounterFact, zsRE, MQuAKE, ...)
data/          # evaluation data
hparams/       # hyperparameter configs per algorithm and model
glue_eval/     # downstream (GLUE/MMLU) evaluation
analysis/      # notebook reproducing the paper analyses
util/          # shared utilities
scripts/       # helper scripts (e.g., zsRE cache builder)
image/, resource/  # figures
globals.yml    # global path configuration
```

## Troubleshooting

- **CUDA out of memory**: a single GPU with at least 40 GB of VRAM is recommended. `--conserve_memory` reduces memory usage at the cost of a minor slowdown.
- **Slow first run**: `P`, `U` and `S` are computed and cached on the first run for each model (see [Precomputed artifacts](#2-precomputed-artifacts)). Later runs load them from disk.
- **Large statistics cache**: the covariance cache in `STATS_DIR` is large. Set `SUIT_STATS_DIR` to reuse an existing shared cache.
- **No access to LLaMA-3**: request access on the Hugging Face model page and run `huggingface-cli login`.
- For other problems, please open an [issue](https://github.com/holi-lab/SUIT/issues).

## Related Repositories

- [MEMIT](https://github.com/kmeng01/memit): mass-editing memory in a transformer.
- [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit): null-space constrained knowledge editing.
- [EasyEdit](https://github.com/zjunlp/EasyEdit): an easy-to-use knowledge editing framework.
- [CoRE](https://github.com/holi-lab/CoRE): Context-Robust Knowledge Editing for Language Models (ACL 2025 Findings), from our lab.

## Citation

```bibtex
@inproceedings{park2026suit,
  title     = {{SUIT}: Knowledge Editing with Subspace-Aware Key-Value Mappings},
  author    = {Haewon Park and Sangwoo Kim and Yohan Jo},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=qz3BkyyHWJ}
}
```

## Acknowledgment

Built on top of [MEMIT](https://github.com/kmeng01/memit) and [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit). We thank their authors for releasing the code.

This work was supported by the National Research Foundation of Korea (NRF) under the grant RS-2024-00333484 and by the Institute of Information & Communications Technology Planning & Evaluation (IITP) under the grant RS-2024-00338140 (Development of Learning and Utilization Technology to Reflect Sustainability of Generative Language Models and Up-to-dateness over Time), all funded by the Korean government (MSIT). This work was also supported by the National Supercomputing Center with supercomputing resources including technical support (KSC-2025-CRE0332, KSC-2025-CRE-0514).
