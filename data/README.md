# Data

| Path | Description |
|---|---|
| `multi_counterfact.json` | MultiCounterFact evaluation set. |
| `mcf_known/<model>/random_1000.json` | 1,000-record subset per model (`gpt-j`, `llama3`, `qwen2.5`), used in the Quick Start example. |
| `mcf_known/<model>/total.json` | Full per-model set. |
| `mcf_known/llama3/random_1000_with_CHED.json` | LLaMA-3 subset with CHED context sentences (see `--ched`). |
| `zsre_mend_eval.json`, `zsre/mend_eval.json` | zsRE evaluation set. |
| `zsre/<model>/ref_tok4.json` | Per-model zsRE file for evaluation by token length. |
| `PARALEL10000_sbj.json` | Subject list used to compute SUIT's `U`/`S` tensors (`--U_PARALEL`). |

Select a dataset with `--ds_name` (`mcf`, `cf`, `zsre`, `mquake`). For `mcf`, `--mcf_ds_path` loads a specific JSON file.
