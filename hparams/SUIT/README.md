# SUIT hyperparameters

Model-specific SUIT configs used in the paper.

| File | Model | Edited layers | Rewrite module | `U_nullspace_threshold` | `ortho_factor` | `nullspace_threshold` |
|---|---|---|---|---|---|---|
| `GPT-J-6B.json` | `EleutherAI/gpt-j-6B` | 3–8 | `transformer.h.{}.mlp.fc_out` | 60 | 0.3 | 0.02 |
| `Llama3-8B.json` | `meta-llama/Meta-Llama-3-8B-Instruct` | 4–8 | `model.layers.{}.mlp.down_proj` | 40 | 0.3 | 0.02 |
| `Qwen2.5-7B.json` | `Qwen/Qwen2.5-7B-Instruct` | 4–8 | `model.layers.{}.mlp.down_proj` | 60 | 0.3 | 0.02 |

See the main [README](../../README.md#3-suit-hyperparameters) for the meaning of the SUIT-specific fields. All other fields follow AlphaEdit.
