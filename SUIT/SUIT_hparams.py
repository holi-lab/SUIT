from dataclasses import dataclass
from typing import List, Literal

from util.hparams import HyperParams


@dataclass
class SUITHyperParams(HyperParams):
    # Method
    model_name: str
    layers: List[int]
    fact_token: Literal[
        "last", "subject_first", "subject_last", "subject_first_after_last"
    ]
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int

    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str
    nullspace_threshold: float
    L2: float

    # SUIT-specific
    U_nullspace_threshold: float = 0.0
    ortho_factor: float = 0.2
    loss_break: float = 0.01
    v_weight_decay: float = 0.0
    avg_ks: bool = False
