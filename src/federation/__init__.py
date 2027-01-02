"""Federated client weighting and LoRA adapter combining for FedLoRA-Fair.

Implements the Day 5/6 Research & Methods specification:
- Client weighting: `fedavg_lora`, `qffl_lora`, `loss_weighted`, `ffa_lora`
- LoRA combining: `ab`, `b_only`, `product` (SVD and Residual) + non-LoRA layer averaging
"""

from src.federation.combining import (
    aggregate_adapters,
    aggregate_non_lora_state,
    combine_lora_ab,
    combine_lora_b_only,
    combine_lora_product_residual,
    combine_lora_product_svd,
)
from src.federation.weighting import (
    apply_water_filling_cap,
    compute_client_weights,
    compute_fedavg_weights,
    compute_loss_weighted,
    compute_qffl_power_weights,
    qfedavg_step,
    update_ema_losses,
    validate_losses,
)

__all__ = [
    "aggregate_adapters",
    "aggregate_non_lora_state",
    "apply_water_filling_cap",
    "combine_lora_ab",
    "combine_lora_b_only",
    "combine_lora_product_residual",
    "combine_lora_product_svd",
    "compute_client_weights",
    "compute_fedavg_weights",
    "compute_loss_weighted",
    "compute_qffl_power_weights",
    "qfedavg_step",
    "update_ema_losses",
    "validate_losses",
]
