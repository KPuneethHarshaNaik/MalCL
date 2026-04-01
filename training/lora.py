"""
LoRA (Low-Rank Adaptation) - Efficient fine-tuning for continual learning.
Only updates low-rank decomposition matrices, freezes base weights.
"""

import torch
import torch.nn as nn
from typing import Optional


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    
    Forward: output = base_linear(x) + (alpha/r) * (x @ A^T @ B^T)
    where A: [r, in_features], B: [out_features, r]
    
    Only A and B are trainable; base weights are frozen.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        alpha: float = 32.0,
        base_linear: Optional[nn.Linear] = None,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            r: LoRA rank
            alpha: Scaling factor (typically 2 * r)
            base_linear: Original Linear layer to wrap (if None, create new)
        """
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha

        if base_linear is None:
            # Create new base linear layer
            self.linear = nn.Linear(in_features, out_features)
        else:
            # Use existing linear layer
            self.linear = base_linear
            # Freeze base weights
            self.linear.weight.requires_grad = False
            if self.linear.bias is not None:
                self.linear.bias.requires_grad = False

        # LoRA matrices: A [r, in_features], B [out_features, r]
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.randn(out_features, r) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.

        Args:
            x: [batch_size, in_features]

        Returns:
            output: [batch_size, out_features]
        """
        # Base linear transformation
        out = self.linear(x)

        # LoRA: (alpha/r) * (x @ A^T @ B^T)
        # = (alpha/r) * ((x @ A^T) @ B^T)
        lora_out = x @ self.lora_A.T  # [batch, r]
        lora_out = lora_out @ self.lora_B.T  # [batch, out_features]
        lora_out = lora_out * (self.alpha / self.r)

        return out + lora_out

    def set_lora_to_zero(self):
        """Initialize LoRA to zero (no adaptation)."""
        nn.init.zeros_(self.lora_A)
        nn.init.zeros_(self.lora_B)

    def freeze_base(self):
        """Freeze base weights, keep LoRA trainable."""
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def unfreeze_base(self):
        """Unfreeze base weights."""
        self.linear.weight.requires_grad = True
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = True


def apply_lora_to_transformer(model: nn.Module, r: int = 16, alpha: float = 32.0) -> dict:
    """
    Apply LoRA to all attention projection matrices in transformer.

    Args:
        model: FT-Transformer model
        r: LoRA rank
        alpha: Scaling factor

    Returns:
        lora_params: Dict mapping layer names to LoRA parameters
    """
    lora_params = {}

    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if this is an attention projection we want to adapt
            if any(
                proj in module_name
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]
            ):
                # Create LoRA wrapper
                lora_linear = LoRALinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    r=r,
                    alpha=alpha,
                    base_linear=module,
                )

                # Replace in model
                parent_name, child_name = module_name.rsplit(".", 1)
                parent_module = dict(model.named_modules())[parent_name]
                setattr(parent_module, child_name, lora_linear)

                lora_params[module_name] = {
                    "A": lora_linear.lora_A,
                    "B": lora_linear.lora_B,
                }

    return lora_params


def save_lora_state(model: nn.Module, task_id: int, save_path: str) -> None:
    """
    Save LoRA adapters for a task.

    Args:
        model: Model with LoRA layers
        task_id: Task identifier
        save_path: Path to save checkpoint (should include task_id)
    """
    lora_state = {}

    for module_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            lora_state[module_name] = {
                "lora_A": module.lora_A.data.cpu(),
                "lora_B": module.lora_B.data.cpu(),
            }

    torch.save(lora_state, save_path)


def load_lora_state(model: nn.Module, load_path: str) -> None:
    """
    Load LoRA adapters for a task.

    Args:
        model: Model with LoRA layers
        load_path: Path to load checkpoint from
    """
    lora_state = torch.load(load_path, map_location="cpu")

    for module_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            if module_name in lora_state:
                module.lora_A.data = lora_state[module_name]["lora_A"].to(module.lora_A.device)
                module.lora_B.data = lora_state[module_name]["lora_B"].to(module.lora_B.device)


def count_lora_parameters(model: nn.Module) -> tuple:
    """
    Count trainable and total parameters with emphasis on LoRA.

    Returns:
        (total_params, trainable_params, lora_params)
    """
    total_params = 0
    trainable_params = 0
    lora_params = 0

    for param in model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_params += module.lora_A.numel() + module.lora_B.numel()

    return total_params, trainable_params, lora_params
