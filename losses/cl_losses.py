"""
Loss functions for continual learning.
- Supervised Contrastive Loss (SupCon)
- Knowledge Distillation Loss (KD)
- Combined loss with EWC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    Goyal et al. 2020 - pulls same-class embeddings together.
    """

    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature for softmax (lower = sharper)
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute supervised contrastive loss.

        Args:
            embeddings: [batch_size, d_model] normalized embeddings
            labels: [batch_size] class labels

        Returns:
            loss: scalar loss value
        """
        batch_size = embeddings.shape[0]

        # Normalize embeddings to unit sphere
        embeddings = F.normalize(embeddings, dim=1)

        # Compute pairwise similarity matrix
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature  # [batch, batch]

        # Create mask for same-class pairs
        labels_expanded = labels.unsqueeze(1)  # [batch, 1]
        mask = labels_expanded == labels_expanded.T  # [batch, batch]

        # Remove diagonal (self-similarity)
        mask.fill_diagonal_(False)

        # Compute loss
        pos_mask = mask.float()  # [batch, batch]
        neg_mask = (~mask).float()  # [batch, batch]

        # For numerical stability, use log-sum-exp trick
        log_softmax = F.log_softmax(sim_matrix, dim=1)  # [batch, batch]

        # Loss per sample: -log(sum(exp(pos)) / (sum(exp(pos)) + sum(exp(neg))))
        # = -log(sum(exp(pos))) + log(sum(exp(pos)) + sum(exp(neg))))
        pos_per_sample = (log_softmax * pos_mask).sum(dim=1)  # [batch]
        pos_count = pos_mask.sum(dim=1)  # [batch]

        # For stability, compute denominator directly
        denominator = torch.logsumexp(sim_matrix, dim=1)  # [batch]

        # Loss: average negative log prob
        loss = -pos_per_sample / (pos_count + 1e-8)  # Avoid division by zero
        loss = loss.mean()

        return loss


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss.
    Soft-label distillation from old model to new model.
    """

    def __init__(self, temperature: float = 4.0):
        """
        Args:
            temperature: Temperature for softmax (higher = softer)
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self, current_logits: torch.Tensor, old_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute knowledge distillation loss.

        Args:
            current_logits: [batch_size, num_classes] logits from current task model
            old_logits: [batch_size, num_classes] logits from previous task model
            (must be same shape, but typically only applied to shared classes)

        Returns:
            loss: scalar KD loss
        """
        # Apply temperature scaling
        current_probs = F.softmax(current_logits / self.temperature, dim=1)
        old_probs = F.softmax(old_logits / self.temperature, dim=1)

        # KL divergence
        kd_loss = F.kl_div(
            torch.log(current_probs + 1e-8),
            old_probs,
            reduction="batchmean",
        )

        # Scale by T^2 (as per Hinton et al.)
        kd_loss = kd_loss * (self.temperature ** 2)

        return kd_loss


class EWCRegularizer(nn.Module):
    """
    Elastic Weight Consolidation regularizer.
    Anchors parameters to values from previous tasks.
    """

    def __init__(self, lambda_ewc: float = 400.0):
        """
        Args:
            lambda_ewc: Regularization strength (typically 100-1000)
        """
        super().__init__()
        self.lambda_ewc = lambda_ewc

        # Stores Fisher information per task
        self.fisher_dict = {}
        self.params_dict = {}

    def compute_fisher(
        self,
        model: nn.Module,
        dataloader,
        task_id: int,
        num_samples: Optional[int] = None,
    ) -> None:
        """
        Compute diagonal Fisher Information Matrix for a task.

        Args:
            model: Neural network model
            dataloader: DataLoader with training samples
            task_id: Task identifier
            num_samples: If specified, use only this many samples for Fisher
        """
        model.eval()
        fisher_dict = {}
        params_dict = {}

        # Initialize fisher for all parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                fisher_dict[name] = torch.zeros_like(param.data)
                params_dict[name] = param.data.clone()

        # Accumulate Fisher over samples
        n_samples = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            # Forward pass
            outputs, _ = model(x)

            # Compute loss (classification loss)
            loss = F.cross_entropy(outputs, y)

            # Backward pass
            model.zero_grad()
            loss.backward(retain_graph=True)

            # Accumulate squared gradients as Fisher diagonal
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_dict[name] += param.grad.data ** 2

            n_samples += x.shape[0]

            if num_samples is not None and n_samples >= num_samples:
                break

        # Average over samples
        for name in fisher_dict:
            fisher_dict[name] /= (n_samples + 1e-8)

        # Store for this task
        self.fisher_dict[task_id] = fisher_dict
        self.params_dict[task_id] = params_dict

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute EWC penalty term.

        L_EWC = λ * Σ_i Σ_tasks F_i(task) * (θ_i - θ*_i(task))^2

        Args:
            model: Current model

        Returns:
            penalty: Scalar penalty term
        """
        penalty = torch.tensor(0.0, device=next(model.parameters()).device)

        # Iterate over all stored tasks
        for task_id in self.fisher_dict:
            fisher = self.fisher_dict[task_id]
            params = self.params_dict[task_id]

            # Compute EWC loss for this task
            for name, param in model.named_parameters():
                if name in fisher and param.requires_grad:
                    penalty = penalty + (
                        fisher[name] * (param - params[name]) ** 2
                    ).sum()

        return self.lambda_ewc * penalty / (len(self.fisher_dict) + 1e-8)


class CombinedLoss(nn.Module):
    """
    Combined loss function for continual learning.
    = CE + SupCon + KD + EWC
    """

    def __init__(
        self,
        supcon_weight: float = 0.5,
        supcon_temperature: float = 0.07,
        kd_weight: float = 1.0,
        kd_temperature: float = 4.0,
        ewc_weight: float = 400.0,
    ):
        """
        Args:
            supcon_weight: Weight for supervised contrastive loss
            supcon_temperature: Temperature for SupCon
            kd_weight: Weight for knowledge distillation
            kd_temperature: Temperature for KD
            ewc_weight: Weight for EWC regularization
        """
        super().__init__()

        self.ce_loss = nn.CrossEntropyLoss(reduction="mean")
        self.supcon_loss = SupConLoss(temperature=supcon_temperature)
        self.kd_loss = KDLoss(temperature=kd_temperature)
        self.ewc_regularizer = EWCRegularizer(lambda_ewc=ewc_weight)

        self.supcon_weight = supcon_weight
        self.kd_weight = kd_weight
        self.ewc_weight = ewc_weight

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        embeddings: torch.Tensor,
        old_logits: Optional[torch.Tensor] = None,
        old_logits_mask: Optional[torch.Tensor] = None,
        model: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            logits: [batch_size, num_classes] current logits
            labels: [batch_size] class labels
            embeddings: [batch_size, d_model] embeddings for SupCon
            old_logits: [batch_size, num_old_classes] logits from previous model (optional)
            old_logits_mask: [batch_size, num_old_classes] mask for old classes (optional)
            model: Model for EWC penalty (optional)

        Returns:
            loss: Combined scalar loss
        """
        # Cross-entropy loss
        ce = self.ce_loss(logits, labels)

        # Supervised contrastive loss
        supcon = self.supcon_loss(embeddings, labels)

        # Knowledge distillation loss (only apply to old classes)
        kd = torch.tensor(0.0, device=logits.device)
        if old_logits is not None and old_logits_mask is not None:
            # Extract only old class predictions
            old_class_logits = logits[:, old_logits_mask]
            kd = self.kd_loss(old_class_logits, old_logits)

        # EWC penalty
        ewc = torch.tensor(0.0, device=logits.device)
        if model is not None:
            ewc = self.ewc_regularizer.penalty(model)

        # Combine
        total_loss = ce + self.supcon_weight * supcon + self.kd_weight * kd + ewc

        return total_loss
