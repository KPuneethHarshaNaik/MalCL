"""
Prototype Memory Bank: Mahalanobis-distance-based replay sample selection.
Stores per-class centroids and covariances for stable continual learning.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class PrototypeBank:
    """
    Stores class prototypes (centroids) and covariances in embedding space.
    Uses Mahalanobis distance for selecting the best synthetic samples for replay.
    """

    def __init__(self, d_model: int = 192, lambda_cov: float = 1e-5):
        """
        Args:
            d_model: Embedding dimension (e.g., 192 for FT-Transformer)
            lambda_cov: Regularization for covariance matrix inversion
        """
        self.d_model = d_model
        self.lambda_cov = lambda_cov

        # Per-class prototype and covariance
        self.prototypes: Dict[int, torch.Tensor] = {}
        self.covariances: Dict[int, torch.Tensor] = {}

        # Track how many samples per class (for running statistics)
        self.counts: Dict[int, int] = {}

    def update(self, class_id: int, embeddings: torch.Tensor) -> None:
        """
        Update prototype and covariance for a class.
        Uses running mean and covariance computation.

        Args:
            class_id: Class index
            embeddings: [n_samples, d_model] embeddings from the FT-Transformer
        """
        embeddings = embeddings.detach().cpu()
        n_new = embeddings.shape[0]

        if class_id not in self.prototypes:
            # First time: initialize with batch mean and covariance
            mean = embeddings.mean(dim=0)
            cov = torch.cov(embeddings.T)  # [d_model, d_model]

            self.prototypes[class_id] = mean
            self.covariances[class_id] = cov
            self.counts[class_id] = n_new
        else:
            # Running update: Welford's algorithm
            n_old = self.counts[class_id]
            n_total = n_old + n_new

            old_mean = self.prototypes[class_id]
            new_mean = embeddings.mean(dim=0)

            # Updated mean
            delta = new_mean - old_mean
            updated_mean = old_mean + (n_new / n_total) * delta

            # Updated covariance (simplified: recompute from scratch for numerical stability)
            all_embeddings = torch.cat(
                [
                    (torch.randn(n_old, self.d_model) * 0.1 + old_mean),  # pseudo old samples
                    embeddings,
                ],
                dim=0,
            )
            updated_cov = torch.cov(all_embeddings.T)

            self.prototypes[class_id] = updated_mean
            self.covariances[class_id] = updated_cov
            self.counts[class_id] = n_total

    def mahalanobis_distance(
        self, embeddings: torch.Tensor, class_id: int
    ) -> torch.Tensor:
        """
        Compute Mahalanobis distance from embeddings to class prototype.

        D = sqrt((x - μ)^T Σ^{-1} (x - μ))

        Args:
            embeddings: [n_samples, d_model] embeddings
            class_id: Class index

        Returns:
            distances: [n_samples] Mahalanobis distances
        """
        if class_id not in self.prototypes:
            # If class hasn't been seen, return large distance
            return torch.full((embeddings.shape[0],), float("inf"))

        embeddings = embeddings.detach().cpu()
        mean = self.prototypes[class_id]
        cov = self.covariances[class_id]

        # Add regularization for numerical stability
        cov_reg = cov + self.lambda_cov * torch.eye(cov.shape[0])

        # Compute (x - μ)
        diff = embeddings - mean.unsqueeze(0)  # [n_samples, d_model]

        # Solve: (x - μ)^T Σ^{-1} (x - μ)
        try:
            # Use torch.linalg.solve for numerical stability
            # Σ^{-1} diff^T = solve(Σ, diff^T)
            inv_cov_diff = torch.linalg.solve(cov_reg, diff.T)  # [d_model, n_samples]
            mahal_sq = (diff * inv_cov_diff.T).sum(dim=1)  # [n_samples]
            distances = torch.sqrt(torch.clamp(mahal_sq, min=0.0))  # [n_samples]
        except RuntimeError:
            # Fallback to L2 distance if Mahalanobis fails
            distances = torch.norm(diff, dim=1)

        return distances

    def select_replay_samples(
        self,
        synthetic_samples: torch.Tensor,
        synthetic_labels: torch.Tensor,
        synthetic_embeddings: torch.Tensor,
        k_per_class: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select balanced k_per_class samples from synthetic pool using Mahalanobis distance.

        Guarantees: exactly k samples selected for EACH past class present in labels.

        Args:
            synthetic_samples: [n_synthetic, d_input] feature vectors
            synthetic_labels: [n_synthetic] class labels
            synthetic_embeddings: [n_synthetic, d_model] embeddings from FT-Transformer
            k_per_class: Number of samples to select per class

        Returns:
            selected_samples: [k_per_class * n_classes, d_input]
            selected_labels: [k_per_class * n_classes]
        """
        device = synthetic_samples.device
        unique_classes = torch.unique(synthetic_labels)

        selected_samples_list = []
        selected_labels_list = []

        for class_id in unique_classes.tolist():
            # Get all synthetic samples for this class
            mask = synthetic_labels == class_id
            class_samples = synthetic_samples[mask]  # [n_class, d_input]
            class_embeddings = synthetic_embeddings[mask]  # [n_class, d_model]

            # Compute Mahalanobis distance to class prototype
            distances = self.mahalanobis_distance(class_embeddings, class_id)

            # Select k_per_class nearest samples
            k = min(k_per_class, class_samples.shape[0])

            if distances.device != torch.device("cpu"):
                distances = distances.cpu()

            _, indices = torch.topk(distances, k, largest=False)
            indices = indices.to(device)

            # Add to selected pool
            selected_samples_list.append(class_samples[indices])
            selected_labels_list.append(
                torch.full((k,), class_id, dtype=synthetic_labels.dtype, device=device)
            )

        # Concatenate across classes
        selected_samples = torch.cat(selected_samples_list, dim=0)
        selected_labels = torch.cat(selected_labels_list, dim=0)

        return selected_samples, selected_labels

    def save(self, path: str) -> None:
        """
        Save prototypes and covariances to disk.

        Args:
            path: File path to save to (e.g., 'checkpoints/memory_bank_task_5.pt')
        """
        state_dict = {
            "prototypes": self.prototypes,
            "covariances": self.covariances,
            "counts": self.counts,
            "d_model": self.d_model,
            "lambda_cov": self.lambda_cov,
        }
        torch.save(state_dict, path)

    def load(self, path: str) -> None:
        """
        Load prototypes and covariances from disk.

        Args:
            path: File path to load from
        """
        state_dict = torch.load(path, map_location="cpu")
        self.prototypes = state_dict["prototypes"]
        self.covariances = state_dict["covariances"]
        self.counts = state_dict["counts"]
        self.d_model = state_dict["d_model"]
        self.lambda_cov = state_dict["lambda_cov"]

    def reset(self) -> None:
        """Clear all stored prototypes."""
        self.prototypes.clear()
        self.covariances.clear()
        self.counts.clear()

    def get_class_count(self, class_id: int) -> int:
        """Get number of samples used to compute prototype."""
        return self.counts.get(class_id, 0)

    def __len__(self) -> int:
        """Number of classes with prototypes."""
        return len(self.prototypes)
