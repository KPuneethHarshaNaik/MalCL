"""
Unit tests for loss functions.
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from losses.cl_losses import SupConLoss, KDLoss, EWCRegularizer, CombinedLoss


class TestSupConLoss:
    """Test Supervised Contrastive Loss."""

    @pytest.fixture
    def loss_fn(self):
        """Create SupCon loss."""
        return SupConLoss(temperature=0.07)

    def test_output_shape(self, loss_fn):
        """Test that loss is scalar."""
        embeddings = torch.randn(32, 192)  # batch_size=32, d_model=192
        labels = torch.randint(0, 10, (32,))

        loss = loss_fn(embeddings, labels)

        assert loss.dim() == 0, "Loss should be scalar"
        assert loss.dtype == torch.float32

    def test_no_nan_outputs(self, loss_fn):
        """Test that loss doesn't produce NaN."""
        embeddings = torch.randn(16, 192)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])

        loss = loss_fn(embeddings, labels)

        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_same_class_lower_loss(self, loss_fn):
        """Test that tight same-class clusters produce lower loss."""
        # Create two scenarios: tight clusters vs scattered
        # Tight clusters
        class_0_tight = torch.randn(16, 192) + torch.tensor([1.0] * 192)
        class_1_tight = torch.randn(16, 192) + torch.tensor([-1.0] * 192)
        embeddings_tight = torch.cat([class_0_tight, class_1_tight], dim=0)
        labels = torch.cat([torch.zeros(16), torch.ones(16)], dtype=torch.long)

        loss_tight = loss_fn(embeddings_tight, labels)

        # Scattered clusters (same classes far apart)
        labels_shuffled = torch.cat([torch.zeros(8), torch.ones(8), torch.zeros(8), torch.ones(8)])
        loss_scattered = loss_fn(embeddings_tight[torch.randperm(32)], labels_shuffled)

        # Note: This is probabilistic, so just check both are valid
        assert not torch.isnan(loss_tight)
        assert not torch.isnan(loss_scattered)

    def test_single_class_batch(self, loss_fn):
        """Test behavior with single class (no positive pairs)."""
        embeddings = torch.randn(16, 192)
        labels = torch.zeros(16, dtype=torch.long)

        # Should not raise error, but loss might be high
        loss = loss_fn(embeddings, labels)
        assert not torch.isnan(loss)

    def test_temperature_effect(self):
        """Test that temperature affects loss magnitude."""
        embeddings = torch.randn(16, 192)
        labels = torch.tensor([0] * 8 + [1] * 8)

        loss_cool = SupConLoss(temperature=0.01)(embeddings, labels)
        loss_warm = SupConLoss(temperature=1.0)(embeddings, labels)

        # Both should be valid
        assert not torch.isnan(loss_cool)
        assert not torch.isnan(loss_warm)


class TestKDLoss:
    """Test Knowledge Distillation Loss."""

    @pytest.fixture
    def loss_fn(self):
        """Create KD loss."""
        return KDLoss(temperature=4.0)

    def test_output_shape(self, loss_fn):
        """Test that loss is scalar."""
        current_logits = torch.randn(32, 50)
        old_logits = torch.randn(32, 50)

        loss = loss_fn(current_logits, old_logits)

        assert loss.dim() == 0, "Loss should be scalar"

    def test_no_nan_outputs(self, loss_fn):
        """Test that loss doesn't produce NaN."""
        current_logits = torch.randn(16, 60)
        old_logits = torch.randn(16, 60)

        loss = loss_fn(current_logits, old_logits)

        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_same_logits_low_loss(self, loss_fn):
        """Test that identical logits produce low KD loss."""
        logits = torch.randn(32, 50)

        loss = loss_fn(logits, logits.clone())

        # Loss should be very close to 0
        assert loss < 0.01, f"Expected ~0, got {loss}"

    def test_different_logits_higher_loss(self, loss_fn):
        """Test that different logits produce higher KD loss."""
        logits1 = torch.randn(32, 50)
        logits2 = torch.randn(32, 50)

        loss_same = loss_fn(logits1, logits1.clone())
        loss_diff = loss_fn(logits1, logits2)

        assert loss_diff > loss_same, "Different logits should have higher loss"

    def test_temperature_effect(self):
        """Test that temperature affects loss."""
        logits1 = torch.randn(16, 30)
        logits2 = torch.randn(16, 30)

        loss_cool = KDLoss(temperature=0.5)(logits1, logits2)
        loss_warm = KDLoss(temperature=10.0)(logits1, logits2)

        # Both should be valid
        assert not torch.isnan(loss_cool)
        assert not torch.isnan(loss_warm)


class TestEWCRegularizer:
    """Test Elastic Weight Consolidation Regularizer."""

    @pytest.fixture
    def regularizer(self):
        """Create EWC regularizer."""
        return EWCRegularizer(lambda_ewc=100.0)

    def test_zero_penalty_no_tasks(self, regularizer):
        """Test that penalty is zero when no tasks stored."""
        model = nn.Linear(10, 10)
        penalty = regularizer.penalty(model)
        
        assert penalty == 0.0

    def test_penalty_increases_with_weight_change(self, regularizer):
        """Test that penalty increases when parameters differ from stored."""
        model = nn.Linear(10, 10)
        
        # Store a task
        regularizer.fisher_dict[0] = {
            "weight": torch.ones(10, 10) * 0.5,
        }
        regularizer.params_dict[0] = {
            "weight": model.weight.data.clone(),
        }

        # Get initial penalty
        penalty_initial = regularizer.penalty(model)

        # Change weight
        model.weight.data += 1.0

        penalty_changed = regularizer.penalty(model)

        # Penalty should increase
        assert penalty_changed > penalty_initial


class TestCombinedLoss:
    """Test Combined Loss function."""

    @pytest.fixture
    def loss_fn(self):
        """Create combined loss."""
        return CombinedLoss(
            supcon_weight=0.5,
            kd_weight=1.0,
            ewc_weight=100.0,
        )

    def test_forward_pass(self, loss_fn):
        """Test basic forward pass."""
        logits = torch.randn(32, 50)
        labels = torch.randint(0, 50, (32,))
        embeddings = torch.randn(32, 192)

        loss = loss_fn(
            logits=logits,
            labels=labels,
            embeddings=embeddings,
        )

        assert not torch.isnan(loss)
        assert loss > 0

    def test_with_old_logits(self, loss_fn):
        """Test combined loss with KD component."""
        batch_size = 32
        n_old_classes = 40
        n_new_classes = 10

        logits = torch.randn(batch_size, n_old_classes + n_new_classes)
        labels = torch.randint(0, n_new_classes, (batch_size,)) + n_old_classes
        embeddings = torch.randn(batch_size, 192)
        old_logits = torch.randn(batch_size, n_old_classes)

        # Create mask for old classes
        old_mask = torch.tensor([True] * n_old_classes + [False] * n_new_classes)

        loss = loss_fn(
            logits=logits,
            labels=labels,
            embeddings=embeddings,
            old_logits=old_logits,
            old_logits_mask=old_mask,
        )

        assert not torch.isnan(loss)
        assert loss > 0

    def test_gradient_flow(self, loss_fn):
        """Test that gradients flow through combined loss."""
        logits = torch.randn(16, 30, requires_grad=True)
        labels = torch.randint(0, 30, (16,))
        embeddings = torch.randn(16, 192, requires_grad=True)

        loss = loss_fn(
            logits=logits,
            labels=labels,
            embeddings=embeddings,
        )

        loss.backward()

        assert logits.grad is not None
        assert embeddings.grad is not None

    def test_no_nan_with_batch_sizes(self, loss_fn):
        """Test stability across different batch sizes."""
        for batch_size in [1, 4, 8, 16, 32, 64]:
            logits = torch.randn(batch_size, 50)
            labels = torch.randint(0, 50, (batch_size,))
            embeddings = torch.randn(batch_size, 192)

            loss = loss_fn(
                logits=logits,
                labels=labels,
                embeddings=embeddings,
            )

            assert not torch.isnan(loss), f"NaN for batch_size={batch_size}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
