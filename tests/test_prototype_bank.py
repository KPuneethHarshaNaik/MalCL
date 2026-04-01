"""
Unit tests for Prototype Memory Bank.
"""

import pytest
import torch
import sys
from pathlib import Path
import tempfile

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from memory.prototype_bank import PrototypeBank


class TestPrototypeBank:
    """Test PrototypeBank functionality."""

    @pytest.fixture
    def bank(self):
        """Create a PrototypeBank instance."""
        return PrototypeBank(d_model=192, lambda_cov=1e-5)

    def test_update_and_retrieve(self, bank):
        """Test updating and retrieving prototypes."""
        # Add embeddings for class 0
        embeddings_0 = torch.randn(100, 192)
        bank.update(0, embeddings_0)

        assert 0 in bank.prototypes
        assert bank.prototypes[0].shape == (192,)
        assert bank.covariances[0].shape == (192, 192)
        assert bank.get_class_count(0) == 100

        # Add embeddings for class 1
        embeddings_1 = torch.randn(80, 192)
        bank.update(1, embeddings_1)

        assert 1 in bank.prototypes
        assert bank.get_class_count(1) == 80

    def test_prototype_shape(self, bank):
        """Test that prototypes have correct shape."""
        embeddings = torch.randn(50, 192)
        bank.update(0, embeddings)

        prototype = bank.prototypes[0]
        cov = bank.covariances[0]

        assert prototype.shape == (192,), "Prototype should be 1D"
        assert cov.shape == (192, 192), "Covariance should be 2D"

    def test_mahalanobis_distance(self, bank):
        """Test Mahalanobis distance computation."""
        # Update prototype
        embeddings = torch.randn(100, 192)
        bank.update(0, embeddings)

        # Compute distance from new samples
        test_embeddings = torch.randn(50, 192)
        distances = bank.mahalanobis_distance(test_embeddings, 0)

        assert distances.shape == (50,)
        assert not torch.isnan(distances).any()
        assert not torch.isinf(distances).any()
        assert (distances >= 0).all()

    def test_mahalanobis_selection(self, bank):
        """Test that Mahalanobis distance selects reasonable samples."""
        # Create synthetic data: cluster around prototype
        bank_embeddings = torch.randn(100, 192)
        bank.update(0, bank_embeddings)

        # Generate test samples: some close, some far
        mean = bank.prototypes[0]
        close_samples = mean.unsqueeze(0) + torch.randn(25, 192) * 0.1
        far_samples = mean.unsqueeze(0) + torch.randn(25, 192) * 10.0

        all_samples = torch.cat([close_samples, far_samples], dim=0)
        distances = bank.mahalanobis_distance(all_samples, 0)

        # Distances to close samples should be lower than to far ones
        close_distances = distances[:25]
        far_distances = distances[25:]

        assert close_distances.mean() < far_distances.mean(), \
            "Close samples should have lower distance"

    def test_balanced_selection(self, bank):
        """Test balanced selection across multiple classes."""
        # Create synthetic samples and embeddings for 3 classes
        synthetic_samples = torch.randn(500, 2381)
        synthetic_embeddings = torch.randn(500, 192)

        # Distribute samples across 3 classes
        labels = torch.cat([
            torch.zeros(200, dtype=torch.long),
            torch.ones(200, dtype=torch.long),
            torch.full((100,), 2, dtype=torch.long),
        ])

        # Update bank with some embeddings from each class
        bank.update(0, synthetic_embeddings[:200])
        bank.update(1, synthetic_embeddings[200:400])
        bank.update(2, synthetic_embeddings[400:500])

        # Select k=20 per class
        selected_samples, selected_labels = bank.select_replay_samples(
            synthetic_samples,
            labels,
            synthetic_embeddings,
            k_per_class=20,
        )

        # Check balanced selection
        unique, counts = selected_labels.unique(return_counts=True)
        assert len(unique) == 3, "Should select from all 3 classes"
        assert all(c == 20 for c in counts), "Should select exactly k per class"
        assert selected_samples.shape[0] == 60, "Total should be k * n_classes"

    def test_unbalanced_class_sizes(self, bank):
        """Test selection with unbalanced number of samples per class."""
        synthetic_samples = torch.randn(300, 2381)
        synthetic_embeddings = torch.randn(300, 192)

        # Class 0: 250 samples, Class 1: 50 samples
        labels = torch.cat([
            torch.zeros(250, dtype=torch.long),
            torch.ones(50, dtype=torch.long),
        ])

        bank.update(0, synthetic_embeddings[:250])
        bank.update(1, synthetic_embeddings[250:])

        # Select k=30 per class
        selected_samples, selected_labels = bank.select_replay_samples(
            synthetic_samples,
            labels,
            synthetic_embeddings,
            k_per_class=30,
        )

        # Should still get k samples per class (clamped to available)
        unique, counts = selected_labels.unique(return_counts=True)
        assert len(unique) == 2
        for class_id, count in zip(unique, counts):
            assert count <= 30, f"Should not exceed k_per_class"

    def test_unknown_class(self, bank):
        """Test selection for unknown class."""
        embeddings = torch.randn(50, 192)
        distances = bank.mahalanobis_distance(embeddings, 999)  # Unknown class

        # Should return inf for unknown class
        assert distances.isinf().all()

    def test_save_and_load(self, bank):
        """Test saving and loading prototypes."""
        # Update bank
        embeddings_0 = torch.randn(100, 192)
        embeddings_1 = torch.randn(80, 192)
        bank.update(0, embeddings_0)
        bank.update(1, embeddings_1)

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            bank.save(tmp.name)

            # Create new bank and load
            bank2 = PrototypeBank(d_model=192)
            bank2.load(tmp.name)

            # Check that prototypes match
            assert torch.allclose(bank.prototypes[0], bank2.prototypes[0])
            assert torch.allclose(bank.prototypes[1], bank2.prototypes[1])
            assert bank.get_class_count(0) == bank2.get_class_count(0)

    def test_reset(self, bank):
        """Test resetting the bank."""
        embeddings = torch.randn(50, 192)
        bank.update(0, embeddings)

        assert len(bank) == 1

        bank.reset()

        assert len(bank) == 0
        assert 0 not in bank.prototypes

    def test_multiple_updates_same_class(self, bank):
        """Test updating the same class multiple times (incremental)."""
        embeddings_1 = torch.randn(100, 192)
        bank.update(0, embeddings_1)
        count_1 = bank.get_class_count(0)

        embeddings_2 = torch.randn(50, 192)
        bank.update(0, embeddings_2)
        count_2 = bank.get_class_count(0)

        assert count_2 == count_1 + 50, "Counts should accumulate"

    def test_numerical_stability(self, bank):
        """Test numerical stability with extreme values."""
        # Very large embeddings
        large_embeddings = torch.randn(100, 192) * 1000
        bank.update(0, large_embeddings)

        distances = bank.mahalanobis_distance(large_embeddings[:10], 0)

        assert not torch.isnan(distances).any()
        assert not torch.isinf(distances).any()

    def test_bank_length(self, bank):
        """Test __len__ method."""
        assert len(bank) == 0

        bank.update(0, torch.randn(50, 192))
        assert len(bank) == 1

        bank.update(1, torch.randn(50, 192))
        assert len(bank) == 2

        bank.update(5, torch.randn(50, 192))
        assert len(bank) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
