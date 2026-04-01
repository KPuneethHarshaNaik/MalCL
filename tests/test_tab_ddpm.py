"""
Unit tests for TabDDPM (denoising diffusion model).
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.tab_ddpm import TabDDPM


class TestTabDDPM:
    """Test TabDDPM model."""

    @pytest.fixture
    def model(self):
        """Create a TabDDPM model."""
        return TabDDPM(
            d_input=2381,
            n_classes=100,
            d_hidden=256,  # Smaller for tests
            n_blocks=4,
            T=1000,
            dropout=0.1,
        )

    def test_forward_shape(self, model):
        """Test forward pass output shape."""
        batch_size = 16
        x_t = torch.randn(batch_size, 2381)
        t = torch.randint(0, 1000, (batch_size,))
        class_id = torch.randint(0, 100, (batch_size,))

        noise_pred = model(x_t, t, class_id)

        assert noise_pred.shape == (batch_size, 2381)
        assert not torch.isnan(noise_pred).any()

    def test_q_sample(self, model):
        """Test forward diffusion process."""
        x_0 = torch.randn(8, 2381)
        t = torch.tensor([0, 100, 500, 999, 0, 100, 500, 999])
        noise = torch.randn(8, 2381)

        x_t = model.q_sample(x_0, t, noise)

        assert x_t.shape == (8, 2381)
        assert not torch.isnan(x_t).any()

    @pytest.mark.slow
    def test_generation_shape(self, model):
        """Test sample generation shape."""
        model.eval()

        samples = model.sample_ddim(
            class_id=5, n_samples=200, ddim_steps=10, device="cpu"
        )

        assert samples.shape == (200, 2381)
        assert not torch.isnan(samples).any()
        assert not torch.isinf(samples).any()

    @pytest.mark.slow
    def test_class_conditioning(self, model):
        """Test that class conditioning affects generated samples."""
        model.eval()

        with torch.no_grad():
            samples_class0 = model.sample_ddim(
                class_id=0, n_samples=50, ddim_steps=10, device="cpu"
            )
            samples_class1 = model.sample_ddim(
                class_id=1, n_samples=50, ddim_steps=10, device="cpu"
            )

        # Samples from different classes should be different
        # (at least in distribution, if not deterministic)
        diff = (samples_class0.mean() - samples_class1.mean()).abs()
        assert diff > 0.01, "Classes don't seem to affect generation"

    def test_ddim_determinism(self, model):
        """Test DDIM determinism with fixed seed."""
        model.eval()

        torch.manual_seed(42)
        samples1 = model.sample_ddim(
            class_id=5, n_samples=32, ddim_steps=5, eta=0.0, device="cpu"
        )

        torch.manual_seed(42)
        samples2 = model.sample_ddim(
            class_id=5, n_samples=32, ddim_steps=5, eta=0.0, device="cpu"
        )

        # DDIM with eta=0 should be deterministic with same seed
        assert torch.allclose(samples1, samples2, atol=1e-5), "DDIM not deterministic"

    def test_ddim_stochasticity(self, model):
        """Test that DDIM with eta>0 is stochastic."""
        model.eval()

        with torch.no_grad():
            samples1 = model.sample_ddim(
                class_id=5, n_samples=32, ddim_steps=5, eta=1.0, device="cpu"
            )
            samples2 = model.sample_ddim(
                class_id=5, n_samples=32, ddim_steps=5, eta=1.0, device="cpu"
            )

        # With eta > 0, results should differ
        assert not torch.allclose(samples1, samples2), "DDIM not stochastic with eta>0"

    def test_batch_sizes(self, model):
        """Test forward pass with various batch sizes."""
        model.eval()

        for batch_size in [1, 2, 8, 16, 32]:
            x_t = torch.randn(batch_size, 2381)
            t = torch.randint(0, 1000, (batch_size,))
            class_id = torch.randint(0, 100, (batch_size,))

            noise_pred = model(x_t, t, class_id)

            assert noise_pred.shape == (batch_size, 2381)
            assert not torch.isnan(noise_pred).any()

    def test_all_timesteps(self, model):
        """Test that model works for all timesteps."""
        model.eval()
        x_t = torch.randn(4, 2381)
        class_id = torch.zeros(4, dtype=torch.long)

        # Test a few timesteps from different ranges
        for t in [0, 250, 500, 750, 999]:
            t_tensor = torch.full((4,), t, dtype=torch.long)
            noise_pred = model(x_t, t_tensor, class_id)

            assert noise_pred.shape == (4, 2381)
            assert not torch.isnan(noise_pred).any()

    def test_gradient_flow(self, model):
        """Test that gradients flow through model."""
        model.train()

        x_t = torch.randn(4, 2381, requires_grad=True)
        t = torch.randint(0, 1000, (4,))
        class_id = torch.randint(0, 100, (4,))

        noise_pred = model(x_t, t, class_id)
        loss = noise_pred.sum()
        loss.backward()

        # Check gradients
        assert x_t.grad is not None
        assert model.input_proj.weight.grad is not None
        assert model.output_proj.weight.grad is not None

    def test_small_model(self):
        """Test with smaller model for speed."""
        model = TabDDPM(
            d_input=100,
            n_classes=10,
            d_hidden=64,
            n_blocks=2,
            T=100,
            dropout=0.1,
        )
        model.eval()

        x_t = torch.randn(4, 100)
        t = torch.randint(0, 100, (4,))
        class_id = torch.randint(0, 10, (4,))

        noise_pred = model(x_t, t, class_id)

        assert noise_pred.shape == (4, 100)
        assert not torch.isnan(noise_pred).any()

    @pytest.mark.slow
    def test_no_nan_generation(self, model):
        """Test that generation doesn't produce NaN for any class."""
        model.eval()

        with torch.no_grad():
            for class_id in range(0, 100, 20):  # Test 5 classes
                samples = model.sample_ddim(
                    class_id=class_id, n_samples=10, ddim_steps=5, device="cpu"
                )

                assert not torch.isnan(samples).any(), f"NaN generated for class {class_id}"
                assert not torch.isinf(samples).any(), f"Inf generated for class {class_id}"

    def test_different_device(self):
        """Test model on CPU."""
        model = TabDDPM(
            d_input=256,
            n_classes=50,
            d_hidden=128,
            n_blocks=2,
            T=100,
        )
        model.eval()

        x_t = torch.randn(4, 256)
        t = torch.randint(0, 100, (4,))
        class_id = torch.randint(0, 50, (4,))

        noise_pred = model(x_t, t, class_id)

        assert noise_pred.shape == (4, 256)
        assert noise_pred.device.type == "cpu"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
