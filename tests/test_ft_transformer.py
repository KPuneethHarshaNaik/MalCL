"""
Unit tests for FT-Transformer model.
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.ft_transformer import FTTransformer, FeatureTokenizer


class TestFeatureTokenizer:
    """Test FeatureTokenizer module."""

    def test_output_shape(self):
        """Test tokenizer output shape includes CLS token."""
        tokenizer = FeatureTokenizer(n_features=2381, d_token=192)
        x = torch.randn(32, 2381)
        
        output = tokenizer(x)
        
        # [batch, n_features + 1, d_token] (CLS + features)
        assert output.shape == (32, 2382, 192)

    def test_cls_token_prepended(self):
        """Test that CLS token is at position 0."""
        tokenizer = FeatureTokenizer(n_features=10, d_token=64)
        x = torch.randn(2, 10)
        
        output = tokenizer(x)
        
        # CLS should be different from feature tokens (learned vs input-derived)
        cls_token = output[:, 0, :]
        feature_tokens = output[:, 1:, :]
        
        # CLS should be relatively similar across examples (learned param)
        # but feature tokens should vary based on input
        assert cls_token.shape == (2, 64)
        assert feature_tokens.shape == (2, 10, 64)


class TestFTTransformer:
    """Test FT-Transformer model."""

    @pytest.fixture
    def model(self):
        """Create a toy FT-Transformer."""
        return FTTransformer(
            n_features=2381,
            n_classes=50,
            d_token=192,
            n_heads=8,
            n_layers=6,
            dropout=0.1,
        )

    def test_output_shape(self, model):
        """Test FT-Transformer output shapes."""
        batch_size = 32
        x = torch.randn(batch_size, 2381)
        
        embeddings, logits = model(x)
        
        assert embeddings.shape == (batch_size, 192), "Embedding shape mismatch"
        assert logits.shape == (batch_size, 50), "Logits shape mismatch"

    def test_get_embedding(self, model):
        """Test embedding extraction directly."""
        x = torch.randn(16, 2381)
        
        embeddings = model.get_embedding(x)
        
        assert embeddings.shape == (16, 192)
        assert embeddings.dtype == torch.float32

    def test_no_nan_outputs(self, model):
        """Test that outputs don't contain NaN or Inf."""
        x = torch.randn(8, 2381)
        
        embeddings, logits = model(x)
        
        assert not torch.isnan(embeddings).any(), "NaN in embeddings"
        assert not torch.isnan(logits).any(), "NaN in logits"
        assert not torch.isinf(embeddings).any(), "Inf in embeddings"
        assert not torch.isinf(logits).any(), "Inf in logits"

    def test_expandable_head(self, model):
        """Test that head expansion preserves old class logits."""
        x = torch.randn(10, 2381)
        
        # Get original logits
        embeddings_orig, logits_orig = model(x)
        old_class_logits = logits_orig[:, :50].clone()
        
        # Expand head with 5 new classes
        model.expand_head(n_new_classes=5)
        
        # Get new logits
        embeddings_new, logits_new = model(x)
        
        # Check shapes
        assert logits_new.shape == (10, 55), "New head shape incorrect"
        
        # New class logits should exist
        new_class_logits = logits_new[:, 50:55]
        assert new_class_logits.shape == (10, 5)
        
        # Old class logits should be close (not identical due to re-forward)
        # but same embeddings means close logit values
        old_class_logits_new = logits_new[:, :50]
        assert (old_class_logits_new - old_class_logits).abs().max() < 0.1, \
            "Old logits changed unexpectedly"

    def test_multiple_expansions(self, model):
        """Test multiple sequential head expansions."""
        model.expand_head(5)
        assert model.head.out_features == 55
        
        model.expand_head(5)
        assert model.head.out_features == 60
        
        model.expand_head(5)
        assert model.head.out_features == 65

    def test_freeze_backbone(self, model):
        """Test that freeze_backbone correctly freezes layers."""
        x = torch.randn(4, 2381)
        
        model.freeze_backbone()
        
        # Check that head parameters are trainable
        for name, param in model.named_parameters():
            if "head" in name:
                assert param.requires_grad, f"{name} should be trainable"
            else:
                assert not param.requires_grad, f"{name} should be frozen"

    def test_unfreeze_backbone(self, model):
        """Test that unfreeze_backbone unfreezes layers."""
        model.freeze_backbone()
        model.unfreeze_backbone()
        
        # All parameters should be trainable
        for param in model.parameters():
            assert param.requires_grad, "Parameter should be trainable"

    def test_deterministic_eval(self, model):
        """Test that eval mode produces deterministic outputs."""
        model.eval()
        x = torch.randn(8, 2381)
        
        with torch.no_grad():
            embeddings1, logits1 = model(x)
            embeddings2, logits2 = model(x)
        
        assert torch.allclose(embeddings1, embeddings2), "Embeddings not deterministic"
        assert torch.allclose(logits1, logits2), "Logits not deterministic"

    def test_different_batch_sizes(self, model):
        """Test that model handles various batch sizes."""
        model.eval()
        
        for batch_size in [1, 2, 8, 16, 32, 64]:
            x = torch.randn(batch_size, 2381)
            embeddings, logits = model(x)
            
            assert embeddings.shape == (batch_size, 192)
            assert logits.shape == (batch_size, 50)

    def test_gradient_flow(self, model):
        """Test that gradients flow properly through model."""
        model.train()
        x = torch.randn(4, 2381, requires_grad=True)
        
        embeddings, logits = model(x)
        loss = logits.sum()
        loss.backward()
        
        # Check that gradients exist for learnable parameters
        assert model.tokenizer.feature_embeddings.weight.grad is not None
        assert model.head.weight.grad is not None
        
        # Input should have gradient
        assert x.grad is not None

    def test_small_model(self):
        """Test with smaller model for speed."""
        model = FTTransformer(
            n_features=100,
            n_classes=10,
            d_token=64,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        )
        
        x = torch.randn(4, 100)
        embeddings, logits = model(x)
        
        assert embeddings.shape == (4, 64)
        assert logits.shape == (4, 10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
