"""
FT-Transformer: Feature Tokenizer + Transformer Architecture
Based on Gorishniy et al. 2021 for tabular data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class FeatureTokenizer(nn.Module):
    """
    Maps raw features to embeddings.
    For numerical features: Linear(1, d_token)
    Add CLS token for sample-level representation.
    """

    def __init__(self, n_features: int, d_token: int):
        """
        Args:
            n_features: Number of input features (e.g., 2381 for EMBER)
            d_token: Embedding dimension (e.g., 192)
        """
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token

        # Numerical tokenizers: one per feature
        self.feature_embeddings = nn.Linear(1, d_token)

        # CLS token: learnable embedding for the sample
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))

        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, n_features] raw features

        Returns:
            embeddings: [batch_size, n_features + 1, d_token]
            (includes CLS token at position 0)
        """
        batch_size = x.shape[0]

        # Reshape for feature embedding: [batch, n_features, 1]
        x_expanded = x.unsqueeze(-1)

        # Apply tokenizer to each feature: [batch, n_features, d_token]
        feature_tokens = self.feature_embeddings(x_expanded)

        # Prepend CLS token: [batch, 1, d_token]
        cls_tokens = self.cls_token.expand(batch_size, 1, self.d_token)

        # Concatenate: [batch, n_features + 1, d_token]
        embeddings = torch.cat([cls_tokens, feature_tokens], dim=1)

        return embeddings


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with prenorm."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]

        Returns:
            output: [batch, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # Project to Q, K, V: [batch, seq_len, d_model]
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Reshape for multi-head: [batch, seq_len, n_heads, d_k]
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k)

        # Transpose to [batch, n_heads, seq_len, d_k]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        context = torch.matmul(attn_weights, V)  # [batch, n_heads, seq_len, d_k]

        # Concatenate heads: [batch, seq_len, d_model]
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, d_model)

        # Final output projection
        output = self.out_proj(context)

        return output


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.gelu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer with prenorm."""

    def __init__(self, d_model: int, n_heads: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ffn, dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Prenorm: LayerNorm → Attn → Residual
        attn_out = self.attn(self.attn_norm(x))
        x = x + self.dropout(attn_out)

        # Prenorm: LayerNorm → FFN → Residual
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + self.dropout(ffn_out)

        return x


class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer for tabular malware classification.
    Returns embeddings and logits.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_token: int = 192,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ffn_factor: int = 4,
        dropout: float = 0.1,
    ):
        """
        Args:
            n_features: Number of input features (2381 for EMBER)
            n_classes: Initial number of classes for classification head
            d_token: Token embedding dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ffn_factor: FFN hidden dim = d_token * d_ffn_factor
            dropout: Dropout rate
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes
        self.d_token = d_token

        # Feature tokenizer
        self.tokenizer = FeatureTokenizer(n_features, d_token)

        # Transformer encoder layers
        d_ffn = d_token * d_ffn_factor
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(d_token, n_heads, d_ffn, dropout)
                for _ in range(n_layers)
            ]
        )

        # Classification head
        self.head = nn.Linear(d_token, n_classes)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract CLS token embedding (before classification head).

        Args:
            x: [batch_size, n_features] raw features

        Returns:
            embeddings: [batch_size, d_token] CLS token representations
        """
        # Tokenize features
        tokens = self.tokenizer(x)  # [batch, n_features + 1, d_token]

        # Pass through transformer layers
        for layer in self.layers:
            tokens = layer(tokens)

        # Extract CLS token (position 0)
        cls_embedding = tokens[:, 0, :]  # [batch, d_token]

        return cls_embedding

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: extract embedding and compute logits.

        Args:
            x: [batch_size, n_features] raw features

        Returns:
            embeddings: [batch_size, d_token] CLS token representations
            logits: [batch_size, n_classes] classification logits
        """
        embeddings = self.get_embedding(x)
        logits = self.head(embeddings)

        return embeddings, logits

    def expand_head(self, n_new_classes: int):
        """
        Expand classification head for continual learning.
        Add n_new_classes to the output layer.

        Strategy: Initialize new weights as mean of K nearest existing class weights.
        This preserves logit scale and prevents disruption.

        Args:
            n_new_classes: Number of new classes to add
        """
        old_head = self.head
        n_old_classes = old_head.out_features

        # Compute cosine similarity between all old class weights
        old_weights = old_head.weight.data  # [n_old_classes, d_token]
        old_weights_norm = F.normalize(old_weights, dim=1)

        # Initialize new weights as mean of 5 nearest old classes
        K = min(5, n_old_classes)
        new_weights_list = []

        for _ in range(n_new_classes):
            # Pick random old class and get K nearest neighbors
            anchor_idx = torch.randint(0, n_old_classes, (1,)).item()
            anchor = old_weights_norm[anchor_idx]

            # Compute cosine distances to all other classes
            distances = 1 - torch.mm(anchor.unsqueeze(0), old_weights_norm.t()).squeeze()

            # Get K nearest (lowest distance)
            k_nearest_idx = torch.topk(distances, K, largest=False).indices
            k_nearest_weights = old_weights[k_nearest_idx]

            # Mean of K nearest
            new_weight = k_nearest_weights.mean(dim=0)
            new_weights_list.append(new_weight)

        new_weights_all = torch.cat(
            [old_weights, torch.stack(new_weights_list)], dim=0
        )  # [n_old + n_new, d_token]

        # Create new head
        new_head = nn.Linear(self.d_token, n_old_classes + n_new_classes)
        new_head.weight.data = new_weights_all

        # Copy old biases, initialize new biases
        old_bias = old_head.bias.data if old_head.bias is not None else torch.zeros(n_old_classes)
        new_bias = torch.cat([old_bias, torch.zeros(n_new_classes, device=old_bias.device)])
        new_head.bias.data = new_bias

        self.head = new_head

    def freeze_backbone(self):
        """Freeze all layers except classification head (for LoRA fine-tuning)."""
        for name, param in self.named_parameters():
            if "head" not in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all layers."""
        for param in self.parameters():
            param.requires_grad = True
