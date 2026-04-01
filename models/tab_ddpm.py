"""
TabDDPM: Class-Conditional Denoising Diffusion Model for Tabular Data
For generating synthetic malware samples for replay.
"""

import math
import torch
import torch.nn as nn
from typing import Optional, Tuple


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [batch_size] time indices (0 to T-1)

        Returns:
            embeddings: [batch_size, d_model] sinusoidal embeddings
        """
        batch_size = t.shape[0]
        device = t.device

        # Compute sinusoidal positional encoding
        half_dim = self.d_model // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=device) * -emb)

        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

        return emb


class AdaLayerNorm(nn.Module):
    """Adaptive Layer Normalization with conditioning."""

    def __init__(self, d_model: int, condition_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.scale_shift = nn.Linear(condition_dim, 2 * d_model)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, d_model] features
            condition: [batch, condition_dim] conditioning vector

        Returns:
            normalized and scaled/shifted features: [batch, d_model]
        """
        normalized = self.norm(x)
        scale_shift = self.scale_shift(condition)  # [batch, 2*d_model]
        scale, shift = scale_shift.chunk(2, dim=1)

        return normalized * (1 + scale) + shift


class ResidualBlock(nn.Module):
    """Residual block with adaptive layer norm for diffusion model."""

    def __init__(self, d_model: int, d_hidden: int, condition_dim: int, dropout: float = 0.1):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_hidden)
        self.linear2 = nn.Linear(d_hidden, d_model)

        self.norm1 = AdaLayerNorm(d_hidden, condition_dim)
        self.norm2 = nn.LayerNorm(d_model)

        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

        # Skip connection for dimension mismatch
        self.skip_proj = None
        if d_model != d_hidden:
            self.skip_proj = nn.Linear(d_model, d_hidden)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, d_model] corrupted features
            condition: [batch, condition_dim] time + class condition

        Returns:
            output: [batch, d_model] predicted noise
        """
        # First projection
        h = self.linear1(x)

        # Aggregate skip connection for first layer
        skip = x if self.skip_proj is None else self.skip_proj(x)

        # Norm + condition
        h = self.norm1(h, condition)

        # Activation + dropout
        h = self.act(h)
        h = self.dropout(h)

        # Second projection
        h = self.linear2(h)

        # Skip connection
        h = h + skip

        # Final norm
        h = self.norm2(h)

        return h


class TabDDPM(nn.Module):
    """
    Class-conditional denoising diffusion model for tabular data.
    Generates synthetic malware samples for continual learning replay.
    """

    def __init__(
        self,
        d_input: int,  # feature dimension (2381 for EMBER)
        n_classes: int,  # number of classes
        d_hidden: int = 512,
        n_blocks: int = 6,
        time_emb_dim: int = 256,
        class_emb_dim: int = 128,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_input: Feature dimension
            n_classes: Number of classes
            d_hidden: Hidden dimension of residual blocks
            n_blocks: Number of residual blocks
            time_emb_dim: Time embedding dimension
            class_emb_dim: Class embedding dimension
            T: Number of diffusion timesteps
            beta_start: Start of noise schedule
            beta_end: End of noise schedule
            dropout: Dropout rate
        """
        super().__init__()

        self.d_input = d_input
        self.n_classes = n_classes
        self.d_hidden = d_hidden
        self.T = T

        # Time embedding
        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Class embedding
        self.class_emb = nn.Embedding(n_classes, class_emb_dim)

        # Combine time + class into condition vector
        condition_dim = time_emb_dim + class_emb_dim
        self.condition_proj = nn.Linear(condition_dim, condition_dim)

        # Input projection
        self.input_proj = nn.Linear(d_input, d_hidden)

        # Residual blocks
        self.blocks = nn.ModuleList(
            [ResidualBlock(d_hidden, d_hidden, condition_dim, dropout) for _ in range(n_blocks)]
        )

        # Output projection to predict noise
        self.output_proj = nn.Linear(d_hidden, d_input)

        # Noise schedule (linear)
        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        
        # Precompute useful terms
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))

    def q_sample(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward diffusion: x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise

        Args:
            x_0: [batch, d_input] clean samples
            t: [batch] timestep indices
            noise: [batch, d_input] Gaussian noise

        Returns:
            x_t: [batch, d_input] noisy samples
        """
        sqrt_alpha = self.sqrt_alphas_cumprod[t]  # [batch]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t]  # [batch]

        # Reshape for broadcasting: [batch, 1]
        sqrt_alpha = sqrt_alpha.unsqueeze(1)
        sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(1)

        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

        return x_t

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, class_id: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict noise from corrupted sample.

        Args:
            x_t: [batch, d_input] corrupted samples
            t: [batch] timestep indices
            class_id: [batch] class indices

        Returns:
            noise_pred: [batch, d_input] predicted noise
        """
        # Time embedding
        t_emb = self.time_emb(t)  # [batch, time_emb_dim]
        t_emb = self.time_proj(t_emb)  # [batch, time_emb_dim]

        # Class embedding
        class_emb = self.class_emb(class_id)  # [batch, class_emb_dim]

        # Combine: [batch, time_emb_dim + class_emb_dim]
        condition = torch.cat([t_emb, class_emb], dim=1)
        condition = self.condition_proj(condition)

        # Input projection
        h = self.input_proj(x_t)  # [batch, d_hidden]

        # Residual blocks
        for block in self.blocks:
            h = block(h, condition)

        # Output
        noise_pred = self.output_proj(h)  # [batch, d_input]

        return noise_pred

    @torch.no_grad()
    def sample_ddim(
        self,
        class_id: int,
        n_samples: int = 100,
        ddim_steps: int = 50,
        eta: float = 0.0,
        device: str = "cpu",
    ) -> torch.Tensor:
        """
        Sample from the diffusion model using DDIM (50 steps = fast).

        Args:
            class_id: Class to generate samples for
            n_samples: Number of samples to generate
            ddim_steps: Number of denoising steps
            eta: DDIM noise level (0.0 = deterministic)
            device: Device to generate on

        Returns:
            samples: [n_samples, d_input] synthetic samples
        """
        self.eval()

        # Sample initial noise
        x_t = torch.randn(n_samples, self.d_input, device=device)

        # DDIM timestep schedule
        timesteps = torch.linspace(0, self.T - 1, ddim_steps + 1, dtype=torch.long, device=device)
        timesteps = list(reversed(timesteps.tolist()))

        # Class tensor
        class_tensor = torch.full((n_samples,), class_id, dtype=torch.long, device=device)

        # Iterative denoising
        for i in range(len(timesteps) - 1):
            t_curr = timesteps[i]
            t_next = timesteps[i + 1]

            # Predict noise
            t_tensor = torch.full((n_samples,), t_curr, dtype=torch.long, device=device)
            noise_pred = self.forward(x_t, t_tensor, class_tensor)

            # DDIM step
            alpha_t = self.alphas_cumprod[t_curr]
            alpha_next = self.alphas_cumprod[t_next]

            # x_next = (sqrt(alpha_next) / sqrt(alpha_t)) * (x_t - sqrt(1 - alpha_t) * noise)
            #        + sqrt(1 - alpha_next - eta^2 * ...) * noise_sched + eta * ...

            sigma = (
                eta * torch.sqrt((1 - alpha_next) / (1 - alpha_t))
                * torch.sqrt(1 - alpha_t / alpha_next)
            )

            x_next = (
                (x_t - torch.sqrt(1 - alpha_t).unsqueeze(1) * noise_pred)
                * torch.sqrt(alpha_next / alpha_t).unsqueeze(1)
            )

            if eta > 0:
                x_next = x_next + sigma.unsqueeze(1) * torch.randn_like(x_t)

            x_t = x_next

        return x_t

    @torch.no_grad()
    def sample_ddpm(
        self, class_id: int, n_samples: int = 100, device: str = "cpu"
    ) -> torch.Tensor:
        """
        Sample using full DDPM schedule (slower but potentially better quality).

        Args:
            class_id: Class to generate samples for
            n_samples: Number of samples to generate
            device: Device to generate on

        Returns:
            samples: [n_samples, d_input] synthetic samples
        """
        self.eval()

        x_t = torch.randn(n_samples, self.d_input, device=device)
        class_tensor = torch.full((n_samples,), class_id, dtype=torch.long, device=device)

        for t in reversed(range(self.T)):
            t_tensor = torch.full((n_samples,), t, dtype=torch.long, device=device)

            # Predict noise
            noise_pred = self.forward(x_t, t_tensor, class_tensor)

            # Denoising step
            alpha_t = self.alphas[t]
            alpha_cumprod_t = self.alphas_cumprod[t]
            alpha_cumprod_prev = self.alphas_cumprod[t - 1] if t > 0 else torch.tensor(1.0)

            # Mean
            posterior_mean_coef1 = torch.sqrt(alpha_cumprod_prev) * (1 - alpha_t) / (
                1 - alpha_cumprod_t
            )
            posterior_mean_coef2 = torch.sqrt(alpha_t) * (1 - alpha_cumprod_prev) / (
                1 - alpha_cumprod_t
            )

            mean = (
                posterior_mean_coef1.unsqueeze(1) * x_t
                - posterior_mean_coef2.unsqueeze(1) * noise_pred
            )

            # Variance
            posterior_variance = (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * (1 - alpha_t)
            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = mean + torch.sqrt(posterior_variance).unsqueeze(1) * noise
            else:
                x_t = mean

        return x_t
