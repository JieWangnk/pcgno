"""
Baseline neural operator architectures.

Simple models for the comparison study:
- MLP: Fully connected, takes (x, y, params) -> (u, v, p)
- FNO2D: Fourier Neural Operator for 2D fields
- UNet: Encoder-decoder with skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class MLP(nn.Module):
    """
    Simple MLP that maps (x, y, constriction, Re) -> (u, v, p).

    For pointwise prediction. Not efficient for full fields but
    useful as a simple baseline.
    """

    def __init__(
        self,
        input_dim: int = 4,  # x, y, constriction, Re
        output_dim: int = 3,  # u, v, p
        hidden_dims: List[int] = [128, 128, 128, 128],
        activation: str = 'gelu',
    ):
        super().__init__()

        self.activation = getattr(F, activation)

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))

        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, N, input_dim) or (batch, H, W, input_dim)

        Returns:
            (batch, N, output_dim) or (batch, H, W, output_dim)
        """
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


class SpectralConv2d(nn.Module):
    """
    Spectral convolution layer for FNO.

    Performs convolution in Fourier space by learning weights
    for the first `modes` Fourier modes.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes in x
        self.modes2 = modes2  # Number of Fourier modes in y

        # Xavier-like initialization for complex weights
        # Variance should be 1/in_channels to maintain variance through einsum
        self.scale = (1 / in_channels) ** 0.5
        self.weights1 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Complex multiplication in Fourier space."""
        # x: (batch, in_channels, H, W)
        # weights: (in_channels, out_channels, modes1, modes2)
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        H, W = x.size(-2), x.size(-1)

        # FFT (rfft2 output: H x W//2+1)
        x_ft = torch.fft.rfft2(x)

        # Clamp modes to fit actual dimensions
        modes1 = min(self.modes1, H // 2)
        modes2 = min(self.modes2, x_ft.size(-1))

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            batch_size, self.out_channels, H, W // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )

        # Use clamped modes for indexing
        out_ft[:, :, :modes1, :modes2] = \
            self.compl_mul2d(x_ft[:, :, :modes1, :modes2], self.weights1[:, :, :modes1, :modes2])
        out_ft[:, :, -modes1:, :modes2] = \
            self.compl_mul2d(x_ft[:, :, -modes1:, :modes2], self.weights2[:, :, :modes1, :modes2])

        # Inverse FFT
        return torch.fft.irfft2(out_ft, s=(H, W))


class FNO2d(nn.Module):
    """
    2D Fourier Neural Operator.

    Maps input field (batch, in_channels, H, W) to output field (batch, out_channels, H, W).
    Handles non-square grids by clamping modes to fit dimensions.
    """

    def __init__(
        self,
        in_channels: int = 2,   # e.g., (constriction_field, Re_field) or (x, y)
        out_channels: int = 3,  # (u, v, p)
        modes1: int = 12,       # Will be clamped to H//2 if needed
        modes2: int = 8,        # Will be clamped to W//2+1 if needed (rfft)
        width: int = 32,
        n_layers: int = 4,
    ):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers

        # Input projection
        self.p = nn.Conv2d(in_channels, width, 1)

        # Spectral convolution layers
        self.convs = nn.ModuleList([
            SpectralConv2d(width, width, modes1, modes2)
            for _ in range(n_layers)
        ])

        # Local convolutions (bypass)
        self.ws = nn.ModuleList([
            nn.Conv2d(width, width, 1)
            for _ in range(n_layers)
        ])

        # Output projection
        self.q = nn.Sequential(
            nn.Conv2d(width, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, in_channels, H, W)

        Returns:
            (batch, out_channels, H, W)
        """
        # Lift to higher dimension
        x = self.p(x)

        # Fourier layers
        for conv, w in zip(self.convs, self.ws):
            x1 = conv(x)
            x2 = w(x)
            x = x1 + x2
            x = F.gelu(x)

        # Project to output
        return self.q(x)


class UNet(nn.Module):
    """
    Simple UNet for comparison.

    Encoder-decoder with skip connections.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 3,
        features: List[int] = [32, 64, 128, 256],
    ):
        super().__init__()

        # Encoder
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        in_ch = in_channels
        for f in features:
            self.encoder.append(self._block(in_ch, f))
            in_ch = f

        # Bottleneck
        self.bottleneck = self._block(features[-1], features[-1] * 2)

        # Decoder
        self.decoder = nn.ModuleList()
        self.upconvs = nn.ModuleList()

        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.decoder.append(self._block(f * 2, f))

        # Output
        self.output = nn.Conv2d(features[0], out_channels, 1)

    def _block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        skips = skips[::-1]
        for upconv, dec, skip in zip(self.upconvs, self.decoder, skips):
            x = upconv(x)
            # Handle size mismatch
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
            x = dec(x)

        return self.output(x)


# Factory function
def get_model(name: str, **kwargs) -> nn.Module:
    """Get model by name."""
    models = {
        'mlp': MLP,
        'fno': FNO2d,
        'unet': UNet,
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}. Choose from {list(models.keys())}")
    return models[name](**kwargs)
