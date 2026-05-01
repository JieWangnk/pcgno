"""
DeepONet for unstructured mesh CFD data.

Operates directly on mesh coordinates without interpolation to regular grid.
Branch network encodes parameters, trunk network encodes spatial coordinates.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional, Tuple


class FourierFeatures(nn.Module):
    """Fourier feature encoding for spatial coordinates."""

    def __init__(self, input_dim: int = 2, num_frequencies: int = 64, scale: float = 10.0):
        super().__init__()
        self.num_frequencies = num_frequencies
        # Random Fourier features (fixed, not learned)
        B = torch.randn(input_dim, num_frequencies) * scale
        self.register_buffer('B', B)

    @property
    def output_dim(self):
        return self.num_frequencies * 2  # sin and cos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_points, input_dim) or (num_points, input_dim)
        Returns:
            features: (..., num_frequencies * 2)
        """
        # x @ B: (..., num_frequencies)
        proj = torch.matmul(x, self.B) * 2 * np.pi
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class BranchNetwork(nn.Module):
    """Encodes boundary condition / physics parameters."""

    def __init__(
        self,
        input_dim: int = 11,  # 9 params + 2 phase (sin/cos)
        hidden_dims: List[int] = [128, 256, 256],
        output_dim: int = 256,
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            params: (batch, input_dim)
        Returns:
            embedding: (batch, output_dim)
        """
        return self.network(params)


class TrunkNetwork(nn.Module):
    """Encodes spatial coordinates with Fourier features."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dims: List[int] = [128, 256, 256],
        output_dim: int = 256,
        num_frequencies: int = 64,
        freq_scale: float = 10.0,
    ):
        super().__init__()

        self.fourier = FourierFeatures(input_dim, num_frequencies, freq_scale)

        layers = []
        prev_dim = self.fourier.output_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (num_points, input_dim) or (batch, num_points, input_dim)
        Returns:
            embedding: (num_points, output_dim) or (batch, num_points, output_dim)
        """
        features = self.fourier(coords)
        return self.network(features)


class DeepONet(nn.Module):
    """
    DeepONet for hemodynamic field prediction on unstructured mesh.

    Predicts field values at arbitrary query points given physics parameters.
    Output = sum_i(branch_i * trunk_i) + bias
    """

    def __init__(
        self,
        param_dim: int = 11,  # 9 physics params + 2 phase encoding
        coord_dim: int = 2,   # x, y coordinates
        embed_dim: int = 256,
        num_outputs: int = 3,  # Ux, Uy, P
        branch_hidden: List[int] = [128, 256, 256],
        trunk_hidden: List[int] = [128, 256, 256],
        num_frequencies: int = 64,
        freq_scale: float = 10.0,
    ):
        super().__init__()

        self.param_dim = param_dim
        self.coord_dim = coord_dim
        self.embed_dim = embed_dim
        self.num_outputs = num_outputs

        # Separate branch network for each output field
        self.branch_nets = nn.ModuleList([
            BranchNetwork(param_dim, branch_hidden, embed_dim)
            for _ in range(num_outputs)
        ])

        # Shared trunk network
        self.trunk_net = TrunkNetwork(
            coord_dim, trunk_hidden, embed_dim, num_frequencies, freq_scale
        )

        # Output biases
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(1)) for _ in range(num_outputs)
        ])

    def forward(
        self,
        params: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            params: (batch, param_dim) - physics parameters
            coords: (num_points, coord_dim) - query coordinates (shared across batch)

        Returns:
            output: (batch, num_points, num_outputs)
        """
        batch_size = params.shape[0]
        num_points = coords.shape[0]

        # Trunk embedding: (num_points, embed_dim)
        trunk_embed = self.trunk_net(coords)

        outputs = []
        for branch_net, bias in zip(self.branch_nets, self.biases):
            # Branch embedding: (batch, embed_dim)
            branch_embed = branch_net(params)

            # Dot product: (batch, num_points)
            # branch_embed: (batch, embed_dim)
            # trunk_embed: (num_points, embed_dim)
            output = torch.einsum('be,pe->bp', branch_embed, trunk_embed) + bias
            outputs.append(output)

        # Stack: (batch, num_points, num_outputs)
        return torch.stack(outputs, dim=-1)


class DeepONetWithProjection(nn.Module):
    """
    Legacy wrapper kept for offline grid-projection diagnostics only.

    Exact Helmholtz projection is defined on the auxiliary regular grid, not on
    the native mesh. Training now uses a mesh-native divergence regularizer in
    experiments/train_deeponet.py instead of silently returning raw outputs.
    """

    def __init__(self, deeponet: DeepONet, grid_resolution: Tuple[int, int] = (128, 32)):
        super().__init__()
        self.deeponet = deeponet
        self.grid_resolution = grid_resolution

        from .helmholtz import HelmholtzProjection
        self.projection = HelmholtzProjection(resolution_hw=grid_resolution)

    def forward(
        self,
        params: torch.Tensor,
        coords: torch.Tensor,
        apply_projection: bool = True,
    ) -> torch.Tensor:
        """Forward raw predictions or fail loudly for unsupported projection."""
        pred = self.deeponet(params, coords)

        if not apply_projection:
            return pred

        raise NotImplementedError(
            "Exact Helmholtz projection is not defined on the unstructured mesh. "
            "Use the point-cloud divergence regularizer during training or the "
            "offline diagnostic script for mesh-grid-mesh comparisons."
        )
