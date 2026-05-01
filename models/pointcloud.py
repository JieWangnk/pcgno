"""
Point-cloud operators for unstructured continuity regularization.

These operators approximate velocity gradients directly on the mesh using
weighted local least-squares fits over k-nearest-neighbor neighborhoods.
They are not exact Helmholtz projections, but they provide a native,
differentiable incompressibility surrogate for unstructured meshes.

Supports both 2D and 3D point clouds.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PointCloudDivergenceOperator(nn.Module):
    """Approximate divergence on an unstructured point cloud (2D or 3D)."""

    def __init__(
        self,
        coords: torch.Tensor,
        n_neighbors: int = 12,
        ridge: float = 1e-3,
        weight_power: float = 1.0,
    ):
        super().__init__()

        coords = torch.as_tensor(coords, dtype=torch.float32)
        if coords.ndim != 2 or coords.shape[1] not in (2, 3):
            raise ValueError(f"coords must have shape (num_points, 2) or (num_points, 3), got {tuple(coords.shape)}")
        if n_neighbors >= coords.shape[0]:
            raise ValueError("n_neighbors must be smaller than the number of points")

        self.spatial_dim = coords.shape[1]
        self.n_neighbors = n_neighbors
        self.ridge = ridge
        self.weight_power = weight_power

        neighbors, coeffs = self._build_least_squares_operator(
            coords=coords,
            n_neighbors=n_neighbors,
            ridge=ridge,
            weight_power=weight_power,
        )

        self.register_buffer('coords', coords)
        self.register_buffer('neighbors', neighbors)
        # coeffs is (num_points, n_neighbors, spatial_dim) - gradient weights for each direction
        self.register_buffer('coeffs', coeffs)

    @staticmethod
    def _build_least_squares_operator(
        coords: torch.Tensor,
        n_neighbors: int,
        ridge: float,
        weight_power: float,
    ):
        """Build least-squares gradient operator coefficients."""
        num_points = coords.shape[0]
        dim = coords.shape[1]

        distances = torch.cdist(coords, coords)
        knn = torch.topk(distances, k=n_neighbors + 1, largest=False).indices[:, 1:]
        offsets = coords[knn] - coords.unsqueeze(1)  # (num_points, n_neighbors, dim)
        neighbor_dist = distances.gather(1, knn)

        weights = 1.0 / (neighbor_dist.clamp_min(1e-6) ** weight_power)
        eye = torch.eye(dim, dtype=coords.dtype)

        # Vectorized: build all coefficients at once
        # For each point: solve (A^T W A + ridge*I) c = A^T W
        # where A is offsets (n_neighbors, dim), W is diag(weights)

        coeffs_list = []
        for idx in range(num_points):
            A = offsets[idx]  # (n_neighbors, dim)
            w = weights[idx]  # (n_neighbors,)
            # Weighted Gram matrix: A^T @ diag(w) @ A
            gram = A.T @ (A * w.unsqueeze(-1)) + ridge * eye  # (dim, dim)
            # RHS: A^T @ diag(w) = A^T * w (broadcasting)
            rhs = A.T * w.unsqueeze(0)  # (dim, n_neighbors)
            # Solve for coefficients
            coeff = torch.linalg.solve(gram, rhs)  # (dim, n_neighbors)
            coeffs_list.append(coeff.T)  # (n_neighbors, dim)

        coeffs = torch.stack(coeffs_list, dim=0)  # (num_points, n_neighbors, dim)
        return knn.long(), coeffs

    def divergence(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Return approximate divergence with shape (batch, num_points).

        Args:
            velocity: (batch, num_points, dim) or (num_points, dim) where dim is 2 or 3
        """
        squeeze_batch = False
        if velocity.ndim == 2:
            velocity = velocity.unsqueeze(0)
            squeeze_batch = True

        if velocity.ndim != 3 or velocity.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"velocity must have shape (batch, num_points, {self.spatial_dim}) or "
                f"(num_points, {self.spatial_dim}), got {tuple(velocity.shape)}"
            )

        # Gather neighbor velocities: (batch, num_points, n_neighbors, dim)
        batch_size = velocity.shape[0]
        neighbors_expanded = self.neighbors.unsqueeze(0).unsqueeze(-1).expand(
            batch_size, -1, -1, self.spatial_dim
        )
        vel_neighbors = torch.gather(
            velocity.unsqueeze(2).expand(-1, -1, self.n_neighbors, -1),
            dim=1,
            index=neighbors_expanded
        )

        # Compute velocity differences: (batch, num_points, n_neighbors, dim)
        dv = vel_neighbors - velocity.unsqueeze(2)

        # Compute gradients: sum over neighbors with coefficients
        # coeffs: (num_points, n_neighbors, dim) -> gradient weights
        # dv: (batch, num_points, n_neighbors, dim)
        # For divergence, we need du/dx + dv/dy (+ dw/dz in 3D)
        # Each coeff[:, :, d] gives the weights for gradient in direction d

        # Gradient of component i in direction i
        # grad_ii = sum_j (dv[..., j, i] * coeff[..., j, i])
        div = torch.zeros(batch_size, velocity.shape[1], device=velocity.device)
        for d in range(self.spatial_dim):
            # Gradient of velocity component d in direction d
            grad_d = (dv[..., d] * self.coeffs[..., d].unsqueeze(0)).sum(dim=-1)
            div = div + grad_d

        if squeeze_batch:
            return div[0]
        return div

    def gradient(self, scalar_field: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient of a scalar field.

        Args:
            scalar_field: (batch, num_points) or (num_points,)

        Returns:
            gradient: (batch, num_points, dim) or (num_points, dim)
        """
        squeeze_batch = False
        if scalar_field.ndim == 1:
            scalar_field = scalar_field.unsqueeze(0)
            squeeze_batch = True

        batch_size = scalar_field.shape[0]
        num_points = scalar_field.shape[1]

        # Gather neighbor values
        neighbors_expanded = self.neighbors.unsqueeze(0).expand(batch_size, -1, -1)
        field_neighbors = torch.gather(
            scalar_field.unsqueeze(2).expand(-1, -1, self.n_neighbors),
            dim=1,
            index=neighbors_expanded
        )

        # Compute differences
        df = field_neighbors - scalar_field.unsqueeze(-1)  # (batch, num_points, n_neighbors)

        # Compute gradient in each direction
        # coeffs: (num_points, n_neighbors, dim)
        grad = torch.einsum('bpn,pnd->bpd', df, self.coeffs)

        if squeeze_batch:
            return grad[0]
        return grad

    def rms(self, velocity: torch.Tensor) -> torch.Tensor:
        """RMS divergence."""
        div = self.divergence(velocity)
        dims = tuple(range(1, div.ndim))
        return torch.sqrt((div ** 2).mean(dim=dims))

    def relative_rms(self, velocity: torch.Tensor) -> torch.Tensor:
        """RMS divergence relative to velocity magnitude."""
        rms = self.rms(velocity)
        if velocity.ndim == 2:
            velocity = velocity.unsqueeze(0)
        vel_mag = torch.sqrt((velocity ** 2).sum(dim=-1).mean(dim=1)).clamp_min(1e-8)
        return rms / vel_mag


class PointCloudDivergenceLoss(nn.Module):
    """Mean-squared divergence penalty on an unstructured mesh."""

    def __init__(
        self,
        coords: torch.Tensor,
        n_neighbors: int = 12,
        ridge: float = 1e-3,
        weight_power: float = 1.0,
    ):
        super().__init__()
        self.operator = PointCloudDivergenceOperator(
            coords=coords,
            n_neighbors=n_neighbors,
            ridge=ridge,
            weight_power=weight_power,
        )

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        div = self.operator.divergence(velocity)
        return (div ** 2).mean()
