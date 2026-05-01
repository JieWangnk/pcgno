"""
Physics-informed loss functions for hemodynamic surrogate models.

Implements:
1. Wall distance feature computation
2. Momentum (Navier-Stokes) residual loss
3. Boundary condition (no-slip) loss
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class WallDistanceComputer:
    """
    Compute wall distance for each mesh point.

    For axisymmetric stenosis:
    - y = 0 is centerline (axis of symmetry)
    - y = R(x) is the wall surface
    - Wall distance = R(x) - y for interior points
    """

    def __init__(self, coords: torch.Tensor, wall_tolerance: float = 0.02):
        """
        Args:
            coords: (num_points, 2) mesh coordinates [x, y]
            wall_tolerance: fraction of y-range to identify wall points
        """
        coords = torch.as_tensor(coords, dtype=torch.float32)
        self.coords = coords

        x = coords[:, 0]
        y = coords[:, 1]

        y_min, y_max = y.min().item(), y.max().item()
        y_range = y_max - y_min

        # Identify wall points (top boundary in axisymmetric coords)
        wall_mask = y > (y_max - wall_tolerance * y_range)
        self.wall_mask = wall_mask
        self.wall_coords = coords[wall_mask]

        # Identify centerline points
        centerline_mask = y < (y_min + wall_tolerance * y_range)
        self.centerline_mask = centerline_mask

        # Compute wall distance for each point
        # For axisymmetric: wall_dist = R(x) - r where r = y
        # We estimate R(x) by finding the wall point with closest x
        wall_x = self.wall_coords[:, 0]
        wall_y = self.wall_coords[:, 1]  # This is R(x) at wall

        wall_dist = torch.zeros(len(coords))
        for i in range(len(coords)):
            # Find closest wall point in x
            x_diff = torch.abs(wall_x - x[i])
            closest_wall_idx = x_diff.argmin()
            R_at_x = wall_y[closest_wall_idx]
            wall_dist[i] = R_at_x - y[i]

        # Normalize to [0, 1]
        self.wall_distance = wall_dist / wall_dist.max()
        self.wall_distance_raw = wall_dist

    def get_wall_distance(self) -> torch.Tensor:
        """Return normalized wall distance (0 at wall, 1 at centerline)."""
        return self.wall_distance

    def get_wall_mask(self) -> torch.Tensor:
        """Return boolean mask for wall points."""
        return self.wall_mask

    def get_centerline_mask(self) -> torch.Tensor:
        """Return boolean mask for centerline points."""
        return self.centerline_mask


class MomentumResidualLoss(nn.Module):
    """
    Navier-Stokes momentum residual loss (PINN-style).

    For steady incompressible axisymmetric flow:
    ρ(u·∇)u = -∇p + μ∇²u

    Simplified 2D (assuming quasi-steady):
    u ∂u/∂x + v ∂u/∂y = -∂p/∂x + ν(∂²u/∂x² + ∂²u/∂y²)
    u ∂v/∂x + v ∂v/∂y = -∂p/∂y + ν(∂²v/∂x² + ∂²v/∂y²)

    We approximate gradients using k-NN least squares.
    """

    def __init__(
        self,
        coords: torch.Tensor,
        n_neighbors: int = 12,
        nu: float = 3.5e-6,  # kinematic viscosity of blood (m²/s)
        rho: float = 1060.0,  # blood density (kg/m³)
    ):
        super().__init__()

        coords = torch.as_tensor(coords, dtype=torch.float32)
        self.nu = nu
        self.rho = rho

        # Build gradient operators using least squares
        neighbors, grad_x, grad_y, lap = self._build_gradient_operators(
            coords, n_neighbors
        )

        self.register_buffer('coords', coords)
        self.register_buffer('neighbors', neighbors)
        self.register_buffer('grad_x_coeffs', grad_x)
        self.register_buffer('grad_y_coeffs', grad_y)
        self.register_buffer('laplacian_coeffs', lap)

    def _build_gradient_operators(
        self,
        coords: torch.Tensor,
        n_neighbors: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build least-squares gradient operators."""
        n_points = len(coords)

        # Find k-nearest neighbors
        distances = torch.cdist(coords, coords)
        knn = torch.topk(distances, k=n_neighbors + 1, largest=False).indices[:, 1:]

        grad_x_coeffs = torch.zeros(n_points, n_neighbors)
        grad_y_coeffs = torch.zeros(n_points, n_neighbors)
        laplacian_coeffs = torch.zeros(n_points, n_neighbors)

        for i in range(n_points):
            neighbor_idx = knn[i]
            offsets = coords[neighbor_idx] - coords[i]  # (k, 2)
            dx, dy = offsets[:, 0], offsets[:, 1]

            # Weighted least squares (closer points have more weight)
            dist = torch.sqrt(dx**2 + dy**2).clamp_min(1e-8)
            w = 1.0 / dist

            # For gradient: f(x+dx, y+dy) ≈ f + ∂f/∂x·dx + ∂f/∂y·dy
            # Solve [dx dy] @ [∂f/∂x; ∂f/∂y] = Δf for each neighbor
            A = torch.stack([dx * w, dy * w], dim=1)  # (k, 2)
            ATA = A.T @ A + 1e-6 * torch.eye(2)
            ATA_inv = torch.linalg.inv(ATA)

            # Gradient coefficients: multiply by w then by ATA_inv columns
            grad_coeffs = (ATA_inv @ A.T).T  # (k, 2)
            grad_x_coeffs[i] = grad_coeffs[:, 0] * w
            grad_y_coeffs[i] = grad_coeffs[:, 1] * w

            # For Laplacian: ∇²f ≈ Σ_j w_j (f_j - f_i) / d²
            # Simplified: use sum of second derivatives
            laplacian_coeffs[i] = 2 * w / dist

        return knn.long(), grad_x_coeffs, grad_y_coeffs, laplacian_coeffs

    def compute_gradients(
        self,
        field: torch.Tensor,  # (batch, n_points) or (n_points,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ∂f/∂x and ∂f/∂y using pre-computed coefficients."""
        squeeze = False
        if field.ndim == 1:
            field = field.unsqueeze(0)
            squeeze = True

        # Get neighbor values
        f_neighbors = field[:, self.neighbors]  # (batch, n_points, k)
        f_center = field.unsqueeze(-1)  # (batch, n_points, 1)
        df = f_neighbors - f_center  # (batch, n_points, k)

        # Apply gradient coefficients
        df_dx = (df * self.grad_x_coeffs.unsqueeze(0)).sum(dim=-1)
        df_dy = (df * self.grad_y_coeffs.unsqueeze(0)).sum(dim=-1)

        if squeeze:
            return df_dx[0], df_dy[0]
        return df_dx, df_dy

    def compute_laplacian(
        self,
        field: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ∇²f using pre-computed coefficients."""
        squeeze = False
        if field.ndim == 1:
            field = field.unsqueeze(0)
            squeeze = True

        f_neighbors = field[:, self.neighbors]
        f_center = field.unsqueeze(-1)
        df = f_neighbors - f_center

        lap = (df * self.laplacian_coeffs.unsqueeze(0)).sum(dim=-1)

        if squeeze:
            return lap[0]
        return lap

    def forward(
        self,
        velocity: torch.Tensor,  # (batch, n_points, 2) - [u, v]
        pressure: torch.Tensor,  # (batch, n_points)
    ) -> torch.Tensor:
        """
        Compute momentum residual loss.

        Returns mean squared residual of N-S equations.
        """
        u = velocity[..., 0]  # (batch, n_points)
        v = velocity[..., 1]
        p = pressure

        # Compute velocity gradients
        du_dx, du_dy = self.compute_gradients(u)
        dv_dx, dv_dy = self.compute_gradients(v)

        # Compute pressure gradients
        dp_dx, dp_dy = self.compute_gradients(p)

        # Compute Laplacians
        lap_u = self.compute_laplacian(u)
        lap_v = self.compute_laplacian(v)

        # Momentum residuals (normalized by typical scales)
        # x-momentum: u·∂u/∂x + v·∂u/∂y + ∂p/∂x - ν·∇²u = 0
        res_x = u * du_dx + v * du_dy + dp_dx / self.rho - self.nu * lap_u

        # y-momentum: u·∂v/∂x + v·∂v/∂y + ∂p/∂y - ν·∇²v = 0
        res_y = u * dv_dx + v * dv_dy + dp_dy / self.rho - self.nu * lap_v

        # Mean squared residual
        loss = (res_x**2 + res_y**2).mean()

        return loss


class NoSlipBCLoss(nn.Module):
    """
    No-slip boundary condition loss.

    Penalizes non-zero velocity at wall points.
    """

    def __init__(
        self,
        coords: torch.Tensor,
        wall_tolerance: float = 0.02,
    ):
        super().__init__()

        wall_computer = WallDistanceComputer(coords, wall_tolerance)
        wall_mask = wall_computer.get_wall_mask()

        self.register_buffer('wall_mask', wall_mask)
        self.n_wall_points = wall_mask.sum().item()

        print(f"NoSlipBCLoss: {self.n_wall_points} wall points identified")

    def forward(
        self,
        velocity: torch.Tensor,  # (batch, n_points, 2)
    ) -> torch.Tensor:
        """Compute no-slip BC loss: ||u||² at wall points."""
        # Extract velocity at wall points
        vel_wall = velocity[:, self.wall_mask, :]  # (batch, n_wall, 2)

        # L2 loss
        loss = (vel_wall**2).mean()

        return loss


class AxisymmetryBCLoss(nn.Module):
    """
    Axisymmetry boundary condition loss at centerline.

    At r = 0 (centerline):
    - u_r = 0 (no radial velocity)
    - ∂u_x/∂r = 0 (zero gradient of axial velocity)
    """

    def __init__(
        self,
        coords: torch.Tensor,
        centerline_tolerance: float = 0.02,
    ):
        super().__init__()

        wall_computer = WallDistanceComputer(coords, centerline_tolerance)
        centerline_mask = wall_computer.get_centerline_mask()

        self.register_buffer('centerline_mask', centerline_mask)
        self.n_centerline_points = centerline_mask.sum().item()

        print(f"AxisymmetryBCLoss: {self.n_centerline_points} centerline points identified")

    def forward(
        self,
        velocity: torch.Tensor,  # (batch, n_points, 2) - [u_x, u_r]
    ) -> torch.Tensor:
        """Compute axisymmetry BC loss: u_r = 0 at centerline."""
        # Extract radial velocity at centerline
        u_r_centerline = velocity[:, self.centerline_mask, 1]  # (batch, n_centerline)

        # L2 loss
        loss = (u_r_centerline**2).mean()

        return loss


class PhysicsInformedLoss(nn.Module):
    """
    Combined physics-informed loss for hemodynamic surrogates.

    Total loss = λ_data * data_loss
               + λ_div * continuity_loss
               + λ_momentum * momentum_loss
               + λ_bc * bc_loss
    """

    def __init__(
        self,
        coords: torch.Tensor,
        lambda_data: float = 1.0,
        lambda_div: float = 0.01,
        lambda_momentum: float = 0.001,
        lambda_bc: float = 0.1,
        lambda_axisym: float = 0.01,
        n_neighbors: int = 12,
        use_momentum: bool = True,
        use_bc: bool = True,
    ):
        super().__init__()

        from .pointcloud import PointCloudDivergenceLoss

        self.lambda_data = lambda_data
        self.lambda_div = lambda_div
        self.lambda_momentum = lambda_momentum
        self.lambda_bc = lambda_bc
        self.lambda_axisym = lambda_axisym

        self.use_momentum = use_momentum
        self.use_bc = use_bc

        # Divergence loss
        self.div_loss = PointCloudDivergenceLoss(coords, n_neighbors=n_neighbors)

        # Momentum loss (PINN)
        if use_momentum:
            self.momentum_loss = MomentumResidualLoss(coords, n_neighbors=n_neighbors)

        # BC losses
        if use_bc:
            self.noslip_loss = NoSlipBCLoss(coords)
            self.axisym_loss = AxisymmetryBCLoss(coords)

        # Wall distance feature
        self.wall_computer = WallDistanceComputer(coords)
        wall_dist = self.wall_computer.get_wall_distance()
        self.register_buffer('wall_distance', wall_dist)

    def get_wall_distance_feature(self) -> torch.Tensor:
        """Return wall distance as additional input feature."""
        return self.wall_distance

    def forward(
        self,
        pred: torch.Tensor,  # (batch, n_points, 3) - [u_x, u_r, p]
        target: torch.Tensor,  # (batch, n_points, 3)
    ) -> dict:
        """Compute all losses."""
        losses = {}

        # Data loss
        data_loss = ((pred - target)**2).mean()
        losses['data_loss'] = data_loss

        # Continuity loss
        velocity = pred[..., :2]
        div_loss = self.div_loss(velocity)
        losses['div_loss'] = div_loss

        # Momentum loss
        if self.use_momentum:
            pressure = pred[..., 2]
            momentum_loss = self.momentum_loss(velocity, pressure)
            losses['momentum_loss'] = momentum_loss

        # BC losses
        if self.use_bc:
            noslip_loss = self.noslip_loss(velocity)
            axisym_loss = self.axisym_loss(velocity)
            losses['noslip_loss'] = noslip_loss
            losses['axisym_loss'] = axisym_loss

        # Total loss
        total = self.lambda_data * data_loss + self.lambda_div * div_loss
        if self.use_momentum:
            total = total + self.lambda_momentum * momentum_loss
        if self.use_bc:
            total = total + self.lambda_bc * noslip_loss + self.lambda_axisym * axisym_loss

        losses['total_loss'] = total

        return losses
