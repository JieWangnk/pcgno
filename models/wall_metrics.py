"""
Wall-focused metrics for hemodynamic neural operators.

These metrics are application-relevant for CFD surrogate evaluation:
- Wall velocity norm (should be ~0 for no-slip)
- Wall shear stress (WSS) error
- Flow rate conservation across cuts
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple


class WallMetrics(nn.Module):
    """
    Compute wall-focused metrics on structured grids.

    Supports multiple boundary detection strategies:
    1. Row/column index (legacy, fragile)
    2. Mask-based (robust, geometry-independent)
    3. Coordinate-based (uses distance thresholds)
    """

    def __init__(
        self,
        resolution_hw: Tuple[int, int],
        wall_mask: Optional[torch.Tensor] = None,
        boundary_detection: str = 'mask',
        wall_threshold: float = 0.05,
    ):
        super().__init__()
        H, W = resolution_hw
        self.H = H
        self.W = W
        self.boundary_detection = boundary_detection

        if wall_mask is not None:
            self.register_buffer('wall_mask', wall_mask.bool())
        elif boundary_detection == 'top_row':
            # Legacy: assumes wall is top row
            mask = torch.zeros(H, W, dtype=torch.bool)
            mask[-1, :] = True
            self.register_buffer('wall_mask', mask)
        elif boundary_detection == 'top_bottom':
            # Top and bottom rows
            mask = torch.zeros(H, W, dtype=torch.bool)
            mask[0, :] = True
            mask[-1, :] = True
            self.register_buffer('wall_mask', mask)
        elif boundary_detection == 'all_edges':
            # All boundary edges
            mask = torch.zeros(H, W, dtype=torch.bool)
            mask[0, :] = True
            mask[-1, :] = True
            mask[:, 0] = True
            mask[:, -1] = True
            self.register_buffer('wall_mask', mask)
        else:
            # Default: no mask, will be computed from coordinates if needed
            self.register_buffer('wall_mask', torch.zeros(H, W, dtype=torch.bool))

    @staticmethod
    def from_coordinates(
        coords: torch.Tensor,
        resolution_hw: Tuple[int, int],
        wall_y_threshold: float = 0.02,
    ) -> 'WallMetrics':
        """
        Create WallMetrics from coordinate grid by detecting boundaries.

        Args:
            coords: (H, W, 2) coordinate grid or (2, H, W) in CHW format
            resolution_hw: (H, W) resolution
            wall_y_threshold: Distance from y_min/y_max to be considered wall

        Returns:
            WallMetrics instance with mask computed from coordinates
        """
        H, W = resolution_hw

        if coords.shape[0] == 2 and coords.shape[1:] == (H, W):
            # CHW format -> HW2
            y_coords = coords[1]  # y is second channel
        elif coords.shape == (H, W, 2):
            y_coords = coords[..., 1]
        else:
            raise ValueError(f"Unexpected coords shape: {coords.shape}")

        y_min, y_max = y_coords.min(), y_coords.max()
        y_range = y_max - y_min

        # Wall is where y is close to min or max
        wall_mask = (
            (y_coords - y_min < wall_y_threshold * y_range) |
            (y_max - y_coords < wall_y_threshold * y_range)
        )

        return WallMetrics(resolution_hw, wall_mask=wall_mask)

    def wall_velocity_norm(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Compute RMS velocity magnitude at wall points.

        For no-slip BC, this should be ~0.

        Args:
            velocity: (batch, 2, H, W) velocity field

        Returns:
            (batch,) RMS wall velocity
        """
        if not self.wall_mask.any():
            return torch.zeros(velocity.shape[0], device=velocity.device)

        u, v = velocity[:, 0], velocity[:, 1]
        vel_mag = torch.sqrt(u**2 + v**2)

        # Extract wall values: (batch, n_wall_points)
        wall_vel = vel_mag[:, self.wall_mask]

        return torch.sqrt((wall_vel**2).mean(dim=-1))

    def wall_velocity_error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Wall velocity prediction error.

        Args:
            pred: (batch, 2, H, W) predicted velocity
            target: (batch, 2, H, W) target velocity

        Returns:
            (batch,) relative L2 error at wall
        """
        if not self.wall_mask.any():
            return torch.zeros(pred.shape[0], device=pred.device)

        pred_wall = pred[:, :, self.wall_mask]  # (batch, 2, n_wall)
        target_wall = target[:, :, self.wall_mask]

        diff_norm = torch.sqrt(((pred_wall - target_wall)**2).sum(dim=(1, 2)))
        target_norm = torch.sqrt((target_wall**2).sum(dim=(1, 2))) + 1e-8

        return diff_norm / target_norm

    def wall_shear_stress(
        self,
        velocity: torch.Tensor,
        viscosity: float = 1.0,
        dx: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute wall shear stress magnitude.

        WSS = mu * |du/dn| at the wall, where n is wall-normal direction.
        Simplified: assumes wall is at y boundaries, so du/dy is the relevant gradient.

        Args:
            velocity: (batch, 2, H, W) velocity field
            viscosity: dynamic viscosity
            dx: grid spacing

        Returns:
            (batch, W) WSS along the wall (top row)
        """
        u = velocity[:, 0]  # (batch, H, W)

        # Gradient at top wall (one-sided difference into domain)
        # du/dy at y=H-1 ≈ (u[H-1] - u[H-2]) / dx
        du_dy_top = (u[:, -1, :] - u[:, -2, :]) / dx

        # WSS magnitude
        wss = viscosity * torch.abs(du_dy_top)

        return wss

    def wss_error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        viscosity: float = 1.0,
        dx: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute WSS prediction error.

        Args:
            pred: (batch, 2, H, W) predicted velocity
            target: (batch, 2, H, W) target velocity

        Returns:
            Dict with 'wss_l2' (relative L2) and 'wss_max' (max absolute error)
        """
        wss_pred = self.wall_shear_stress(pred, viscosity, dx)
        wss_target = self.wall_shear_stress(target, viscosity, dx)

        # Relative L2 error per sample
        diff_norm = torch.sqrt(((wss_pred - wss_target)**2).mean(dim=-1))
        target_norm = torch.sqrt((wss_target**2).mean(dim=-1)) + 1e-8
        rel_l2 = diff_norm / target_norm

        # Max absolute error
        max_err = torch.abs(wss_pred - wss_target).max(dim=-1).values

        return {
            'wss_l2': rel_l2,
            'wss_max': max_err,
        }


class PointCloudWallMetrics(nn.Module):
    """Wall metrics for unstructured point clouds."""

    def __init__(
        self,
        coords: torch.Tensor,
        wall_mask: torch.Tensor,
        centerline_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            coords: (num_points, 2) or (num_points, 3) coordinates
            wall_mask: (num_points,) boolean mask for wall points
            centerline_mask: (num_points,) boolean mask for centerline (axisymmetry)
        """
        super().__init__()
        self.register_buffer('coords', coords)
        self.register_buffer('wall_mask', wall_mask.bool())
        if centerline_mask is not None:
            self.register_buffer('centerline_mask', centerline_mask.bool())
        else:
            self.register_buffer('centerline_mask', torch.zeros_like(wall_mask, dtype=torch.bool))

        self.n_wall = wall_mask.sum().item()
        self.n_centerline = self.centerline_mask.sum().item() if centerline_mask is not None else 0

    @staticmethod
    def from_y_coordinate(
        coords: torch.Tensor,
        wall_y_threshold: float = 0.02,
        centerline_threshold: float = 0.02,
    ) -> 'PointCloudWallMetrics':
        """
        Create from coordinates using y-distance thresholds.

        Assumes:
        - Wall is at max(y)
        - Centerline is at min(y) (for axisymmetric flows)
        """
        y = coords[:, 1] if coords.shape[1] >= 2 else coords[:, 0]
        y_min, y_max = y.min(), y.max()
        y_range = y_max - y_min + 1e-8

        wall_mask = (y_max - y) / y_range < wall_y_threshold
        centerline_mask = (y - y_min) / y_range < centerline_threshold

        return PointCloudWallMetrics(coords, wall_mask, centerline_mask)

    def wall_velocity_norm(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        RMS velocity at wall points.

        Args:
            velocity: (batch, num_points, 2) or (batch, num_points, 3)

        Returns:
            (batch,) RMS wall velocity
        """
        if self.n_wall == 0:
            return torch.zeros(velocity.shape[0], device=velocity.device)

        wall_vel = velocity[:, self.wall_mask, :]  # (batch, n_wall, dim)
        vel_mag = torch.sqrt((wall_vel**2).sum(dim=-1))

        return torch.sqrt((vel_mag**2).mean(dim=-1))

    def centerline_radial_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        RMS radial velocity at centerline (should be ~0 for axisymmetric flows).

        Args:
            velocity: (batch, num_points, 2) - assumes [Ux, Uy] where Uy is radial

        Returns:
            (batch,) RMS radial velocity at centerline
        """
        if self.n_centerline == 0:
            return torch.zeros(velocity.shape[0], device=velocity.device)

        # Radial component is Uy (index 1)
        centerline_ur = velocity[:, self.centerline_mask, 1]

        return torch.sqrt((centerline_ur**2).mean(dim=-1))

    def compute_all(self, velocity: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute all wall metrics."""
        return {
            'wall_vel_rms': self.wall_velocity_norm(velocity),
            'centerline_ur': self.centerline_radial_velocity(velocity),
        }


def compute_flow_rate(
    velocity: torch.Tensor,
    mask: torch.Tensor,
    area_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute volumetric flow rate through a cross-section.

    Args:
        velocity: (batch, 2, H, W) velocity field
        mask: (H, W) boolean mask for cross-section points
        area_weights: (H, W) area weights for integration (default: uniform)

    Returns:
        (batch,) flow rate
    """
    u = velocity[:, 0]  # Axial velocity component

    if area_weights is None:
        area_weights = torch.ones_like(mask, dtype=velocity.dtype)

    # Integrate u over cross-section
    masked_u = u * mask.unsqueeze(0) * area_weights.unsqueeze(0)
    flow_rate = masked_u.sum(dim=(1, 2))

    return flow_rate


def flow_rate_conservation_error(
    velocity: torch.Tensor,
    inlet_mask: torch.Tensor,
    outlet_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Check flow rate conservation (inlet = outlet for incompressible flow).

    Args:
        velocity: (batch, 2, H, W)
        inlet_mask: (H, W) mask for inlet cross-section
        outlet_mask: (H, W) mask for outlet cross-section

    Returns:
        (batch,) relative flow rate error |Q_out - Q_in| / |Q_in|
    """
    Q_in = compute_flow_rate(velocity, inlet_mask)
    Q_out = compute_flow_rate(velocity, outlet_mask)

    rel_error = torch.abs(Q_out - Q_in) / (torch.abs(Q_in) + 1e-8)

    return rel_error
