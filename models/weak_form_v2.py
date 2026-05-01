"""
Proper weak-form loss for 2D incompressible flow.

Key difference from v1: Uses LOCAL patch-based test functions instead of
global Galerkin approach. This gives proper integral balance enforcement.

Weak continuity on patch K with constant test function q=1:
    ∫_K ∇·u dx = ∫_∂K u·n ds ≈ 0

This measures net mass flux through patch boundaries - a true conservation check.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class LocalWeakFormLoss(nn.Module):
    """
    Local weak-form loss using patch-based integration.

    Divides domain into n_patches x n_patches cells and computes
    integral balance on each cell using constant test functions.
    """

    def __init__(
        self,
        resolution_hw: Tuple[int, int],
        n_patches: Tuple[int, int] = (8, 4),  # patches in (x, y)
        domain_size: Tuple[float, float] = (4.0, 1.0),  # physical size (Lx, Ly)
        viscosity: float = 0.01,
    ):
        super().__init__()
        H, W = resolution_hw
        self.H, self.W = H, W
        self.n_patches_x, self.n_patches_y = n_patches
        self.Lx, self.Ly = domain_size
        self.viscosity = viscosity

        # Grid spacing
        self.dx = self.Lx / H
        self.dy = self.Ly / W

        # Patch sizes (in grid points)
        self.patch_h = H // self.n_patches_x
        self.patch_w = W // self.n_patches_y

        # Patch physical sizes
        self.patch_Lx = self.Lx / self.n_patches_x
        self.patch_Ly = self.Ly / self.n_patches_y

    def _extract_patches(self, field: torch.Tensor) -> torch.Tensor:
        """
        Reshape field into patches.

        Args:
            field: (batch, H, W)

        Returns:
            patches: (batch, n_patches_x, n_patches_y, patch_h, patch_w)
        """
        B = field.shape[0]
        # Reshape: (B, H, W) -> (B, n_patches_x, patch_h, n_patches_y, patch_w)
        patches = field.view(
            B, self.n_patches_x, self.patch_h, self.n_patches_y, self.patch_w
        )
        # Permute: -> (B, n_patches_x, n_patches_y, patch_h, patch_w)
        patches = patches.permute(0, 1, 3, 2, 4)
        return patches

    def continuity_weak_local(
        self,
        u: torch.Tensor,
        v: torch.Tensor
    ) -> torch.Tensor:
        """
        Local weak-form continuity residual.

        For each patch K with constant test function q=1:
        R_K = ∫_K ∇·u dx = ∮_∂K u·n ds

        Using divergence theorem, this equals net flux through boundaries.
        We approximate using finite differences at patch boundaries.

        Args:
            u: (batch, H, W) - x-velocity
            v: (batch, H, W) - y-velocity

        Returns:
            residuals: (batch, n_patches_x, n_patches_y) - one residual per patch
        """
        # Extract patches
        u_patches = self._extract_patches(u)  # (B, npx, npy, ph, pw)
        v_patches = self._extract_patches(v)

        B = u.shape[0]

        # Compute net flux through each patch boundary
        # Right boundary (x = x_max): integrate u along right edge
        # Left boundary (x = x_min): integrate -u along left edge
        # Top boundary (y = y_max): integrate v along top edge
        # Bottom boundary (y = y_min): integrate -v along bottom edge

        # Flux through right edge: ∫ u(x_max, y) dy
        flux_right = u_patches[:, :, :, -1, :].sum(dim=-1) * self.dy  # (B, npx, npy)

        # Flux through left edge: -∫ u(x_min, y) dy
        flux_left = -u_patches[:, :, :, 0, :].sum(dim=-1) * self.dy

        # Flux through top edge: ∫ v(x, y_max) dx
        flux_top = v_patches[:, :, :, :, -1].sum(dim=-1) * self.dx  # (B, npx, npy)

        # Flux through bottom edge: -∫ v(x, y_min) dx
        flux_bottom = -v_patches[:, :, :, :, 0].sum(dim=-1) * self.dx

        # Net flux = divergence integral over patch
        net_flux = flux_right + flux_left + flux_top + flux_bottom

        return net_flux  # (B, npx, npy)

    def continuity_strong_local(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """
        Strong-form continuity: pointwise divergence averaged over patches.

        For comparison with weak form.
        """
        # Compute divergence using central differences
        du_dx = (torch.roll(u, -1, dims=-2) - torch.roll(u, 1, dims=-2)) / (2 * self.dx)
        dv_dy = (torch.roll(v, -1, dims=-1) - torch.roll(v, 1, dims=-1)) / (2 * self.dy)
        div = du_dx + dv_dy

        # Average divergence over each patch
        div_patches = self._extract_patches(div)
        div_mean = div_patches.mean(dim=(-2, -1))  # (B, npx, npy)

        return div_mean

    def forward(
        self,
        pred: torch.Tensor,
        loss_type: str = 'weak',
        return_patches: bool = False,
    ) -> dict:
        """
        Compute local weak/strong form continuity loss.

        Args:
            pred: (batch, 3, H, W) - predicted [u, v, p]
            loss_type: 'weak' or 'strong'
            return_patches: if True, return per-patch residuals

        Returns:
            dict with continuity_loss and optionally patch_residuals
        """
        u, v = pred[:, 0], pred[:, 1]

        if loss_type == 'weak':
            residuals = self.continuity_weak_local(u, v)
        else:
            residuals = self.continuity_strong_local(u, v)

        # Loss = mean squared residual
        loss = (residuals ** 2).mean()

        result = {'continuity_loss': loss, 'total_loss': loss}
        if return_patches:
            result['patch_residuals'] = residuals

        return result


class WeakVsStrongComparison(nn.Module):
    """
    Combined loss for comparing weak vs strong form training.

    Methods:
    1. data_only: L = L_data
    2. data + strong: L = L_data + λ * L_strong
    3. data + weak: L = L_data + λ * L_weak
    """

    def __init__(
        self,
        resolution_hw: Tuple[int, int],
        n_patches: Tuple[int, int] = (8, 4),
        domain_size: Tuple[float, float] = (4.0, 1.0),
        lambda_physics: float = 0.01,
    ):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.physics_loss = LocalWeakFormLoss(
            resolution_hw=resolution_hw,
            n_patches=n_patches,
            domain_size=domain_size,
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        loss_type: str = 'data_only',
    ) -> dict:
        """
        Compute combined loss.

        Args:
            pred: (batch, 3, H, W)
            target: (batch, 3, H, W)
            loss_type: 'data_only', 'strong', or 'weak'
        """
        # Data loss
        data_loss = F.mse_loss(pred, target)

        if loss_type == 'data_only':
            return {
                'data_loss': data_loss,
                'physics_loss': torch.tensor(0.0),
                'total_loss': data_loss,
            }

        # Physics loss
        physics = self.physics_loss(pred, loss_type=loss_type)

        total = data_loss + self.lambda_physics * physics['continuity_loss']

        return {
            'data_loss': data_loss,
            'physics_loss': physics['continuity_loss'],
            'total_loss': total,
        }


if __name__ == '__main__':
    # Test the local weak form
    H, W = 128, 32
    batch_size = 4

    # Random velocity field
    pred = torch.randn(batch_size, 3, H, W)

    # Create loss
    loss_fn = LocalWeakFormLoss(
        resolution_hw=(H, W),
        n_patches=(16, 4),
        domain_size=(4.0, 1.0),
    )

    # Test weak form
    result_weak = loss_fn(pred, loss_type='weak', return_patches=True)
    print(f"Weak-form continuity loss: {result_weak['continuity_loss']:.4e}")
    print(f"Patch residuals shape: {result_weak['patch_residuals'].shape}")
    print(f"Patch residuals RMS: {result_weak['patch_residuals'].pow(2).mean().sqrt():.4e}")

    # Test strong form
    result_strong = loss_fn(pred, loss_type='strong', return_patches=True)
    print(f"\nStrong-form continuity loss: {result_strong['continuity_loss']:.4e}")
    print(f"Patch residuals RMS: {result_strong['patch_residuals'].pow(2).mean().sqrt():.4e}")

    # Test with divergence-free field
    from helmholtz import HelmholtzProjection
    proj = HelmholtzProjection(resolution_hw=(H, W))
    pred_divfree = torch.cat([proj(pred[:, :2]), pred[:, 2:3]], dim=1)

    result_weak_divfree = loss_fn(pred_divfree, loss_type='weak')
    result_strong_divfree = loss_fn(pred_divfree, loss_type='strong')

    print(f"\nDivergence-free field:")
    print(f"  Weak-form loss: {result_weak_divfree['continuity_loss']:.4e}")
    print(f"  Strong-form loss: {result_strong_divfree['continuity_loss']:.4e}")
