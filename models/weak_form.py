"""
Weak-form loss assembly for 2D incompressible Navier-Stokes.

The weak form integrates the PDE against test functions, reducing derivative
order through integration by parts. This makes conservation more natural
(but NOT automatic - depends on test space, quadrature, BCs).

Momentum: ∫ (∂u/∂t + u·∇u) · v dx + ν ∫ ∇u : ∇v dx - ∫ p ∇·v dx = ∫ f · v dx
Continuity: ∫ q ∇·u dx = 0

For steady-state, drop the time derivative term.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class WeakFormLoss(nn.Module):
    """
    Weak-form residual loss for 2D incompressible Navier-Stokes.

    Uses numerical quadrature on a structured grid with periodic or
    specified boundary conditions.
    """

    def __init__(
        self,
        resolution: int,
        domain_size: float = 1.0,
        viscosity: float = 0.01,
        quadrature: str = 'trapezoidal',
        test_function_type: str = 'random',
        n_test_modes: int = 8,
    ):
        super().__init__()
        self.resolution = resolution
        self.domain_size = domain_size
        self.viscosity = viscosity
        self.dx = domain_size / resolution
        self.test_function_type = test_function_type
        self.n_test_modes = n_test_modes

        # Quadrature weights (trapezoidal rule on uniform grid)
        # For interior: weight = dx^2, edges: dx^2/2, corners: dx^2/4
        # Simplified: use uniform weights for periodic domain
        self.register_buffer('quad_weight', torch.tensor(self.dx ** 2))

        # Precompute sinusoidal test functions if needed
        if test_function_type == 'sinusoidal':
            self._init_sinusoidal_test_functions(resolution, n_test_modes)

    def _init_sinusoidal_test_functions(self, resolution: int, n_modes: int):
        """Initialize fixed sinusoidal test function basis."""
        x = torch.linspace(0, 2*torch.pi, resolution)
        y = torch.linspace(0, 2*torch.pi, resolution)
        X, Y = torch.meshgrid(x, y, indexing='ij')

        # Create n_modes x n_modes Fourier basis functions
        test_funcs = []
        for i in range(1, n_modes + 1):
            for j in range(1, n_modes + 1):
                phi = torch.sin(i * X) * torch.sin(j * Y)
                test_funcs.append(phi)

        # Stack: (n_modes^2, H, W)
        test_basis = torch.stack(test_funcs, dim=0)
        self.register_buffer('test_basis', test_basis)

    def _get_test_functions(self, pred: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate test functions based on configured type."""
        batch_size = pred.shape[0]
        H, W = pred.shape[-2:]

        if self.test_function_type == 'galerkin':
            # Use solution as test function
            return pred[:, 0], pred[:, 1], pred[:, 2]

        elif self.test_function_type == 'random':
            # Random smooth test functions (detached from computation graph)
            device = pred.device
            # Generate random coefficients for low-frequency modes
            test_u = torch.randn(batch_size, H, W, device=device)
            test_v = torch.randn(batch_size, H, W, device=device)
            test_p = torch.randn(batch_size, H, W, device=device)
            # Smooth with low-pass filter (blur)
            kernel_size = max(3, H // 16)
            if kernel_size % 2 == 0:
                kernel_size += 1
            sigma = kernel_size / 3
            # Simple Gaussian smoothing via average pool
            test_u = torch.nn.functional.avg_pool2d(
                test_u.unsqueeze(1), kernel_size, stride=1, padding=kernel_size//2
            ).squeeze(1)
            test_v = torch.nn.functional.avg_pool2d(
                test_v.unsqueeze(1), kernel_size, stride=1, padding=kernel_size//2
            ).squeeze(1)
            test_p = torch.nn.functional.avg_pool2d(
                test_p.unsqueeze(1), kernel_size, stride=1, padding=kernel_size//2
            ).squeeze(1)
            return test_u.detach(), test_v.detach(), test_p.detach()

        elif self.test_function_type == 'sinusoidal':
            # Use precomputed sinusoidal basis (randomly weighted per sample)
            n_basis = self.test_basis.shape[0]
            device = pred.device
            # Random weights for each sample
            weights = torch.randn(batch_size, n_basis, device=device)
            weights = weights / (weights.abs().sum(dim=1, keepdim=True) + 1e-8)
            # Weighted sum: (batch, H, W)
            test_basis = self.test_basis.to(device)
            test_u = torch.einsum('bn,nhw->bhw', weights, test_basis)
            test_v = torch.einsum('bn,nhw->bhw', weights, test_basis)
            test_p = torch.einsum('bn,nhw->bhw', weights, test_basis)
            return test_u, test_v, test_p

        else:
            raise ValueError(f"Unknown test_function_type: {self.test_function_type}")

    def gradient(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute gradient using central differences with periodic BC."""
        df_dx = (torch.roll(f, -1, dims=-1) - torch.roll(f, 1, dims=-1)) / (2 * self.dx)
        df_dy = (torch.roll(f, -1, dims=-2) - torch.roll(f, 1, dims=-2)) / (2 * self.dx)
        return df_dx, df_dy

    def divergence(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute divergence ∇·(u,v)."""
        du_dx, _ = self.gradient(u)
        _, dv_dy = self.gradient(v)
        return du_dx + dv_dy

    def laplacian(self, f: torch.Tensor) -> torch.Tensor:
        """Compute Laplacian ∇²f using 5-point stencil."""
        lap = (
            torch.roll(f, -1, dims=-1) + torch.roll(f, 1, dims=-1) +
            torch.roll(f, -1, dims=-2) + torch.roll(f, 1, dims=-2) -
            4 * f
        ) / (self.dx ** 2)
        return lap

    def convection(
        self, u: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute convective term (u·∇)u."""
        du_dx, du_dy = self.gradient(u)
        dv_dx, dv_dy = self.gradient(v)

        conv_u = u * du_dx + v * du_dy
        conv_v = u * dv_dx + v * dv_dy
        return conv_u, conv_v

    def momentum_residual_strong(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        f_x: Optional[torch.Tensor] = None,
        f_y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Strong-form momentum residual (for comparison).

        R_u = (u·∇)u - ν∇²u + ∇p - f = 0
        """
        conv_u, conv_v = self.convection(u, v)
        lap_u = self.laplacian(u)
        lap_v = self.laplacian(v)
        dp_dx, dp_dy = self.gradient(p)

        f_x = f_x if f_x is not None else torch.zeros_like(u)
        f_y = f_y if f_y is not None else torch.zeros_like(v)

        res_u = conv_u - self.viscosity * lap_u + dp_dx - f_x
        res_v = conv_v - self.viscosity * lap_v + dp_dy - f_y

        return res_u, res_v

    def momentum_residual_weak(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        test_u: torch.Tensor,
        test_v: torch.Tensor,
        f_x: Optional[torch.Tensor] = None,
        f_y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Weak-form momentum residual.

        ∫ [(u·∇)u · v + ν ∇u : ∇v - p ∇·v - f · v] dx = 0

        Integration by parts moves one derivative from u to test function v.
        """
        # Convection term: ∫ (u·∇)u · v dx
        conv_u, conv_v = self.convection(u, v)
        conv_term = conv_u * test_u + conv_v * test_v

        # Diffusion term (integrated by parts): ∫ ν ∇u : ∇v dx
        du_dx, du_dy = self.gradient(u)
        dv_dx, dv_dy = self.gradient(v)
        dtest_u_dx, dtest_u_dy = self.gradient(test_u)
        dtest_v_dx, dtest_v_dy = self.gradient(test_v)

        diff_term = self.viscosity * (
            du_dx * dtest_u_dx + du_dy * dtest_u_dy +
            dv_dx * dtest_v_dx + dv_dy * dtest_v_dy
        )

        # Pressure term: -∫ p ∇·v dx
        div_test = self.divergence(test_u, test_v)
        pressure_term = -p * div_test

        # Source term: -∫ f · v dx
        f_x = f_x if f_x is not None else torch.zeros_like(u)
        f_y = f_y if f_y is not None else torch.zeros_like(v)
        source_term = -(f_x * test_u + f_y * test_v)

        # Integrate (sum with quadrature weights)
        integrand = conv_term + diff_term + pressure_term + source_term
        integral = (integrand * self.quad_weight).sum(dim=(-2, -1))

        return integral

    def continuity_residual_weak(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        test_p: torch.Tensor,
    ) -> torch.Tensor:
        """
        Weak-form continuity residual.

        ∫ q ∇·u dx = 0
        """
        div_u = self.divergence(u, v)
        integrand = test_p * div_u
        integral = (integrand * self.quad_weight).sum(dim=(-2, -1))
        return integral

    def forward(
        self,
        pred: torch.Tensor,
        test_functions: Optional[torch.Tensor] = None,
        forcing: Optional[torch.Tensor] = None,
        loss_type: str = 'weak',
    ) -> dict:
        """
        Compute physics loss.

        Args:
            pred: (batch, 3, H, W) - predicted [u, v, p]
            test_functions: (batch, 3, H, W) - test functions [v_u, v_v, q]
                           If None, uses pred as test functions (Galerkin)
            forcing: (batch, 2, H, W) - forcing [f_x, f_y]
            loss_type: 'weak' or 'strong'

        Returns:
            dict with momentum_loss, continuity_loss, total_loss
        """
        u, v, p = pred[:, 0], pred[:, 1], pred[:, 2]

        f_x = forcing[:, 0] if forcing is not None else None
        f_y = forcing[:, 1] if forcing is not None else None

        if loss_type == 'strong':
            # Strong-form: pointwise residual squared
            res_u, res_v = self.momentum_residual_strong(u, v, p, f_x, f_y)
            div_u = self.divergence(u, v)

            momentum_loss = (res_u ** 2 + res_v ** 2).mean()
            continuity_loss = (div_u ** 2).mean()

        else:
            # Weak-form: integral residual
            if test_functions is None:
                # Use configured test function generator
                test_u, test_v, test_p = self._get_test_functions(pred)
            else:
                test_u = test_functions[:, 0]
                test_v = test_functions[:, 1]
                test_p = test_functions[:, 2]

            mom_res = self.momentum_residual_weak(
                u, v, p, test_u, test_v, f_x, f_y
            )
            cont_res = self.continuity_residual_weak(u, v, test_p)

            momentum_loss = (mom_res ** 2).mean()
            continuity_loss = (cont_res ** 2).mean()

        total_loss = momentum_loss + continuity_loss

        return {
            'momentum_loss': momentum_loss,
            'continuity_loss': continuity_loss,
            'total_loss': total_loss,
        }


class CombinedLoss(nn.Module):
    """
    Combined data + physics loss for neural operator training.

    L = λ_data * L_data + λ_physics * L_physics
    """

    def __init__(
        self,
        resolution: int,
        domain_size: float = 1.0,
        viscosity: float = 0.01,
        lambda_data: float = 1.0,
        lambda_physics: float = 0.1,
        physics_loss_type: str = 'weak',
    ):
        super().__init__()
        self.lambda_data = lambda_data
        self.lambda_physics = lambda_physics
        self.physics_loss_type = physics_loss_type

        self.physics_loss = WeakFormLoss(resolution, domain_size, viscosity)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute combined loss.

        Args:
            pred: (batch, 3, H, W) - predicted [u, v, p]
            target: (batch, 3, H, W) - ground truth [u, v, p]
            forcing: (batch, 2, H, W) - forcing [f_x, f_y]
        """
        # Data loss (L2)
        data_loss = ((pred - target) ** 2).mean()

        # Physics loss
        physics = self.physics_loss(
            pred, forcing=forcing, loss_type=self.physics_loss_type
        )

        total = (
            self.lambda_data * data_loss +
            self.lambda_physics * physics['total_loss']
        )

        return {
            'data_loss': data_loss,
            'momentum_loss': physics['momentum_loss'],
            'continuity_loss': physics['continuity_loss'],
            'physics_loss': physics['total_loss'],
            'total_loss': total,
        }


# Quick test
if __name__ == '__main__':
    resolution = 64
    batch_size = 4

    # Random fields for testing
    pred = torch.randn(batch_size, 3, resolution, resolution)
    target = torch.randn(batch_size, 3, resolution, resolution)

    # Test weak-form loss
    weak_loss = WeakFormLoss(resolution)
    result = weak_loss(pred, loss_type='weak')
    print(f"Weak-form momentum loss: {result['momentum_loss']:.4e}")
    print(f"Weak-form continuity loss: {result['continuity_loss']:.4e}")

    # Test strong-form loss
    result = weak_loss(pred, loss_type='strong')
    print(f"Strong-form momentum loss: {result['momentum_loss']:.4e}")
    print(f"Strong-form continuity loss: {result['continuity_loss']:.4e}")

    # Test combined loss
    combined = CombinedLoss(resolution)
    result = combined(pred, target)
    print(f"Combined total loss: {result['total_loss']:.4e}")
