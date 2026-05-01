"""
Helmholtz projection layer for enforcing divergence-free velocity fields.

This is the core contribution: ~20 lines that provably enforce div(u) = 0.
"""

import torch
import torch.nn as nn
import torch.fft as fft


class HelmholtzProjection(nn.Module):
    """
    Projects velocity field onto divergence-free subspace via Helmholtz decomposition.

    Given u_pred, solves: ∇²φ = ∇·u_pred
    Returns: u_corrected = u_pred - ∇φ

    By construction, ∇·u_corrected = 0 (machine precision).

    Supports non-square grids (H != W).
    """

    def __init__(self, resolution: int = None, resolution_hw: tuple = None, domain_size: float = 1.0):
        super().__init__()
        self.domain_size = domain_size

        # Support both square (resolution) and non-square (resolution_hw) grids
        if resolution_hw is not None:
            H, W = resolution_hw
        elif resolution is not None:
            H, W = resolution, resolution
        else:
            # Lazy initialization - will compute on first forward pass
            self.lazy_init = True
            return

        self.lazy_init = False
        self._init_wavenumbers(H, W)

    def _init_wavenumbers(self, H: int, W: int):
        """Initialize wavenumber grids."""
        kx = torch.fft.fftfreq(H, d=self.domain_size/H) * 2 * torch.pi
        ky = torch.fft.fftfreq(W, d=self.domain_size/W) * 2 * torch.pi
        KX, KY = torch.meshgrid(kx, ky, indexing='ij')

        # Laplacian in Fourier space: -|k|^2
        k_sq = KX**2 + KY**2
        k_sq[0, 0] = 1.0  # Avoid division by zero

        # Nyquist mask: zero out Nyquist frequencies to maintain Hermitian symmetry
        # This is required because 1j*k*f_hat breaks Hermitian symmetry at Nyquist
        nyquist_mask = torch.ones(H, W, dtype=torch.bool)
        nyquist_mask[H//2, :] = False  # Nyquist in x
        nyquist_mask[:, W//2] = False  # Nyquist in y

        self.register_buffer('kx', KX)
        self.register_buffer('ky', KY)
        self.register_buffer('k_sq', k_sq)
        self.register_buffer('nyquist_mask', nyquist_mask)

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Project velocity field onto divergence-free subspace.

        Args:
            velocity: (batch, 2, H, W) - velocity components [u, v]

        Returns:
            velocity_corrected: (batch, 2, H, W) - divergence-free velocity
        """
        u, v = velocity[:, 0], velocity[:, 1]
        H, W = u.shape[-2], u.shape[-1]

        # Lazy initialization on first call
        if getattr(self, 'lazy_init', False) or not hasattr(self, 'kx') or self.kx.shape != (H, W):
            self._init_wavenumbers(H, W)
            # Move buffers to correct device
            self.kx = self.kx.to(u.device)
            self.ky = self.ky.to(u.device)
            self.k_sq = self.k_sq.to(u.device)
            self.nyquist_mask = self.nyquist_mask.to(u.device)
            self.lazy_init = False

        # Step 1: Compute divergence in Fourier space
        u_hat = fft.fft2(u)
        v_hat = fft.fft2(v)
        div_hat = 1j * self.kx * u_hat + 1j * self.ky * v_hat

        # Zero out Nyquist modes to maintain Hermitian symmetry
        div_hat = div_hat * self.nyquist_mask

        # Step 2: Solve Poisson equation ∇²φ = div(u)
        phi_hat = -div_hat / self.k_sq
        phi_hat[..., 0, 0] = 0  # Zero mean (gauge condition)

        # Step 3: Compute gradient of φ (also masked)
        grad_phi_x_hat = (1j * self.kx * phi_hat) * self.nyquist_mask
        grad_phi_y_hat = (1j * self.ky * phi_hat) * self.nyquist_mask
        grad_phi_x = fft.ifft2(grad_phi_x_hat).real
        grad_phi_y = fft.ifft2(grad_phi_y_hat).real

        u_corrected = u - grad_phi_x
        v_corrected = v - grad_phi_y

        return torch.stack([u_corrected, v_corrected], dim=1)


class ProjectedFNO(nn.Module):
    """Wrapper that adds Helmholtz projection to any neural operator."""

    def __init__(self, base_model: nn.Module, resolution: int):
        super().__init__()
        self.base_model = base_model
        self.projection = HelmholtzProjection(resolution)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get prediction from base model
        pred = self.base_model(x)
        # Project onto divergence-free subspace
        return self.projection(pred)
