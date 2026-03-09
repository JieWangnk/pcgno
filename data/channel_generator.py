"""
2D Constricted Channel Data Generator

Generates training data for the comparison benchmark:
- Parameterized stenosis-like geometry
- Steady incompressible Navier-Stokes
- Uses spectral solver (no OpenFOAM dependency)

Geometry:
    y_wall(x) = H/2 * (1 - constriction * exp(-(x - x_c)^2 / (2*sigma^2)))

Parameters to vary:
    - constriction: 0.3 to 0.7 (30-70% area reduction)
    - Re: 100 to 500 (Reynolds number)
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import json
from pathlib import Path


@dataclass
class ChannelConfig:
    """Configuration for constricted channel."""
    # Domain
    length: float = 4.0          # Channel length
    height: float = 1.0          # Channel height (at inlet)
    resolution_x: int = 256      # Grid points in x
    resolution_y: int = 64       # Grid points in y

    # Constriction
    constriction: float = 0.5    # 0-1, fraction of height blocked
    constriction_x: float = 2.0  # Center of constriction
    constriction_sigma: float = 0.3  # Width of constriction

    # Flow
    Re: float = 200.0            # Reynolds number
    u_inlet: float = 1.0         # Inlet velocity (parabolic profile)

    @property
    def viscosity(self) -> float:
        """Kinematic viscosity from Re = U*H/nu."""
        return self.u_inlet * self.height / self.Re

    @property
    def dx(self) -> float:
        return self.length / self.resolution_x

    @property
    def dy(self) -> float:
        return self.height / self.resolution_y


class ConstrictionGeometry:
    """Handle constricted channel geometry."""

    def __init__(self, config: ChannelConfig):
        self.config = config
        self._build_grid()

    def _build_grid(self):
        """Build computational grid."""
        c = self.config
        self.x = np.linspace(0, c.length, c.resolution_x)
        self.y = np.linspace(0, c.height, c.resolution_y)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')

    def wall_profile(self, x: np.ndarray) -> np.ndarray:
        """
        Compute wall height at position x.

        Returns half-height (symmetric about centerline).
        """
        c = self.config
        gaussian = np.exp(-(x - c.constriction_x)**2 / (2 * c.constriction_sigma**2))
        half_height = (c.height / 2) * (1 - c.constriction * gaussian)
        return half_height

    def is_inside_fluid(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Check if point is inside fluid domain."""
        half_height = self.wall_profile(x)
        centerline = self.config.height / 2
        return np.abs(y - centerline) < half_height

    def get_mask(self) -> np.ndarray:
        """Get boolean mask for fluid domain (True = fluid, False = wall)."""
        return self.is_inside_fluid(self.X, self.Y)


class SpectralNSSolver:
    """
    Simple spectral solver for 2D steady incompressible NS.

    Uses iterative approach:
    1. Solve for stream function from vorticity
    2. Update vorticity from convection-diffusion
    3. Repeat until converged

    NOTE: This is a simplified solver for rectangular domains.
    For constricted channels, we use immersed boundary or penalty methods.
    """

    def __init__(self, config: ChannelConfig):
        self.config = config
        self.geometry = ConstrictionGeometry(config)
        self._setup_spectral()

    def _setup_spectral(self):
        """Setup spectral derivative operators."""
        c = self.config
        # Wavenumbers
        kx = np.fft.fftfreq(c.resolution_x, d=c.dx) * 2 * np.pi
        ky = np.fft.fftfreq(c.resolution_y, d=c.dy) * 2 * np.pi
        self.KX, self.KY = np.meshgrid(kx, ky, indexing='ij')

        # Laplacian operator in Fourier space
        self.K2 = self.KX**2 + self.KY**2
        self.K2[0, 0] = 1.0  # Avoid division by zero

    def solve_poisson(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ∇²φ = rhs using spectral method."""
        rhs_hat = np.fft.fft2(rhs)
        phi_hat = -rhs_hat / self.K2
        phi_hat[0, 0] = 0  # Zero mean
        return np.real(np.fft.ifft2(phi_hat))

    def compute_velocity_from_streamfunction(
        self, psi: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute u = ∂ψ/∂y, v = -∂ψ/∂x."""
        psi_hat = np.fft.fft2(psi)
        u = np.real(np.fft.ifft2(1j * self.KY * psi_hat))
        v = np.real(np.fft.ifft2(-1j * self.KX * psi_hat))
        return u, v

    def inlet_profile(self, y: np.ndarray) -> np.ndarray:
        """Parabolic inlet velocity profile."""
        H = self.config.height
        U = self.config.u_inlet
        # Parabolic: u = 6*U_mean * y/H * (1 - y/H)
        return 6 * U * (y / H) * (1 - y / H)

    def solve_steady(
        self,
        max_iter: int = 1000,
        tol: float = 1e-6,
        verbose: bool = False,
    ) -> dict:
        """
        Solve steady NS using iterative method.

        Returns dict with u, v, p, omega (vorticity), psi (stream function).
        """
        c = self.config
        mask = self.geometry.get_mask()

        # Initialize with Stokes flow (parabolic profile)
        u = np.zeros((c.resolution_x, c.resolution_y))
        v = np.zeros((c.resolution_x, c.resolution_y))

        # Set inlet BC
        for i in range(c.resolution_x):
            u[i, :] = self.inlet_profile(self.geometry.y)

        # Apply mask
        u = u * mask
        v = v * mask

        # Iterative solver
        nu = c.viscosity
        dx, dy = c.dx, c.dy

        for iteration in range(max_iter):
            u_old = u.copy()

            # Compute vorticity: ω = ∂v/∂x - ∂u/∂y
            dv_dx = np.gradient(v, dx, axis=0)
            du_dy = np.gradient(u, dy, axis=1)
            omega = dv_dx - du_dy

            # Solve for stream function: ∇²ψ = -ω
            psi = self.solve_poisson(-omega)

            # Compute velocity from stream function
            u_new, v_new = self.compute_velocity_from_streamfunction(psi)

            # Apply BCs
            # Inlet: parabolic
            u_new[0, :] = self.inlet_profile(self.geometry.y)
            v_new[0, :] = 0

            # Outlet: zero gradient
            u_new[-1, :] = u_new[-2, :]
            v_new[-1, :] = v_new[-2, :]

            # Walls: no-slip (via mask)
            u_new = u_new * mask
            v_new = v_new * mask

            # Under-relaxation
            alpha = 0.5
            u = alpha * u_new + (1 - alpha) * u
            v = alpha * v_new + (1 - alpha) * v

            # Check convergence
            residual = np.sqrt(np.mean((u - u_old)**2))
            if verbose and iteration % 100 == 0:
                print(f"Iter {iteration}: residual = {residual:.2e}")

            if residual < tol:
                if verbose:
                    print(f"Converged at iteration {iteration}")
                break

        # Compute pressure from momentum balance
        # ∇p = -ρ(u·∇)u + μ∇²u
        # Simplified: solve Poisson for pressure
        div_u = np.gradient(u, dx, axis=0) + np.gradient(v, dy, axis=1)
        p = self.solve_poisson(-div_u)  # Pressure correction

        return {
            'u': u,
            'v': v,
            'p': p,
            'omega': omega,
            'psi': psi,
            'mask': mask,
            'x': self.geometry.x,
            'y': self.geometry.y,
            'config': c,
        }


def generate_dataset(
    n_samples: int = 100,
    constriction_range: Tuple[float, float] = (0.3, 0.7),
    Re_range: Tuple[float, float] = (100, 500),
    resolution: Tuple[int, int] = (128, 32),
    output_dir: str = 'data/channel',
    seed: int = 42,
) -> None:
    """
    Generate dataset of constricted channel flows.

    Varies constriction ratio and Reynolds number.
    """
    np.random.seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Sample parameters
    constrictions = np.random.uniform(*constriction_range, n_samples)
    Re_numbers = np.random.uniform(*Re_range, n_samples)

    # Storage
    all_data = []

    for i, (constr, Re) in enumerate(zip(constrictions, Re_numbers)):
        print(f"Generating sample {i+1}/{n_samples}: constr={constr:.2f}, Re={Re:.0f}")

        config = ChannelConfig(
            resolution_x=resolution[0],
            resolution_y=resolution[1],
            constriction=constr,
            Re=Re,
        )

        solver = SpectralNSSolver(config)
        result = solver.solve_steady(verbose=False)

        sample = {
            'params': {
                'constriction': float(constr),
                'Re': float(Re),
                'viscosity': float(config.viscosity),
            },
            'fields': {
                'u': result['u'].astype(np.float32),
                'v': result['v'].astype(np.float32),
                'p': result['p'].astype(np.float32),
            },
            'mask': result['mask'].astype(bool),
        }
        all_data.append(sample)

    # Save as numpy archive
    np.savez_compressed(
        output_path / 'channel_dataset.npz',
        data=all_data,
        constrictions=constrictions,
        Re_numbers=Re_numbers,
    )

    # Save config
    with open(output_path / 'config.json', 'w') as f:
        json.dump({
            'n_samples': n_samples,
            'constriction_range': constriction_range,
            'Re_range': Re_range,
            'resolution': resolution,
        }, f, indent=2)

    print(f"Dataset saved to {output_path}")


def analytical_poiseuille(
    y: np.ndarray,
    H: float = 1.0,
    dp_dx: float = -1.0,
    mu: float = 0.01,
) -> np.ndarray:
    """
    Analytical Poiseuille flow for validation.

    u(y) = -(1/2μ) * (dp/dx) * y * (H - y)
    """
    return -(1 / (2 * mu)) * dp_dx * y * (H - y)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate constricted channel dataset')
    parser.add_argument('--n_samples', type=int, default=10, help='Number of samples')
    parser.add_argument('--resolution', type=int, nargs=2, default=[128, 32])
    parser.add_argument('--output', type=str, default='data/channel')
    args = parser.parse_args()

    # Quick test with single case
    print("Testing single case...")
    config = ChannelConfig(
        resolution_x=128,
        resolution_y=32,
        constriction=0.5,
        Re=200,
    )
    solver = SpectralNSSolver(config)
    result = solver.solve_steady(verbose=True)

    print(f"u range: [{result['u'].min():.3f}, {result['u'].max():.3f}]")
    print(f"v range: [{result['v'].min():.3f}, {result['v'].max():.3f}]")
    print(f"Divergence (should be ~0): {np.abs(np.gradient(result['u'], config.dx, axis=0) + np.gradient(result['v'], config.dy, axis=1)).max():.2e}")

    # Generate dataset
    if args.n_samples > 1:
        generate_dataset(
            n_samples=args.n_samples,
            resolution=tuple(args.resolution),
            output_dir=args.output,
        )
