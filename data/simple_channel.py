"""
Simple analytical channel flow dataset.

Uses Poiseuille flow with smooth constriction perturbation.
No iterative solver needed - fully analytical for fast, reliable data generation.
"""

import numpy as np
from pathlib import Path
import json


def poiseuille_velocity(y: np.ndarray, H: float, U_max: float = 1.5) -> np.ndarray:
    """
    Parabolic Poiseuille velocity profile.

    u(y) = U_max * 4 * y/H * (1 - y/H)

    Max velocity at centerline y = H/2.
    """
    return U_max * 4 * (y / H) * (1 - y / H)


def constriction_factor(x: np.ndarray, x_c: float, sigma: float, strength: float) -> np.ndarray:
    """
    Gaussian constriction factor: 1 at inlet/outlet, reduced at constriction.

    f(x) = 1 - strength * exp(-(x - x_c)^2 / (2 * sigma^2))
    """
    return 1 - strength * np.exp(-(x - x_c)**2 / (2 * sigma**2))


def helmholtz_project_numpy(u: np.ndarray, v: np.ndarray, domain_size: tuple = (1.0, 1.0)) -> tuple:
    """
    Project velocity field onto divergence-free subspace using spectral Helmholtz decomposition.

    Solves: nabla^2 phi = div(u), then returns u - grad(phi)
    """
    H, W = u.shape
    Lx, Ly = domain_size

    # Wavenumbers
    kx = np.fft.fftfreq(H, d=Lx/H) * 2 * np.pi
    ky = np.fft.fftfreq(W, d=Ly/W) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # Laplacian in Fourier space
    k_sq = KX**2 + KY**2
    k_sq[0, 0] = 1.0  # Avoid division by zero

    # Nyquist mask for Hermitian symmetry
    nyquist_mask = np.ones((H, W), dtype=bool)
    nyquist_mask[H//2, :] = False
    nyquist_mask[:, W//2] = False

    # Compute divergence in Fourier space
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    div_hat = 1j * KX * u_hat + 1j * KY * v_hat
    div_hat = div_hat * nyquist_mask

    # Solve Poisson equation
    phi_hat = -div_hat / k_sq
    phi_hat[0, 0] = 0  # Zero mean

    # Compute gradient of phi
    grad_phi_x_hat = (1j * KX * phi_hat) * nyquist_mask
    grad_phi_y_hat = (1j * KY * phi_hat) * nyquist_mask
    grad_phi_x = np.fft.ifft2(grad_phi_x_hat).real
    grad_phi_y = np.fft.ifft2(grad_phi_y_hat).real

    return u - grad_phi_x, v - grad_phi_y


def generate_sample(
    constriction: float,
    Re: float,
    resolution: tuple = (128, 32),
    length: float = 4.0,
    height: float = 1.0,
    project_divfree: bool = True,
) -> dict:
    """
    Generate a single analytical channel flow sample.

    The velocity field is:
    u(x, y) = f(x) * u_poiseuille(y * f(x))  # Scaled Poiseuille
    v(x, y) ≈ small correction for continuity

    Args:
        project_divfree: If True, apply Helmholtz projection to ensure div(u)=0
    """
    Nx, Ny = resolution

    x = np.linspace(0, length, Nx)
    y = np.linspace(0, height, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Constriction parameters
    x_c = length / 2  # Center of domain
    sigma = length / 8  # Width of constriction

    # Local height factor (1 = full height, 1-constriction = minimum)
    f = constriction_factor(X, x_c, sigma, constriction)

    # Scaled y-coordinate (maps physical y to equivalent position in narrowed channel)
    # At constriction, the effective channel is narrower
    y_eff = (Y - height/2) / f + height/2  # Scale around centerline
    y_eff = np.clip(y_eff, 0, height)

    # Velocity magnitude scales with Re (higher Re = higher velocity)
    U_max = 1.0 + 0.5 * (Re - 100) / 400  # Scale from 1.0 to 1.5

    # Poiseuille profile with local height scaling
    u = poiseuille_velocity(y_eff, height, U_max) * f

    # Approximate v from continuity: ∂u/∂x + ∂v/∂y = 0
    # v = -∫(∂u/∂x)dy (integrated from bottom wall)
    du_dx = np.gradient(u, x[1] - x[0], axis=0)
    v = -np.cumsum(du_dx, axis=1) * (y[1] - y[0])

    # Pressure: decreases along channel, increases at constriction
    # Approximate pressure drop from Bernoulli-like argument
    p_inlet = 1.0
    p_drop_per_length = 0.1 * U_max  # Viscous pressure drop
    p = p_inlet - p_drop_per_length * X / length

    # Additional pressure from velocity change at constriction
    u_center = u[:, Ny//2]
    p_dynamic = -0.5 * (u_center**2 - u_center.mean()**2)
    p = p + p_dynamic[:, np.newaxis] * np.ones((1, Ny))

    # Normalize to reasonable ranges
    u = u / U_max  # u in [0, 1]
    v = v / (U_max * 0.1)  # v much smaller than u
    p = (p - p.mean()) / (p.std() + 1e-8)  # Standardize pressure

    # Project onto divergence-free subspace if requested
    if project_divfree:
        u, v = helmholtz_project_numpy(u, v, domain_size=(length, height))

    # Create wall mask (inside channel = True)
    local_height = height * f
    centerline = height / 2
    mask = np.abs(Y - centerline) < local_height / 2

    return {
        'fields': {
            'u': u.astype(np.float32),
            'v': v.astype(np.float32),
            'p': p.astype(np.float32),
        },
        'params': {
            'constriction': float(constriction),
            'Re': float(Re),
        },
        'mask': mask.astype(bool),
    }


def generate_dataset(
    n_samples: int = 100,
    constriction_range: tuple = (0.2, 0.6),
    Re_range: tuple = (100, 500),
    resolution: tuple = (128, 32),
    output_dir: str = 'data/channel',
    seed: int = 42,
) -> None:
    """Generate dataset of analytical channel flows."""
    np.random.seed(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    constrictions = np.random.uniform(*constriction_range, n_samples)
    Re_numbers = np.random.uniform(*Re_range, n_samples)

    all_data = []
    for i, (constr, Re) in enumerate(zip(constrictions, Re_numbers)):
        if (i + 1) % 20 == 0:
            print(f"Generating sample {i+1}/{n_samples}")
        sample = generate_sample(constr, Re, resolution)
        all_data.append(sample)

    # Save
    np.savez_compressed(
        output_path / 'channel_dataset.npz',
        data=all_data,
        constrictions=constrictions,
        Re_numbers=Re_numbers,
    )

    with open(output_path / 'config.json', 'w') as f:
        json.dump({
            'n_samples': n_samples,
            'constriction_range': constriction_range,
            'Re_range': Re_range,
            'resolution': resolution,
            'method': 'analytical_approximation',
        }, f, indent=2)

    print(f"Dataset saved to {output_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--output', type=str, default='data/channel')
    args = parser.parse_args()

    generate_dataset(n_samples=args.n_samples, output_dir=args.output)
