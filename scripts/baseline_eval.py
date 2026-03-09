#!/usr/bin/env python3
"""
Evaluate baseline FNO and FNO+Helmholtz on 2D Navier-Stokes.

This script produces THE TABLE for the paper:
| Method | L2 error | Divergence violation | Inference time |
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.helmholtz import HelmholtzProjection
from models.metrics import relative_l2_error, divergence_violation


def vorticity_to_velocity(omega: torch.Tensor, domain_size: float = 1.0) -> torch.Tensor:
    """
    Convert vorticity to velocity using stream function.

    ω = ∂v/∂x - ∂u/∂y
    ∇²ψ = ω  (stream function)
    u = ∂ψ/∂y, v = -∂ψ/∂x

    Args:
        omega: (batch, H, W) - vorticity field

    Returns:
        velocity: (batch, 2, H, W) - [u, v] velocity components
    """
    resolution = omega.shape[-1]
    k = torch.fft.fftfreq(resolution, d=domain_size/resolution, device=omega.device) * 2 * torch.pi
    kx, ky = torch.meshgrid(k, k, indexing='ij')

    k_sq = kx**2 + ky**2
    k_sq[0, 0] = 1.0  # Avoid division by zero

    # Solve ∇²ψ = ω in Fourier space
    omega_hat = torch.fft.fft2(omega)
    psi_hat = -omega_hat / k_sq
    psi_hat[..., 0, 0] = 0  # Zero mean

    # u = ∂ψ/∂y, v = -∂ψ/∂x
    u = torch.fft.ifft2(1j * ky * psi_hat).real
    v = torch.fft.ifft2(-1j * kx * psi_hat).real

    return torch.stack([u, v], dim=1)


def evaluate_model(model, test_loader, device='cuda', use_projection=False, resolution=64):
    """
    Evaluate model on test set.

    Returns:
        dict with l2_error, divergence metrics, inference_time
    """
    model.eval()
    projection = HelmholtzProjection(resolution).to(device) if use_projection else None

    total_l2 = 0.0
    total_div = {'mean_abs': 0.0, 'max_abs': 0.0, 'rms': 0.0, 'relative': 0.0}
    total_time = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in test_loader:
            x, y = batch['x'].to(device), batch['y'].to(device)

            # Time inference
            start = time.perf_counter()
            pred = model(x)
            if use_projection:
                # Convert vorticity prediction to velocity, project, convert back
                # (For vorticity-form NS, we work with velocity for projection)
                pred_vel = vorticity_to_velocity(pred.squeeze(1))
                pred_vel = projection(pred_vel)
                # Note: Converting back to vorticity is optional for display
            torch.cuda.synchronize() if device == 'cuda' else None
            elapsed = time.perf_counter() - start

            # Compute metrics
            l2 = relative_l2_error(pred, y)

            # Divergence on velocity field
            if not use_projection:
                pred_vel = vorticity_to_velocity(pred.squeeze(1))
            div_metrics = divergence_violation(pred_vel)

            total_l2 += l2.item()
            for k in total_div:
                total_div[k] += div_metrics[k]
            total_time += elapsed
            n_batches += 1

    # Average
    return {
        'l2_error': total_l2 / n_batches,
        'divergence': {k: v / n_batches for k, v in total_div.items()},
        'inference_time_ms': (total_time / n_batches) * 1000,
    }


def print_table(results: dict):
    """Print results in paper table format."""
    print("\n" + "="*70)
    print("RESULTS TABLE (for paper)")
    print("="*70)
    print(f"{'Method':<25} {'L2 Error':>12} {'Div RMS':>12} {'Time (ms)':>12}")
    print("-"*70)

    for method, metrics in results.items():
        print(f"{method:<25} {metrics['l2_error']:>12.4f} "
              f"{metrics['divergence']['rms']:>12.2e} "
              f"{metrics['inference_time_ms']:>12.2f}")

    print("="*70)


if __name__ == '__main__':
    print("Baseline evaluation script")
    print("To run full evaluation, install neuralop and load pretrained FNO:")
    print("  pip install neuralop")
    print("  python scripts/download_data.py")
    print("")
    print("Then modify this script to load your trained model.")

    # Demo with random data
    print("\n--- Demo with random data ---")

    resolution = 64
    batch_size = 4

    # Simulate predictions (random for demo)
    fake_pred = torch.randn(batch_size, 2, resolution, resolution)
    fake_target = torch.randn(batch_size, 2, resolution, resolution)

    # Measure divergence before projection
    div_before = divergence_violation(fake_pred)
    print(f"Divergence before projection: RMS = {div_before['rms']:.4e}")

    # Apply Helmholtz projection
    projection = HelmholtzProjection(resolution)
    projected = projection(fake_pred)

    # Measure divergence after projection
    div_after = divergence_violation(projected)
    print(f"Divergence after projection:  RMS = {div_after['rms']:.4e}")
    print(f"Reduction factor: {div_before['rms'] / div_after['rms']:.0f}x")
