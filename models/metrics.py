"""
Metrics for evaluating physics-constrained neural operators.

Key metrics:
- L2 relative error (standard accuracy metric)
- Divergence violation (conservation metric - our key contribution)
"""

import torch
import torch.fft as fft


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Relative L2 error: ||pred - target||_2 / ||target||_2

    Args:
        pred: (batch, ...) predicted field
        target: (batch, ...) ground truth field

    Returns:
        Scalar tensor with mean relative L2 error over batch
    """
    diff_norm = torch.norm(pred - target, p=2, dim=tuple(range(1, pred.ndim)))
    target_norm = torch.norm(target, p=2, dim=tuple(range(1, target.ndim)))
    return (diff_norm / target_norm).mean()


def divergence_2d_spectral(u: torch.Tensor, v: torch.Tensor,
                           domain_size: float = 1.0) -> torch.Tensor:
    """
    Compute divergence using spectral derivatives (most accurate).

    Args:
        u: (batch, H, W) - x-component of velocity
        v: (batch, H, W) - y-component of velocity
        domain_size: Physical domain size

    Returns:
        div: (batch, H, W) - divergence field
    """
    H, W = u.shape[-2], u.shape[-1]

    # Wavenumbers for each dimension
    kx = torch.fft.fftfreq(H, d=domain_size/H, device=u.device) * 2 * torch.pi
    ky = torch.fft.fftfreq(W, d=domain_size/W, device=u.device) * 2 * torch.pi
    KX, KY = torch.meshgrid(kx, ky, indexing='ij')

    u_hat = fft.fft2(u)
    v_hat = fft.fft2(v)

    div_hat = 1j * KX * u_hat + 1j * KY * v_hat

    # Zero out Nyquist modes to maintain Hermitian symmetry
    div_hat[..., H//2, :] = 0
    div_hat[..., :, W//2] = 0

    return fft.ifft2(div_hat).real


def divergence_2d_fd(u: torch.Tensor, v: torch.Tensor,
                     dx: float = 1.0) -> torch.Tensor:
    """
    Compute divergence using central finite differences.

    Args:
        u: (batch, H, W) - x-component of velocity
        v: (batch, H, W) - y-component of velocity
        dx: Grid spacing

    Returns:
        div: (batch, H, W) - divergence field
    """
    # Central differences with periodic BC
    du_dx = (torch.roll(u, -1, dims=-1) - torch.roll(u, 1, dims=-1)) / (2 * dx)
    dv_dy = (torch.roll(v, -1, dims=-2) - torch.roll(v, 1, dims=-2)) / (2 * dx)
    return du_dx + dv_dy


def divergence_violation(velocity: torch.Tensor, method: str = 'spectral',
                         domain_size: float = 1.0) -> dict:
    """
    Compute divergence violation metrics for velocity field.

    Args:
        velocity: (batch, 2, H, W) - velocity field [u, v]
        method: 'spectral' or 'fd' (finite difference)
        domain_size: Physical domain size

    Returns:
        dict with:
            - mean_abs: Mean absolute divergence
            - max_abs: Maximum absolute divergence
            - rms: Root mean square divergence
            - relative: Divergence relative to velocity magnitude
    """
    u, v = velocity[:, 0], velocity[:, 1]

    if method == 'spectral':
        div = divergence_2d_spectral(u, v, domain_size)
    else:
        dx = domain_size / u.shape[-1]
        div = divergence_2d_fd(u, v, dx)

    # Compute various norms
    mean_abs = torch.abs(div).mean()
    max_abs = torch.abs(div).max()
    rms = torch.sqrt((div ** 2).mean())

    # Relative to velocity magnitude
    vel_mag = torch.sqrt(u**2 + v**2).mean()
    relative = rms / (vel_mag + 1e-8)

    return {
        'mean_abs': mean_abs.item(),
        'max_abs': max_abs.item(),
        'rms': rms.item(),
        'relative': relative.item(),
    }


def conservation_summary(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Full evaluation summary for a predicted velocity field.

    Args:
        pred: (batch, 2, H, W) - predicted velocity
        target: (batch, 2, H, W) - ground truth velocity

    Returns:
        dict with accuracy and conservation metrics
    """
    return {
        'l2_error': relative_l2_error(pred, target).item(),
        'pred_divergence': divergence_violation(pred),
        'target_divergence': divergence_violation(target),  # Should be ~0
    }
