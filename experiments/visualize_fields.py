"""
Visualize predicted vs ground truth velocity and divergence fields.

Creates publication-ready figures showing:
- Ground truth velocity magnitude
- Predicted velocity for each method
- Divergence violation maps
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import sys
sys.path.insert(0, '.')

from experiments.trainer import ChannelDataset
from models.baseline import get_model
from models.helmholtz import HelmholtzProjection
from models.metrics import divergence_2d_spectral


def compute_divergence(u, v):
    """Compute divergence using spectral method."""
    vel = torch.stack([torch.from_numpy(u), torch.from_numpy(v)], dim=0).unsqueeze(0)
    div = divergence_2d_spectral(vel[:, 0], vel[:, 1])
    return div.squeeze().numpy()


def load_model(model_path, model_name='fno', device='cpu'):
    """Load trained model."""
    if model_name == 'fno':
        model = get_model('fno', in_channels=4, out_channels=3, modes1=16, modes2=8, width=32)
    else:
        model = get_model('unet', in_channels=4, out_channels=3)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def predict_sample(model, sample, projection=None, device='cpu'):
    """Get model prediction for a sample."""
    with torch.no_grad():
        inputs = sample['input'].unsqueeze(0).to(device)
        pred = model(inputs)

        if projection is not None:
            pred_vel = pred[:, :2]
            pred_vel_proj = projection(pred_vel)
            pred = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)

        return pred.squeeze().cpu().numpy()


def visualize_comparison(
    dataset,
    model_dir: str,
    model_name: str = 'fno',
    sample_idx: int = 0,
    output_path: str = 'field_comparison.png',
):
    """Create visualization comparing all methods on a single sample."""

    sample = dataset[sample_idx]
    target = sample['target'].numpy()

    # Ground truth
    u_gt, v_gt, p_gt = target[0], target[1], target[2]
    mag_gt = np.sqrt(u_gt**2 + v_gt**2)
    div_gt = compute_divergence(u_gt, v_gt)

    # Methods to compare
    methods = ['data_only', 'strong_physics', 'weak_physics', 'projection']
    method_labels = ['Data Only', 'Strong Physics', 'Weak Physics', 'Projection']

    # Load models and get predictions
    predictions = {}
    divergences = {}

    H, W = u_gt.shape
    projection_layer = HelmholtzProjection(resolution_hw=(H, W))

    for method in methods:
        exp_dir = Path(model_dir) / f'{model_name}_{method}'
        model_path = exp_dir / 'best_model.pt'

        if not model_path.exists():
            print(f"Model not found: {model_path}")
            continue

        model = load_model(model_path, model_name)

        proj = projection_layer if method == 'projection' else None
        pred = predict_sample(model, sample, proj)

        predictions[method] = pred
        u_pred, v_pred = pred[0], pred[1]
        divergences[method] = compute_divergence(u_pred, v_pred)

    # Create figure
    n_methods = len(predictions)
    fig, axes = plt.subplots(3, n_methods + 1, figsize=(4 * (n_methods + 1), 10))

    # Determine colorbar ranges
    mag_max = max(mag_gt.max(), max(np.sqrt(p[0]**2 + p[1]**2).max() for p in predictions.values()))
    div_max = max(np.abs(div_gt).max(), max(np.abs(d).max() for d in divergences.values()))

    # Row 0: Velocity magnitude
    # Ground truth
    im = axes[0, 0].imshow(mag_gt.T, origin='lower', cmap='viridis', vmin=0, vmax=mag_max, aspect='auto')
    axes[0, 0].set_title('Ground Truth', fontsize=10, fontweight='bold')
    axes[0, 0].set_ylabel('Velocity |u|', fontsize=10)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    for i, (method, label) in enumerate(zip(methods, method_labels)):
        if method not in predictions:
            continue
        pred = predictions[method]
        mag_pred = np.sqrt(pred[0]**2 + pred[1]**2)
        axes[0, i+1].imshow(mag_pred.T, origin='lower', cmap='viridis', vmin=0, vmax=mag_max, aspect='auto')
        axes[0, i+1].set_title(label, fontsize=10, fontweight='bold')
        axes[0, i+1].set_xticks([])
        axes[0, i+1].set_yticks([])

    plt.colorbar(im, ax=axes[0, :], shrink=0.8, label='|u|')

    # Row 1: Velocity error
    axes[1, 0].imshow(np.zeros_like(mag_gt.T), origin='lower', cmap='Reds', vmin=0, vmax=0.5, aspect='auto')
    axes[1, 0].set_title('(Reference)', fontsize=10)
    axes[1, 0].set_ylabel('Velocity Error', fontsize=10)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    for i, method in enumerate(methods):
        if method not in predictions:
            continue
        pred = predictions[method]
        error = np.sqrt((pred[0] - u_gt)**2 + (pred[1] - v_gt)**2)
        im = axes[1, i+1].imshow(error.T, origin='lower', cmap='Reds', vmin=0, vmax=0.5, aspect='auto')
        axes[1, i+1].set_xticks([])
        axes[1, i+1].set_yticks([])

    plt.colorbar(im, ax=axes[1, :], shrink=0.8, label='Error')

    # Row 2: Divergence
    norm = TwoSlopeNorm(vmin=-div_max, vcenter=0, vmax=div_max)

    im = axes[2, 0].imshow(div_gt.T, origin='lower', cmap='RdBu_r', norm=norm, aspect='auto')
    axes[2, 0].set_ylabel('Divergence', fontsize=10)
    axes[2, 0].set_xlabel('x', fontsize=10)
    axes[2, 0].set_xticks([])
    axes[2, 0].set_yticks([])

    for i, method in enumerate(methods):
        if method not in divergences:
            continue
        div = divergences[method]
        axes[2, i+1].imshow(div.T, origin='lower', cmap='RdBu_r', norm=norm, aspect='auto')
        div_rms = np.sqrt((div**2).mean())
        axes[2, i+1].set_xlabel(f'RMS: {div_rms:.2f}', fontsize=9)
        axes[2, i+1].set_xticks([])
        axes[2, i+1].set_yticks([])

    plt.colorbar(im, ax=axes[2, :], shrink=0.8, label='div(u)')

    # Add sample info
    params = sample['params']
    fig.suptitle(f'{model_name.upper()} Comparison - Constriction: {params["constriction"]:.2f}, Re: {params["Re"]:.0f}',
                 fontsize=12, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved to {output_path}")

    return fig


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/channel/channel_dataset.npz')
    parser.add_argument('--fno_dir', type=str, default='experiments/comparison_fno_fixed')
    parser.add_argument('--unet_dir', type=str, default='experiments/comparison_unet_posenc')
    parser.add_argument('--output', type=str, default='experiments/figures')
    parser.add_argument('--sample', type=int, default=5)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # Load test dataset
    dataset = ChannelDataset(args.data, split='test')
    print(f"Test dataset size: {len(dataset)}")

    # Generate FNO comparison
    visualize_comparison(
        dataset,
        args.fno_dir,
        model_name='fno',
        sample_idx=args.sample,
        output_path=str(output_dir / 'fno_field_comparison.png'),
    )

    # Generate UNet comparison
    visualize_comparison(
        dataset,
        args.unet_dir,
        model_name='unet',
        sample_idx=args.sample,
        output_path=str(output_dir / 'unet_field_comparison.png'),
    )
