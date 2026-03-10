"""
Visualization utilities for the comparison study.

Creates publication-ready figures showing:
- Velocity fields (predicted vs ground truth)
- Divergence violation maps
- Comparison tables
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import json
from typing import Dict, Optional


def load_comparison_results(output_dir: str) -> Dict:
    """Load comparison.json from output directory."""
    path = Path(output_dir) / 'comparison.json'
    if not path.exists():
        raise FileNotFoundError(f"No comparison.json at {path}")
    with open(path) as f:
        return json.load(f)


def plot_velocity_field(
    u: np.ndarray,
    v: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "",
    cmap: str = 'coolwarm',
):
    """Plot velocity magnitude with streamlines."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))

    H, W = u.shape
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)
    X, Y = np.meshgrid(x, y, indexing='ij')

    mag = np.sqrt(u**2 + v**2)

    im = ax.pcolormesh(x, y, mag.T, cmap=cmap, shading='auto')
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    plt.colorbar(im, ax=ax, label='|u|')

    return ax


def plot_divergence_field(
    div: np.ndarray,
    ax: Optional[plt.Axes] = None,
    title: str = "",
    vmax: Optional[float] = None,
):
    """Plot divergence field with symmetric colormap."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3))

    H, W = div.shape
    x = np.linspace(0, 1, W)
    y = np.linspace(0, 1, H)

    if vmax is None:
        vmax = np.abs(div).max()

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.pcolormesh(x, y, div.T, cmap='RdBu_r', norm=norm, shading='auto')
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    plt.colorbar(im, ax=ax, label='∇·u')

    return ax


def plot_comparison_table(
    results: Dict[str, Dict],
    model_name: str = 'Model',
    output_path: Optional[str] = None,
):
    """Create publication-ready comparison table figure."""
    methods = list(results.keys())
    metrics = ['l2_error', 'div_rms', 'pressure_error', 'inference_time_ms']
    metric_labels = ['L² Error', 'Div RMS', 'Pressure Error', 'Inference (ms)']

    # Create data array
    data = np.zeros((len(methods), len(metrics)))
    for i, method in enumerate(methods):
        for j, metric in enumerate(metrics):
            data[i, j] = results[method].get(metric, 0)

    # Find best values for highlighting
    best_idx = np.argmin(data, axis=0)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')

    # Table
    cell_text = []
    for i, method in enumerate(methods):
        row = []
        for j, metric in enumerate(metrics):
            val = data[i, j]
            if metric == 'div_rms':
                text = f'{val:.2e}'
            else:
                text = f'{val:.3f}'
            row.append(text)
        cell_text.append(row)

    table = ax.table(
        cellText=cell_text,
        rowLabels=methods,
        colLabels=metric_labels,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Highlight best values
    for j in range(len(metrics)):
        cell = table[(best_idx[j] + 1, j)]
        cell.set_facecolor('#90EE90')  # Light green

    ax.set_title(f'{model_name} Comparison', fontsize=12, fontweight='bold', pad=20)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved table to {output_path}")

    return fig


def create_summary_figure(
    results_fno: Dict,
    results_unet: Dict,
    output_path: str = 'comparison_summary.png',
):
    """Create summary figure comparing FNO and UNet results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    methods = list(results_fno.keys())
    x = np.arange(len(methods))
    width = 0.35

    # L2 Error
    ax = axes[0]
    fno_l2 = [results_fno[m]['l2_error'] for m in methods]
    unet_l2 = [results_unet[m]['l2_error'] for m in methods]
    ax.bar(x - width/2, fno_l2, width, label='FNO')
    ax.bar(x + width/2, unet_l2, width, label='UNet')
    ax.set_ylabel('L² Error')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.legend()
    ax.set_title('Accuracy')

    # Divergence
    ax = axes[1]
    fno_div = [results_fno[m]['div_rms'] for m in methods]
    unet_div = [results_unet[m]['div_rms'] for m in methods]
    ax.bar(x - width/2, fno_div, width, label='FNO')
    ax.bar(x + width/2, unet_div, width, label='UNet')
    ax.set_ylabel('Divergence RMS')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.legend()
    ax.set_title('Conservation')
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved summary to {output_path}")

    return fig


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--fno_dir', type=str, default='experiments/comparison_fno_fixed')
    parser.add_argument('--unet_dir', type=str, default='experiments/comparison_unet_posenc')
    parser.add_argument('--output', type=str, default='experiments/figures')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    try:
        fno_results = load_comparison_results(args.fno_dir)
        plot_comparison_table(fno_results, 'FNO', str(output_dir / 'fno_table.png'))
    except FileNotFoundError as e:
        print(f"FNO results not found: {e}")

    try:
        unet_results = load_comparison_results(args.unet_dir)
        plot_comparison_table(unet_results, 'UNet', str(output_dir / 'unet_table.png'))
    except FileNotFoundError as e:
        print(f"UNet results not found: {e}")

    try:
        fno_results = load_comparison_results(args.fno_dir)
        unet_results = load_comparison_results(args.unet_dir)
        create_summary_figure(fno_results, unet_results, str(output_dir / 'summary.png'))
    except FileNotFoundError as e:
        print(f"Cannot create summary: {e}")
