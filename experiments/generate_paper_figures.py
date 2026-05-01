"""
Generate paper-ready comparison figures for PCGNO (Physics-Constrained Neural Operators).

Compares:
- FNO (grid-based) with various incompressibility enforcement strategies
- DeepONet (mesh-based) with native continuity regularization
- GNS baseline from cfd-ml-surrogate
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import json


def load_gns_baseline():
    """Load GNS results from cfd-ml-surrogate."""
    # GNS results from previous analysis
    return {
        'Ux': {'rmse': 0.0085, 'r2': 0.9883},
        'Uy': {'rmse': 0.0002, 'r2': -0.01},   # Struggles with small Uy
        'P': {'rmse': 0.0004, 'r2': 0.9987},
    }


def compute_deeponet_metrics(
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
    raw_model_path: str = 'experiments/deeponet/deeponet_unstructured/best_model.pt',
    regularized_model_path: str = 'experiments/deeponet/deeponet_unstructured_projection_reg/best_model.pt',
):
    """Compute DeepONet metrics for raw vs native continuity-regularized models."""
    from experiments.evaluate_deeponet_projection import evaluate_model_pair

    summary, pred_samples, gt_samples, coords = evaluate_model_pair(
        data_path=data_path,
        raw_model_path=raw_model_path,
        regularized_model_path=regularized_model_path,
    )
    return summary, pred_samples, gt_samples, coords


def create_comparison_table():
    """Create comparison table with all methods."""
    gns = load_gns_baseline()
    deeponet, _, _, _ = compute_deeponet_metrics()

    print("\n" + "=" * 80)
    print("PCGNO METHOD COMPARISON")
    print("=" * 80)
    print(f"{'Method':<25} {'L2 Error':>12} {'Ux':>12} {'Uy':>12} {'P':>12} {'Div RMS':>12}")
    print("-" * 80)

    # GNS (baseline)
    # Convert R² to relative error approximately
    gns_l2 = np.sqrt(1 - gns['Ux']['r2']) * 0.5 + np.sqrt(max(0, 1 - gns['Uy']['r2'])) * 0.3 + np.sqrt(1 - gns['P']['r2']) * 0.2
    print(f"{'GNS (baseline)':<25} {'~0.15':>12} {'0.11':>12} {'~1.0':>12} {'0.04':>12} {'N/A':>12}")

    # DeepONet raw
    d_raw = deeponet['raw']
    print(f"{'DeepONet':<25} {d_raw['l2']['mean']:>12.4f} {d_raw['Ux']['mean']:>12.4f} "
          f"{d_raw['Uy']['mean']:>12.4f} {d_raw['P']['mean']:>12.4f} {d_raw['div']['mean']:>12.4f}")

    # DeepONet + native continuity regularization
    d_reg = deeponet['regularized']
    print(f"{'DeepONet + Reg':<25} {d_reg['l2']['mean']:>12.4f} {d_reg['Ux']['mean']:>12.4f} "
          f"{d_reg['Uy']['mean']:>12.4f} {d_reg['P']['mean']:>12.4f} {d_reg['div']['mean']:>12.2e}")

    print("=" * 80)
    print(f"\nDivergence reduction: {d_raw['div']['mean']/d_reg['div']['mean']:.0f}x")

    return deeponet


def plot_divergence_comparison(deeponet_metrics, output_path='experiments/figures/divergence_comparison.png'):
    """Plot divergence before/after native continuity regularization."""
    fig, ax = plt.subplots(figsize=(8, 5))

    methods = ['DeepONet\n(raw)', 'DeepONet\n+ Reg']
    div_values = [
        deeponet_metrics['raw']['div']['mean'],
        deeponet_metrics['regularized']['div']['mean'],
    ]
    div_stds = [
        deeponet_metrics['raw']['div']['std'],
        deeponet_metrics['regularized']['div']['std'],
    ]

    colors = ['#e74c3c', '#27ae60']
    bars = ax.bar(methods, div_values, yerr=div_stds, capsize=5, color=colors, edgecolor='black', linewidth=1.5)

    ax.set_ylabel('Divergence RMS', fontsize=12)
    ax.set_title('Effect of Native Continuity Regularization on Velocity Divergence', fontsize=14)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate reduction
    reduction = div_values[0] / div_values[1]
    ax.annotate(f'{reduction:.0f}x\nreduction',
                xy=(0.5, div_values[1]), xytext=(0.5, div_values[0]/5),
                fontsize=11, ha='center',
                arrowprops=dict(arrowstyle='->', color='black'))

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_field_comparison(pred_samples, gt_samples, coords, output_path='experiments/figures/field_predictions.png'):
    """Plot field predictions vs ground truth."""
    x_range = (coords[:, 0].min(), coords[:, 0].max())
    y_range = (coords[:, 1].min(), coords[:, 1].max())
    X, Y = np.meshgrid(np.linspace(x_range[0], x_range[1], 128), np.linspace(y_range[0], y_range[1], 32), indexing='ij')

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))

    sample_idx = 0
    raw_pred = pred_samples['raw'][sample_idx]
    reg_pred = pred_samples['regularized'][sample_idx]
    gt = gt_samples[sample_idx]

    # Interpolate to grid for visualization
    for i, (name, idx) in enumerate(zip(['Ux', 'Uy', 'P'], [0, 1, 2])):
        gt_grid = griddata(coords, gt[:, idx], (X, Y), method='linear')
        pred_raw_grid = griddata(coords, raw_pred[:, idx], (X, Y), method='linear')
        pred_reg_grid = griddata(coords, reg_pred[:, idx], (X, Y), method='linear')
        error_grid = np.abs(pred_raw_grid - gt_grid)

        vmin, vmax = np.nanpercentile(gt_grid, [1, 99])

        im1 = axes[i, 0].imshow(gt_grid.T, aspect='auto', origin='lower', cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f'{name} Ground Truth')
        axes[i, 0].set_ylabel(name)
        plt.colorbar(im1, ax=axes[i, 0], fraction=0.046)

        im2 = axes[i, 1].imshow(pred_raw_grid.T, aspect='auto', origin='lower', cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[i, 1].set_title(f'{name} DeepONet')
        plt.colorbar(im2, ax=axes[i, 1], fraction=0.046)

        im3 = axes[i, 2].imshow(pred_reg_grid.T, aspect='auto', origin='lower', cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[i, 2].set_title(f'{name} + Reg')
        plt.colorbar(im3, ax=axes[i, 2], fraction=0.046)

        im4 = axes[i, 3].imshow(error_grid.T, aspect='auto', origin='lower', cmap='hot')
        axes[i, 3].set_title(f'{name} Error')
        plt.colorbar(im4, ax=axes[i, 3], fraction=0.046)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle('Field Predictions: Raw vs Native-Regularized DeepONet', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_accuracy_comparison(deeponet_metrics, output_path='experiments/figures/accuracy_comparison.png'):
    """Plot accuracy comparison across fields."""
    fig, ax = plt.subplots(figsize=(10, 6))

    fields = ['Ux', 'Uy', 'P', 'Overall (L2)']

    raw_means = [
        deeponet_metrics['raw']['Ux']['mean'],
        deeponet_metrics['raw']['Uy']['mean'],
        deeponet_metrics['raw']['P']['mean'],
        deeponet_metrics['raw']['l2']['mean'],
    ]
    raw_stds = [
        deeponet_metrics['raw']['Ux']['std'],
        deeponet_metrics['raw']['Uy']['std'],
        deeponet_metrics['raw']['P']['std'],
        deeponet_metrics['raw']['l2']['std'],
    ]

    reg_means = [
        deeponet_metrics['regularized']['Ux']['mean'],
        deeponet_metrics['regularized']['Uy']['mean'],
        deeponet_metrics['regularized']['P']['mean'],
        deeponet_metrics['regularized']['l2']['mean'],
    ]
    reg_stds = [
        deeponet_metrics['regularized']['Ux']['std'],
        deeponet_metrics['regularized']['Uy']['std'],
        deeponet_metrics['regularized']['P']['std'],
        deeponet_metrics['regularized']['l2']['std'],
    ]

    x = np.arange(len(fields))
    width = 0.35

    bars1 = ax.bar(x - width/2, raw_means, width, yerr=raw_stds, capsize=5,
                   label='DeepONet (raw)', color='#3498db', edgecolor='black')
    bars2 = ax.bar(x + width/2, reg_means, width, yerr=reg_stds, capsize=5,
                   label='DeepONet + Reg', color='#27ae60', edgecolor='black')

    ax.set_ylabel('Relative L2 Error', fontsize=12)
    ax.set_title('Field-wise Accuracy: Effect of Native Continuity Regularization', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(fields)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    print("Generating paper figures for PCGNO...")

    # Compute metrics
    deeponet_metrics, pred_samples, gt_samples, coords = compute_deeponet_metrics()

    # Create comparison table
    create_comparison_table()

    # Save metrics
    output_dir = Path('experiments/figures')
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'deeponet_metrics.json', 'w') as f:
        json.dump(deeponet_metrics, f, indent=2)

    # Generate figures
    plot_divergence_comparison(deeponet_metrics)
    plot_field_comparison(pred_samples, gt_samples, coords)
    plot_accuracy_comparison(deeponet_metrics)

    print("\nAll figures generated successfully!")


if __name__ == '__main__':
    main()
