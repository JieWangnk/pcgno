"""
Generate summary figure for PCGNO paper.

Shows L2 error vs Divergence tradeoff for all methods.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path


def main():
    # Load results
    with open('experiments/cfd_comparison/comparison.json') as f:
        fno = json.load(f)

    with open('experiments/deeponet/deeponet_unstructured_projection_reg/comparison_results.json') as f:
        deeponet = json.load(f)

    # PINN BC variant (manually recorded from training)
    pinn_bc = {
        'l2': 0.543,
        'div': 0.396,
        'wall_vel': 0.028,
    }

    # Data for plotting
    methods = [
        'FNO\n(data only)',
        'FNO\n+ Hard Proj',
        'FNO\n+ Soft Proj',
        'DeepONet\n(raw)',
        'DeepONet\n+ Div Reg',
        'DeepONet\n+ BC Loss',
    ]

    l2_errors = [
        fno['data_only']['l2_error'],
        fno['projection']['l2_error'],
        fno['projection_reg']['l2_error'],
        deeponet['raw']['l2']['mean'],
        deeponet['regularized']['l2']['mean'],
        pinn_bc['l2'],
    ]

    divergences = [
        fno['data_only']['div_rms'],
        fno['projection']['div_rms'],
        fno['projection_reg']['div_rms'],
        deeponet['raw']['div']['mean'],
        deeponet['regularized']['div']['mean'],
        pinn_bc['div'],
    ]

    colors = ['#e74c3c', '#27ae60', '#2ecc71', '#3498db', '#1abc9c', '#9b59b6']
    markers = ['s', '^', 'v', 'o', 'D', 'P']

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: L2 Error bar chart
    bars = ax1.bar(methods, l2_errors, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Relative L2 Error', fontsize=12)
    ax1.set_title('Prediction Accuracy', fontsize=14)
    ax1.set_ylim(0, 0.6)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars, l2_errors):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    # Subplot 2: Divergence bar chart (log scale)
    bars2 = ax2.bar(methods, divergences, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Divergence RMS', fontsize=12)
    ax2.set_title('Physical Consistency (Incompressibility)', fontsize=14)
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars2, divergences):
        if val < 0.001:
            label = f'{val:.1e}'
        else:
            label = f'{val:.2f}'
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.5,
                label, ha='center', va='bottom', fontsize=9, rotation=0)

    # Annotate best of each
    ax1.annotate('Best accuracy', xy=(4, l2_errors[4]),
                xytext=(3.5, 0.35), fontsize=9, ha='center',
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))
    ax2.annotate('Machine\nprecision', xy=(1, divergences[1]),
                xytext=(2.0, 1e-3), fontsize=9, ha='center',
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))

    plt.suptitle('PCGNO: Physics-Constrained Neural Operators for Hemodynamic Prediction',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    output_path = 'experiments/figures/summary_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

    # Create L2 vs Divergence tradeoff plot
    fig, ax = plt.subplots(figsize=(10, 7))

    for i, (method, l2, div, color, marker) in enumerate(
        zip(methods, l2_errors, divergences, colors, markers)):
        ax.scatter(l2, div, s=200, c=color, marker=marker, edgecolor='black',
                  linewidth=1.5, label=method.replace('\n', ' '), zorder=3)

    ax.set_xlabel('Relative L2 Error (Accuracy)', fontsize=12)
    ax.set_ylabel('Divergence RMS (Physical Consistency)', fontsize=12)
    ax.set_yscale('log')
    ax.set_title('Accuracy vs Physical Consistency Tradeoff', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Add ideal region annotation
    ax.axhspan(1e-6, 1e-4, alpha=0.1, color='green')
    ax.axvspan(0.45, 0.52, alpha=0.1, color='blue')
    ax.text(0.48, 1e-5, 'Ideal region:\nLow error + Low divergence',
           fontsize=9, ha='center', va='center',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    output_path2 = 'experiments/figures/tradeoff_plot.png'
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path2}")

    # Print summary table for paper
    print("\n" + "="*80)
    print("TABLE FOR PAPER (LaTeX format)")
    print("="*80)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Comparison of incompressibility enforcement strategies}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"Method & L2 Error $\downarrow$ & Div RMS $\downarrow$ & Grid & Training \\")
    print(r"\hline")
    print(f"FNO (data only) & {fno['data_only']['l2_error']:.3f} & {fno['data_only']['div_rms']:.2f} & 128×32 & {fno['data_only']['training_time_s']:.0f}s \\\\")
    print(f"FNO + Hard Projection & {fno['projection']['l2_error']:.3f} & {fno['projection']['div_rms']:.1e} & 128×32 & {fno['projection']['training_time_s']:.0f}s \\\\")
    print(f"FNO + Soft Projection & {fno['projection_reg']['l2_error']:.3f} & {fno['projection_reg']['div_rms']:.1e} & 128×32 & {fno['projection_reg']['training_time_s']:.0f}s \\\\")
    print(f"DeepONet & {deeponet['raw']['l2']['mean']:.3f} & {deeponet['raw']['div']['mean']:.2f} & 1280pt & ~120s \\\\")
    print(f"DeepONet + Div Reg & {deeponet['regularized']['l2']['mean']:.3f} & {deeponet['regularized']['div']['mean']:.2f} & 1280pt & ~120s \\\\")
    print(f"DeepONet + BC Loss & {pinn_bc['l2']:.3f} & {pinn_bc['div']:.2f} & 1280pt & ~120s \\\\")
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == '__main__':
    main()
