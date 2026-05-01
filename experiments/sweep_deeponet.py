"""
DeepONet hyperparameter sweep for unstructured divergence regularizer.

Priority 1 experiment: Sensitivity of k (neighbors) and lambda (regularizer weight).
Reports L2, divergence RMS, relative RMS, and training stability across seeds.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
from itertools import product
import pandas as pd

from experiments.train_deeponet import DeepONetConfig, DeepONetTrainer


@dataclass
class SweepConfig:
    """Configuration for hyperparameter sweep."""
    # Sweep parameters
    k_values: Tuple[int, ...] = (6, 8, 12, 16, 24)
    lambda_values: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
    n_seeds: int = 3

    # Fixed parameters
    n_epochs: int = 100  # Reduced for sweep
    batch_size: int = 32
    embed_dim: int = 256

    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz'
    output_dir: str = 'experiments/deeponet_sweep'


def run_single_experiment(
    k: int,
    lambda_proj: float,
    seed: int,
    sweep_config: SweepConfig,
    device: str = 'cuda',
) -> Dict:
    """Run a single experiment with given hyperparameters."""

    # Set seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    exp_name = f'k{k}_lambda{lambda_proj:.0e}_seed{seed}'

    config = DeepONetConfig(
        loss_type='projection_reg',
        lambda_proj=lambda_proj,
        n_neighbors=k,
        n_epochs=sweep_config.n_epochs,
        batch_size=sweep_config.batch_size,
        embed_dim=sweep_config.embed_dim,
        data_path=sweep_config.data_path,
        output_dir=sweep_config.output_dir,
        experiment_name=exp_name,
    )

    try:
        trainer = DeepONetTrainer(config, device=device)
        results = trainer.train()

        return {
            'k': k,
            'lambda_proj': lambda_proj,
            'seed': seed,
            'success': True,
            **results['final_metrics'],
        }
    except Exception as e:
        print(f"ERROR in {exp_name}: {e}")
        return {
            'k': k,
            'lambda_proj': lambda_proj,
            'seed': seed,
            'success': False,
            'error': str(e),
        }


def run_sweep(
    sweep_config: SweepConfig = None,
    device: str = 'cuda',
    parallel_seeds: bool = False,
) -> pd.DataFrame:
    """Run full hyperparameter sweep."""

    if sweep_config is None:
        sweep_config = SweepConfig()

    output_path = Path(sweep_config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save sweep config
    with open(output_path / 'sweep_config.json', 'w') as f:
        json.dump(asdict(sweep_config), f, indent=2)

    all_results = []
    total_experiments = (
        len(sweep_config.k_values) *
        len(sweep_config.lambda_values) *
        sweep_config.n_seeds
    )

    print(f"\n{'='*70}")
    print(f"DeepONet Hyperparameter Sweep")
    print(f"  k values: {sweep_config.k_values}")
    print(f"  lambda values: {sweep_config.lambda_values}")
    print(f"  seeds: {sweep_config.n_seeds}")
    print(f"  Total experiments: {total_experiments}")
    print(f"{'='*70}\n")

    start_time = time.time()
    exp_idx = 0

    for k, lambda_proj in product(sweep_config.k_values, sweep_config.lambda_values):
        for seed in range(sweep_config.n_seeds):
            exp_idx += 1
            print(f"\n[{exp_idx}/{total_experiments}] k={k}, lambda={lambda_proj:.0e}, seed={seed}")

            result = run_single_experiment(
                k=k,
                lambda_proj=lambda_proj,
                seed=seed,
                sweep_config=sweep_config,
                device=device,
            )
            all_results.append(result)

            # Save intermediate results
            df = pd.DataFrame(all_results)
            df.to_csv(output_path / 'sweep_results.csv', index=False)

    elapsed = time.time() - start_time
    print(f"\nSweep complete in {elapsed/3600:.1f} hours")

    # Aggregate results
    df = pd.DataFrame(all_results)
    df_success = df[df['success'] == True]

    # Compute mean and std across seeds
    agg_results = []
    for k, lambda_proj in product(sweep_config.k_values, sweep_config.lambda_values):
        subset = df_success[(df_success['k'] == k) & (df_success['lambda_proj'] == lambda_proj)]
        if len(subset) > 0:
            agg_results.append({
                'k': k,
                'lambda_proj': lambda_proj,
                'n_successful': len(subset),
                'l2_mean': subset['l2_error'].mean(),
                'l2_std': subset['l2_error'].std(),
                'div_rms_mean': subset['div_rms'].mean(),
                'div_rms_std': subset['div_rms'].std(),
                'div_rel_mean': subset['div_rel'].mean(),
                'div_rel_std': subset['div_rel'].std(),
                'Ux_mean': subset['Ux_error'].mean(),
                'Uy_mean': subset['Uy_error'].mean(),
            })

    df_agg = pd.DataFrame(agg_results)
    df_agg.to_csv(output_path / 'sweep_aggregated.csv', index=False)

    # Print summary table
    print_summary_table(df_agg, sweep_config)

    return df, df_agg


def print_summary_table(df_agg: pd.DataFrame, sweep_config: SweepConfig):
    """Print formatted summary table."""

    print("\n" + "=" * 90)
    print("SWEEP SUMMARY: Mean +/- Std across seeds")
    print("=" * 90)

    # Header
    print(f"{'k':>4} | {'lambda':>8} | {'L2 Error':>18} | {'Div RMS':>18} | {'Div Rel':>18} | {'n':>3}")
    print("-" * 90)

    for _, row in df_agg.iterrows():
        print(f"{row['k']:>4} | {row['lambda_proj']:>8.0e} | "
              f"{row['l2_mean']:>7.4f} +/- {row['l2_std']:>6.4f} | "
              f"{row['div_rms_mean']:>7.2e} +/- {row['div_rms_std']:>6.2e} | "
              f"{row['div_rel_mean']:>7.4f} +/- {row['div_rel_std']:>6.4f} | "
              f"{row['n_successful']:>3}")

    print("=" * 90)

    # Find best configurations
    if len(df_agg) > 0:
        best_l2 = df_agg.loc[df_agg['l2_mean'].idxmin()]
        best_div = df_agg.loc[df_agg['div_rms_mean'].idxmin()]

        print(f"\nBest L2:  k={best_l2['k']}, lambda={best_l2['lambda_proj']:.0e} "
              f"-> L2={best_l2['l2_mean']:.4f}, Div={best_l2['div_rms_mean']:.2e}")
        print(f"Best Div: k={best_div['k']}, lambda={best_div['lambda_proj']:.0e} "
              f"-> L2={best_div['l2_mean']:.4f}, Div={best_div['div_rms_mean']:.2e}")

    # Stability analysis: check if results are stable across a band
    print("\n" + "-" * 40)
    print("Stability Analysis (std < 0.05 * mean):")
    stable = df_agg[df_agg['l2_std'] < 0.05 * df_agg['l2_mean']]
    if len(stable) > 0:
        print(f"  {len(stable)}/{len(df_agg)} configurations are stable")
        print(f"  Stable k values: {sorted(stable['k'].unique())}")
        print(f"  Stable lambda values: {sorted(stable['lambda_proj'].unique())}")
    else:
        print("  No configurations meet stability criterion")


def run_baseline_comparison(
    sweep_config: SweepConfig = None,
    device: str = 'cuda',
) -> Dict:
    """Run baseline (data_only) for comparison."""

    if sweep_config is None:
        sweep_config = SweepConfig()

    print("\n" + "=" * 70)
    print("Running baseline (data_only) for comparison")
    print("=" * 70)

    results = []
    for seed in range(sweep_config.n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)

        config = DeepONetConfig(
            loss_type='data_only',
            n_epochs=sweep_config.n_epochs,
            batch_size=sweep_config.batch_size,
            embed_dim=sweep_config.embed_dim,
            data_path=sweep_config.data_path,
            output_dir=sweep_config.output_dir,
            experiment_name=f'baseline_seed{seed}',
        )

        trainer = DeepONetTrainer(config, device=device)
        result = trainer.train()
        results.append(result['final_metrics'])

    # Aggregate
    df = pd.DataFrame(results)
    baseline = {
        'l2_mean': df['l2_error'].mean(),
        'l2_std': df['l2_error'].std(),
        'div_rms_mean': df['div_rms'].mean(),
        'div_rms_std': df['div_rms'].std(),
    }

    print(f"\nBaseline: L2={baseline['l2_mean']:.4f} +/- {baseline['l2_std']:.4f}, "
          f"Div={baseline['div_rms_mean']:.2e} +/- {baseline['div_rms_std']:.2e}")

    return baseline


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='DeepONet hyperparameter sweep')
    parser.add_argument('--data', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--output', type=str, default='experiments/deeponet_sweep')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--baseline', action='store_true', help='Also run baseline comparison')
    # Quick mode for testing
    parser.add_argument('--quick', action='store_true', help='Quick sweep with fewer configs')
    args = parser.parse_args()

    if args.quick:
        sweep_config = SweepConfig(
            k_values=(8, 12),
            lambda_values=(1e-3, 1e-2),
            n_seeds=2,
            n_epochs=20,
            data_path=args.data,
            output_dir=args.output,
        )
    else:
        sweep_config = SweepConfig(
            n_seeds=args.seeds,
            n_epochs=args.epochs,
            data_path=args.data,
            output_dir=args.output,
        )

    if args.baseline:
        baseline = run_baseline_comparison(sweep_config, device=args.device)

    df, df_agg = run_sweep(sweep_config, device=args.device)

    print("\nResults saved to:")
    print(f"  {args.output}/sweep_results.csv")
    print(f"  {args.output}/sweep_aggregated.csv")
