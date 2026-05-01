"""
Run headline experiments with multiple seeds for statistical validation.

Priority experiments:
1. FNO data-only vs FNO + Helmholtz projection
2. DeepONet raw vs DeepONet + div regularization
3. DeepONet + div reg + BC loss

Reports mean +/- std across seeds and generates cost/benefit tables.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import pandas as pd

# Import trainers
from experiments.train_cfd import CFDExperimentConfig, CFDTrainer
from experiments.train_deeponet import DeepONetConfig, DeepONetTrainer


@dataclass
class HeadlineExperimentConfig:
    """Configuration for headline experiments."""
    n_seeds: int = 3
    n_epochs_fno: int = 100
    n_epochs_deeponet: int = 150

    # Data paths
    fno_data_path: str = 'data/cfd_divfree.npz'
    deeponet_data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz'

    output_dir: str = 'experiments/headline'


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_fno_experiment(
    loss_type: str,
    seed: int,
    config: HeadlineExperimentConfig,
    device: str = 'cuda',
) -> Dict:
    """Run single FNO experiment."""
    set_seed(seed)

    exp_name = f'fno_{loss_type}_seed{seed}'
    lambda_proj = 0.001 if loss_type == 'projection_reg' else 0.0

    cfd_config = CFDExperimentConfig(
        model_name='fno',
        loss_type=loss_type,
        lambda_proj=lambda_proj,
        n_epochs=config.n_epochs_fno,
        data_path=config.fno_data_path,
        output_dir=config.output_dir,
        experiment_name=exp_name,
    )

    start = time.time()
    trainer = CFDTrainer(cfd_config, device=device)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    results = trainer.train()
    train_time = time.time() - start

    # Measure inference time
    trainer.model.eval()
    sample = trainer.test_dataset[0]['input'].unsqueeze(0).to(device)
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            _ = trainer.model(sample)
    torch.cuda.synchronize() if device == 'cuda' else None
    inference_time_ms = (time.perf_counter() - start) / 100 * 1000

    return {
        'method': f'fno_{loss_type}',
        'seed': seed,
        'n_params': n_params,
        'train_time_s': train_time,
        'inference_time_ms': inference_time_ms,
        **results['final_metrics'],
    }


def run_deeponet_experiment(
    loss_type: str,
    seed: int,
    config: HeadlineExperimentConfig,
    device: str = 'cuda',
    use_bc_loss: bool = False,
    lambda_bc: float = 0.1,
) -> Dict:
    """Run single DeepONet experiment."""
    set_seed(seed)

    name_suffix = '_bc' if use_bc_loss else ''
    exp_name = f'deeponet_{loss_type}{name_suffix}_seed{seed}'

    deeponet_config = DeepONetConfig(
        loss_type=loss_type,
        lambda_proj=0.001 if loss_type in ['projection_reg', 'pinn'] else 0.0,
        n_neighbors=12,
        use_bc_loss=use_bc_loss,
        lambda_bc=lambda_bc,
        n_epochs=config.n_epochs_deeponet,
        data_path=config.deeponet_data_path,
        output_dir=config.output_dir,
        experiment_name=exp_name,
    )

    start = time.time()
    trainer = DeepONetTrainer(deeponet_config, device=device)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    results = trainer.train()
    train_time = time.time() - start

    # Measure inference time
    trainer.model.eval()
    sample_params = trainer.test_dataset[0]['params'].unsqueeze(0).to(device)
    coords = trainer.coords
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            _ = trainer.model(sample_params, coords)
    torch.cuda.synchronize() if device == 'cuda' else None
    inference_time_ms = (time.perf_counter() - start) / 100 * 1000

    method_name = f'deeponet_{loss_type}'
    if use_bc_loss:
        method_name += '_bc'

    return {
        'method': method_name,
        'seed': seed,
        'n_params': n_params,
        'train_time_s': train_time,
        'inference_time_ms': inference_time_ms,
        **results['final_metrics'],
    }


def run_all_headline_experiments(
    config: HeadlineExperimentConfig = None,
    device: str = 'cuda',
    skip_fno: bool = False,
    skip_deeponet: bool = False,
) -> pd.DataFrame:
    """Run all headline experiments."""

    if config is None:
        config = HeadlineExperimentConfig()

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_results = []

    # FNO experiments
    if not skip_fno:
        fno_methods = ['data_only', 'projection', 'projection_reg']
        for loss_type in fno_methods:
            for seed in range(config.n_seeds):
                print(f"\n{'='*60}")
                print(f"FNO {loss_type} (seed {seed})")
                print(f"{'='*60}")
                try:
                    result = run_fno_experiment(loss_type, seed, config, device)
                    all_results.append(result)
                except Exception as e:
                    print(f"ERROR: {e}")
                    all_results.append({
                        'method': f'fno_{loss_type}',
                        'seed': seed,
                        'error': str(e),
                    })

    # DeepONet experiments
    if not skip_deeponet:
        deeponet_configs = [
            ('data_only', False),
            ('projection_reg', False),
            ('projection_reg', True),  # with BC loss
        ]
        for loss_type, use_bc in deeponet_configs:
            for seed in range(config.n_seeds):
                bc_str = '+BC' if use_bc else ''
                print(f"\n{'='*60}")
                print(f"DeepONet {loss_type} {bc_str} (seed {seed})")
                print(f"{'='*60}")
                try:
                    result = run_deeponet_experiment(
                        loss_type, seed, config, device, use_bc_loss=use_bc
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"ERROR: {e}")
                    all_results.append({
                        'method': f'deeponet_{loss_type}{"_bc" if use_bc else ""}',
                        'seed': seed,
                        'error': str(e),
                    })

        # Save intermediate results
        df = pd.DataFrame(all_results)
        df.to_csv(output_path / 'headline_results_raw.csv', index=False)

    return pd.DataFrame(all_results)


def generate_summary_tables(df: pd.DataFrame, output_path: Path) -> Dict[str, pd.DataFrame]:
    """Generate summary tables from raw results."""

    # Filter successful runs
    df_success = df[~df.get('error', pd.Series([None]*len(df))).notna()].copy()

    if len(df_success) == 0:
        print("No successful experiments to summarize")
        return {}

    # Aggregate by method
    metrics = ['l2_error', 'div_rms', 'Ux_error', 'Uy_error',
               'n_params', 'train_time_s', 'inference_time_ms']

    agg_results = []
    for method in df_success['method'].unique():
        subset = df_success[df_success['method'] == method]

        result = {'method': method, 'n_runs': len(subset)}
        for metric in metrics:
            if metric in subset.columns:
                vals = subset[metric].dropna()
                if len(vals) > 0:
                    result[f'{metric}_mean'] = vals.mean()
                    result[f'{metric}_std'] = vals.std()

        # Wall metrics if available
        if 'wall_vel' in subset.columns:
            vals = subset['wall_vel'].dropna()
            if len(vals) > 0:
                result['wall_vel_mean'] = vals.mean()
                result['wall_vel_std'] = vals.std()

        agg_results.append(result)

    df_agg = pd.DataFrame(agg_results)

    # Save aggregated results
    df_agg.to_csv(output_path / 'headline_summary.csv', index=False)

    # Generate formatted tables
    print("\n" + "=" * 100)
    print("HEADLINE RESULTS SUMMARY")
    print("=" * 100)

    # Accuracy table
    print("\n--- ACCURACY ---")
    print(f"{'Method':<30} {'L2 Error':<20} {'Div RMS':<20} {'n_runs':<8}")
    print("-" * 80)
    for _, row in df_agg.iterrows():
        l2_str = f"{row.get('l2_error_mean', np.nan):.4f} +/- {row.get('l2_error_std', np.nan):.4f}"
        div_str = f"{row.get('div_rms_mean', np.nan):.2e} +/- {row.get('div_rms_std', np.nan):.2e}"
        print(f"{row['method']:<30} {l2_str:<20} {div_str:<20} {row['n_runs']:<8}")

    # Cost table
    print("\n--- COST VS BENEFIT ---")
    print(f"{'Method':<30} {'Params':<12} {'Train (s)':<15} {'Infer (ms)':<15} {'L2 Error':<12}")
    print("-" * 90)
    for _, row in df_agg.iterrows():
        params_str = f"{row.get('n_params_mean', np.nan)/1e6:.2f}M"
        train_str = f"{row.get('train_time_s_mean', np.nan):.1f}"
        infer_str = f"{row.get('inference_time_ms_mean', np.nan):.2f}"
        l2_str = f"{row.get('l2_error_mean', np.nan):.4f}"
        print(f"{row['method']:<30} {params_str:<12} {train_str:<15} {infer_str:<15} {l2_str:<12}")

    print("=" * 100)

    # Wall metrics if available
    if 'wall_vel_mean' in df_agg.columns:
        print("\n--- WALL METRICS ---")
        print(f"{'Method':<30} {'Wall Vel RMS':<20}")
        print("-" * 50)
        for _, row in df_agg.iterrows():
            if pd.notna(row.get('wall_vel_mean')):
                wall_str = f"{row['wall_vel_mean']:.4f} +/- {row.get('wall_vel_std', 0):.4f}"
                print(f"{row['method']:<30} {wall_str:<20}")

    return {'summary': df_agg}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run headline experiments')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--epochs-fno', type=int, default=100)
    parser.add_argument('--epochs-deeponet', type=int, default=150)
    parser.add_argument('--output', type=str, default='experiments/headline')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--fno-data', type=str, default='data/cfd_divfree.npz')
    parser.add_argument('--deeponet-data', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--skip-fno', action='store_true')
    parser.add_argument('--skip-deeponet', action='store_true')
    parser.add_argument('--quick', action='store_true', help='Quick test with 1 seed, fewer epochs')
    args = parser.parse_args()

    if args.quick:
        config = HeadlineExperimentConfig(
            n_seeds=1,
            n_epochs_fno=20,
            n_epochs_deeponet=30,
            fno_data_path=args.fno_data,
            deeponet_data_path=args.deeponet_data,
            output_dir=args.output,
        )
    else:
        config = HeadlineExperimentConfig(
            n_seeds=args.seeds,
            n_epochs_fno=args.epochs_fno,
            n_epochs_deeponet=args.epochs_deeponet,
            fno_data_path=args.fno_data,
            deeponet_data_path=args.deeponet_data,
            output_dir=args.output,
        )

    df = run_all_headline_experiments(
        config,
        device=args.device,
        skip_fno=args.skip_fno,
        skip_deeponet=args.skip_deeponet,
    )

    output_path = Path(args.output)
    tables = generate_summary_tables(df, output_path)

    print(f"\nResults saved to {args.output}/")
