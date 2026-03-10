#!/usr/bin/env python3
"""
Main entry point for PCGNO experiments.

Usage:
    # Generate data first
    python run_experiment.py --mode generate --n_samples 500

    # Run full comparison
    python run_experiment.py --mode comparison --epochs 100

    # Run single experiment
    python run_experiment.py --mode single --loss projection_reg --epochs 50

    # Run lambda sweep for projection_reg
    python run_experiment.py --mode sweep --epochs 50
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='PCGNO Experiments')
    parser.add_argument('--mode', choices=['single', 'comparison', 'generate', 'sweep'],
                        default='comparison', help='Experiment mode')

    # Data generation
    parser.add_argument('--n_samples', type=int, default=500,
                        help='Number of samples to generate')
    parser.add_argument('--resolution', type=int, nargs=2, default=[128, 32],
                        help='Grid resolution (x, y)')

    # Training
    parser.add_argument('--model', type=str, default='fno',
                        choices=['fno', 'unet', 'mlp'])
    parser.add_argument('--loss', type=str, default='data_only',
                        choices=['data_only', 'strong_physics', 'weak_physics',
                                 'projection', 'projection_reg'])
    parser.add_argument('--lambda_proj', type=float, default=0.001,
                        help='Lambda for projection regularizer')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)

    # Paths
    parser.add_argument('--data_dir', type=str, default='data/channel')
    parser.add_argument('--output_dir', type=str, default='experiments/results')
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    if args.mode == 'generate':
        from data.simple_channel import generate_channel_dataset

        output_path = f'{args.data_dir}/channel_dataset.npz'
        print(f"Generating {args.n_samples} samples...")
        generate_channel_dataset(
            output_path=output_path,
            n_samples=args.n_samples,
            resolution=tuple(args.resolution),
        )
        print(f"Saved to {output_path}")

    elif args.mode == 'single':
        from experiments.trainer import ExperimentConfig, Trainer

        config = ExperimentConfig(
            model_name=args.model,
            loss_type=args.loss,
            lambda_proj=args.lambda_proj,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            n_epochs=args.epochs,
            data_path=f'{args.data_dir}/channel_dataset.npz',
            output_dir=args.output_dir,
            experiment_name=f'{args.model}_{args.loss}',
        )

        trainer = Trainer(config, device=args.device)
        results = trainer.train()

        print("\nFinal Results:")
        for k, v in results['final_metrics'].items():
            print(f"  {k}: {v:.4f}")

    elif args.mode == 'comparison':
        from experiments.trainer import run_comparison

        data_path = f'{args.data_dir}/channel_dataset.npz'

        # Check if data exists
        if not Path(data_path).exists():
            print(f"Data not found at {data_path}")
            print("Generating data first...")
            from data.simple_channel import generate_channel_dataset
            generate_channel_dataset(
                output_path=data_path,
                n_samples=args.n_samples,
                resolution=tuple(args.resolution),
            )

        run_comparison(
            data_path=data_path,
            output_dir=args.output_dir,
            n_epochs=args.epochs,
            device=args.device,
            model_name=args.model,
        )

    elif args.mode == 'sweep':
        from experiments.trainer import ExperimentConfig, Trainer

        data_path = f'{args.data_dir}/channel_dataset.npz'

        # Check if data exists
        if not Path(data_path).exists():
            print(f"Data not found at {data_path}, generate first with --mode generate")
            return

        print("Running lambda sweep for projection_reg...")
        results = {}

        for lp in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]:
            print(f"\n=== lambda_proj = {lp} ===")
            config = ExperimentConfig(
                model_name=args.model,
                loss_type='projection_reg',
                lambda_proj=lp,
                n_epochs=args.epochs,
                data_path=data_path,
                output_dir=f'{args.output_dir}/lambda_sweep',
                experiment_name=f'proj_reg_{lp}',
            )
            trainer = Trainer(config, device=args.device)
            r = trainer.train()
            m = r['final_metrics']
            results[lp] = (m['l2_error'], m['div_rms'])
            print(f"  L2: {m['l2_error']:.4f}, Div: {m['div_rms']:.2e}")

        print("\n=== SUMMARY ===")
        print("lambda_proj | L2 Error | Div RMS")
        print("-" * 40)
        for lp, (l2, div) in sorted(results.items()):
            print(f"{lp:10} | {l2:.4f}   | {div:.2e}")


if __name__ == '__main__':
    main()
