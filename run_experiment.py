#!/usr/bin/env python3
"""
Main entry point for PCGNO experiments.

Usage:
    # Generate data first
    python data/channel_generator.py --n_samples 100

    # Run full comparison
    python run_experiment.py --mode comparison --epochs 100

    # Run single experiment
    python run_experiment.py --mode single --loss weak_physics --epochs 50
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='PCGNO Experiments')
    parser.add_argument('--mode', choices=['single', 'comparison', 'generate'],
                        default='comparison', help='Experiment mode')

    # Data generation
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of samples to generate')
    parser.add_argument('--resolution', type=int, nargs=2, default=[128, 32],
                        help='Grid resolution (x, y)')

    # Training
    parser.add_argument('--model', type=str, default='fno',
                        choices=['fno', 'unet', 'mlp'])
    parser.add_argument('--loss', type=str, default='data_only',
                        choices=['data_only', 'strong_physics', 'weak_physics', 'projection'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)

    # Paths
    parser.add_argument('--data_dir', type=str, default='data/channel')
    parser.add_argument('--output_dir', type=str, default='experiments/results')
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    if args.mode == 'generate':
        from data.channel_generator import generate_dataset

        print(f"Generating {args.n_samples} samples...")
        generate_dataset(
            n_samples=args.n_samples,
            resolution=tuple(args.resolution),
            output_dir=args.data_dir,
        )
        print("Done.")

    elif args.mode == 'single':
        from experiments.trainer import ExperimentConfig, Trainer

        config = ExperimentConfig(
            model_name=args.model,
            loss_type=args.loss,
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
            from data.channel_generator import generate_dataset
            generate_dataset(
                n_samples=args.n_samples,
                resolution=tuple(args.resolution),
                output_dir=args.data_dir,
            )

        run_comparison(
            data_path=data_path,
            output_dir=args.output_dir,
            n_epochs=args.epochs,
            device=args.device,
        )


if __name__ == '__main__':
    main()
