#!/usr/bin/env python3
"""
Download FNO benchmark datasets from Zenodo.

Datasets:
- 2D Navier-Stokes (vorticity): Primary benchmark
- Darcy Flow: Secondary benchmark
"""

import os
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def download_navier_stokes():
    """Download 2D NS dataset via neuralop (auto-downloads from Zenodo)."""
    try:
        from neuralop.data.datasets import load_navier_stokes_pt

        data_dir = Path(__file__).parent.parent / 'data' / 'navier_stokes'
        data_dir.mkdir(parents=True, exist_ok=True)

        print("Downloading 2D Navier-Stokes dataset...")
        print("This will download from Zenodo (https://zenodo.org/records/12825163)")
        print(f"Data will be saved to: {data_dir}")

        # Load triggers download if not present
        train_loader, test_loader, data_processor = load_navier_stokes_pt(
            n_train=1000,
            n_test=200,
            batch_size=32,
            train_resolution=64,
            test_resolutions=[64],
            download=True,
        )

        print(f"Downloaded successfully!")
        print(f"Train batches: {len(train_loader)}")
        print(f"Test batches: {len(test_loader)}")

        return train_loader, test_loader, data_processor

    except ImportError:
        print("neuralop not installed. Install with:")
        print("  pip install neuralop")
        print("\nOr download manually from:")
        print("  https://zenodo.org/records/12825163")
        print("  - nsforcing_128.tgz (1.5 GB, downsampled)")
        print("  - nsforcing_1024.tgz (15.4 GB, original)")
        return None


def download_darcy():
    """Download 2D Darcy Flow dataset."""
    try:
        from neuralop.data.datasets import load_darcy_flow_small

        print("Downloading 2D Darcy Flow dataset...")
        train_loader, test_loader, data_processor = load_darcy_flow_small(
            n_train=1000,
            n_test=200,
            batch_size=32,
            train_resolution=16,
            test_resolutions=[16, 32],
            download=True,
        )
        print("Downloaded successfully!")
        return train_loader, test_loader, data_processor

    except ImportError:
        print("neuralop not installed.")
        return None


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Download FNO benchmark datasets')
    parser.add_argument('--dataset', choices=['ns', 'darcy', 'all'], default='ns',
                        help='Which dataset to download')
    args = parser.parse_args()

    if args.dataset in ['ns', 'all']:
        download_navier_stokes()

    if args.dataset in ['darcy', 'all']:
        download_darcy()
