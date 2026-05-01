"""
Data loader for stenosis CFD data from cfd-ml-surrogate project.

Converts unstructured mesh data to regular grid for FNO/Helmholtz.
"""

import numpy as np
from scipy.interpolate import griddata
from pathlib import Path
from typing import Tuple, Optional


def load_stenosis_data(
    data_path: str,
    resolution: Tuple[int, int] = (128, 32),
    split: str = 'train',
    normalize: bool = True,
) -> dict:
    """
    Load stenosis CFD data and interpolate to regular grid.

    Args:
        data_path: Path to field_dataset_100cases.npz
        resolution: Target grid resolution (nx, ny)
        split: 'train' or 'test'
        normalize: Whether to normalize fields

    Returns:
        Dictionary with interpolated fields and parameters
    """
    data = np.load(data_path, allow_pickle=True)

    coords = data['coords']  # (n_nodes, 2)

    prefix = f'{split}_'
    Ux = data[f'{prefix}Ux']  # (n_samples, n_nodes)
    Uy = data[f'{prefix}Uy']
    P = data[f'{prefix}P']
    params = data[f'{prefix}X_params']  # (n_samples, 9)

    n_samples = Ux.shape[0]
    nx, ny = resolution

    # Create regular grid
    x = np.linspace(coords[:, 0].min(), coords[:, 0].max(), nx)
    y = np.linspace(coords[:, 1].min(), coords[:, 1].max(), ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Interpolate all samples
    Ux_grid = np.zeros((n_samples, nx, ny), dtype=np.float32)
    Uy_grid = np.zeros((n_samples, nx, ny), dtype=np.float32)
    P_grid = np.zeros((n_samples, nx, ny), dtype=np.float32)

    print(f"Interpolating {n_samples} samples to {resolution} grid...")
    for i in range(n_samples):
        if i % 100 == 0:
            print(f"  {i}/{n_samples}")
        Ux_grid[i] = griddata(coords, Ux[i], (X, Y), method='cubic', fill_value=0)
        Uy_grid[i] = griddata(coords, Uy[i], (X, Y), method='cubic', fill_value=0)
        P_grid[i] = griddata(coords, P[i], (X, Y), method='cubic', fill_value=0)

    # Normalize if requested
    if normalize:
        Ux_mean, Ux_std = Ux_grid.mean(), Ux_grid.std()
        Uy_mean, Uy_std = Uy_grid.mean(), Uy_grid.std()
        P_mean, P_std = P_grid.mean(), P_grid.std()

        Ux_grid = (Ux_grid - Ux_mean) / (Ux_std + 1e-8)
        Uy_grid = (Uy_grid - Uy_mean) / (Uy_std + 1e-8)
        P_grid = (P_grid - P_mean) / (P_std + 1e-8)

        norm_stats = {
            'Ux_mean': Ux_mean, 'Ux_std': Ux_std,
            'Uy_mean': Uy_mean, 'Uy_std': Uy_std,
            'P_mean': P_mean, 'P_std': P_std,
        }
    else:
        norm_stats = None

    # Feature names for parameters
    feature_names = data['feature_names']  # ['severity', 'Ls_star', 'xs_star', 'Re', 'Wo', 'A1', 'A2', 'A3', 'A4']

    return {
        'Ux': Ux_grid,
        'Uy': Uy_grid,
        'P': P_grid,
        'params': params,
        'feature_names': feature_names,
        'grid_x': x,
        'grid_y': y,
        'norm_stats': norm_stats,
    }


def convert_to_pcgno_format(
    source_path: str,
    output_path: str,
    resolution: Tuple[int, int] = (128, 32),
):
    """
    Convert cfd-ml-surrogate data to PCGNO dataset format.

    Args:
        source_path: Path to field_dataset_100cases.npz
        output_path: Output path for PCGNO-compatible dataset
    """
    # Load and interpolate both splits
    train_data = load_stenosis_data(source_path, resolution, 'train', normalize=False)
    test_data = load_stenosis_data(source_path, resolution, 'test', normalize=False)

    # Combine for global normalization
    all_Ux = np.concatenate([train_data['Ux'], test_data['Ux']])
    all_Uy = np.concatenate([train_data['Uy'], test_data['Uy']])
    all_P = np.concatenate([train_data['P'], test_data['P']])

    # Compute global stats
    Ux_mean, Ux_std = all_Ux.mean(), all_Ux.std()
    Uy_mean, Uy_std = all_Uy.mean(), all_Uy.std()
    P_mean, P_std = all_P.mean(), all_P.std()

    # Normalize
    train_Ux = (train_data['Ux'] - Ux_mean) / (Ux_std + 1e-8)
    train_Uy = (train_data['Uy'] - Uy_mean) / (Uy_std + 1e-8)
    train_P = (train_data['P'] - P_mean) / (P_std + 1e-8)

    test_Ux = (test_data['Ux'] - Ux_mean) / (Ux_std + 1e-8)
    test_Uy = (test_data['Uy'] - Uy_mean) / (Uy_std + 1e-8)
    test_P = (test_data['P'] - P_mean) / (P_std + 1e-8)

    # Create samples in PCGNO format
    # Each sample: {'fields': {'u': ..., 'v': ..., 'p': ...}, 'params': {...}, 'mask': ...}

    def create_samples(Ux, Uy, P, params, feature_names):
        samples = []
        for i in range(len(Ux)):
            sample = {
                'fields': {
                    'u': Ux[i],
                    'v': Uy[i],
                    'p': P[i],
                },
                'params': {name: float(params[i, j]) for j, name in enumerate(feature_names)},
                'mask': np.ones_like(Ux[i]),  # All valid
            }
            samples.append(sample)
        return samples

    train_samples = create_samples(train_Ux, train_Uy, train_P, train_data['params'], train_data['feature_names'])
    test_samples = create_samples(test_Ux, test_Uy, test_P, test_data['params'], test_data['feature_names'])

    # Save
    np.savez(
        output_path,
        train_samples=train_samples,
        test_samples=test_samples,
        grid_x=train_data['grid_x'],
        grid_y=train_data['grid_y'],
        norm_stats={
            'Ux_mean': Ux_mean, 'Ux_std': Ux_std,
            'Uy_mean': Uy_mean, 'Uy_std': Uy_std,
            'P_mean': P_mean, 'P_std': P_std,
        },
    )

    print(f"Saved {len(train_samples)} train + {len(test_samples)} test samples to {output_path}")
    print(f"Grid resolution: {resolution}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--output', type=str, default='data/stenosis/stenosis_dataset.npz')
    parser.add_argument('--resolution', type=int, nargs=2, default=[128, 32])
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    convert_to_pcgno_format(args.source, args.output, tuple(args.resolution))
