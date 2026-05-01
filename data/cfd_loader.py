"""
Loader for cfd-ml-surrogate OpenFOAM data.

Converts unstructured mesh data to regular grid for neural operator training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.interpolate import griddata
from pathlib import Path
from typing import Tuple, Optional


def load_cfd_data(
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
) -> dict:
    """Load the CFD dataset."""
    data = np.load(data_path, allow_pickle=True)
    return {k: data[k] for k in data.keys()}


def interpolate_to_grid(
    coords: np.ndarray,
    field: np.ndarray,
    grid_resolution: Tuple[int, int] = (128, 32),
    method: str = 'linear',
) -> np.ndarray:
    """
    Interpolate unstructured field to regular grid.

    Args:
        coords: (N, 2) point coordinates
        field: (M, N) field values for M samples
        grid_resolution: (nx, ny) output grid size
        method: interpolation method ('linear', 'cubic', 'nearest')

    Returns:
        field_grid: (M, nx, ny) interpolated field
    """
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()

    # Create regular grid
    x_grid = np.linspace(x_min, x_max, grid_resolution[0])
    y_grid = np.linspace(y_min, y_max, grid_resolution[1])
    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    grid_points = np.stack([X.ravel(), Y.ravel()], axis=1)

    # Interpolate each sample
    n_samples = field.shape[0]
    field_grid = np.zeros((n_samples, *grid_resolution), dtype=np.float32)

    for i in range(n_samples):
        interpolated = griddata(coords, field[i], grid_points, method=method, fill_value=0.0)
        field_grid[i] = interpolated.reshape(grid_resolution)

    return field_grid


class CFDDataset(Dataset):
    """
    PyTorch dataset for CFD stenosis data interpolated to regular grid.
    """

    def __init__(
        self,
        data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
        split: str = 'train',
        grid_resolution: Tuple[int, int] = (128, 32),
        normalize: bool = True,
        cache_path: Optional[str] = None,
    ):
        self.split = split
        self.grid_resolution = grid_resolution
        self.normalize = normalize

        # Check for cached interpolated data
        if cache_path and Path(cache_path).exists():
            print(f"Loading cached data from {cache_path}")
            cached = np.load(cache_path)
            self.Ux = cached['Ux']
            self.Uy = cached['Uy']
            self.P = cached['P']
            self.params = cached['params']
            self.x_grid = cached['x_grid']
            self.y_grid = cached['y_grid']
        else:
            # Load and interpolate
            data = load_cfd_data(data_path)

            prefix = 'train_' if split == 'train' else 'test_'
            coords = data['coords']

            print(f"Interpolating {split} data to {grid_resolution} grid...")
            self.Ux = interpolate_to_grid(coords, data[f'{prefix}Ux'], grid_resolution)
            self.Uy = interpolate_to_grid(coords, data[f'{prefix}Uy'], grid_resolution)
            self.P = interpolate_to_grid(coords, data[f'{prefix}P'], grid_resolution)
            self.params = data[f'{prefix}X_params']

            # Store grid info
            x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
            y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
            self.x_grid = np.linspace(x_min, x_max, grid_resolution[0])
            self.y_grid = np.linspace(y_min, y_max, grid_resolution[1])

            # Cache if path provided
            if cache_path:
                np.savez(cache_path,
                         Ux=self.Ux, Uy=self.Uy, P=self.P,
                         params=self.params,
                         x_grid=self.x_grid, y_grid=self.y_grid)
                print(f"Cached to {cache_path}")

        # Normalization stats
        if normalize:
            self.Ux_mean = self.Ux.mean()
            self.Ux_std = self.Ux.std()
            self.Uy_mean = self.Uy.mean()
            self.Uy_std = self.Uy.std()
            self.P_mean = self.P.mean()
            self.P_std = self.P.std()

        # Create coordinate grids for input
        X, Y = np.meshgrid(self.x_grid, self.y_grid, indexing='ij')
        self.X_norm = (X - X.mean()) / X.std()
        self.Y_norm = (Y - Y.mean()) / Y.std()

        print(f"Loaded {len(self)} {split} samples, grid shape: {self.Ux.shape[1:]}")

    def __len__(self):
        return len(self.Ux)

    def __getitem__(self, idx):
        # Get fields
        ux = self.Ux[idx]
        uy = self.Uy[idx]
        p = self.P[idx]
        params = self.params[idx]

        # Normalize if requested
        if self.normalize:
            ux = (ux - self.Ux_mean) / (self.Ux_std + 1e-8)
            uy = (uy - self.Uy_mean) / (self.Uy_std + 1e-8)
            p = (p - self.P_mean) / (self.P_std + 1e-8)

        # Build input: (x, y, severity, Re, Wo, ...)
        # Simplified: just use (x, y, severity, Re)
        severity = params[0]  # stenosis severity
        Re = params[3]  # Reynolds number

        severity_grid = np.full_like(self.X_norm, severity / 100)  # Normalize to ~0-1
        Re_grid = np.full_like(self.X_norm, Re / 1000)  # Normalize to ~0-1

        input_tensor = np.stack([self.X_norm, self.Y_norm, severity_grid, Re_grid], axis=0)
        target_tensor = np.stack([ux, uy, p], axis=0)

        return {
            'input': torch.tensor(input_tensor, dtype=torch.float32),
            'target': torch.tensor(target_tensor, dtype=torch.float32),
            'params': torch.tensor(params, dtype=torch.float32),
        }


def create_divergence_free_cfd_dataset(
    input_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
    output_path: str = '/home/mchi4jw4/GitHub/pcgno/data/cfd_divfree.npz',
    grid_resolution: Tuple[int, int] = (128, 32),
):
    """
    Create divergence-free version of CFD dataset by projecting velocities.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.helmholtz import HelmholtzProjection

    # Load and interpolate
    data = load_cfd_data(input_path)
    coords = data['coords']

    print("Processing training data...")
    train_Ux = interpolate_to_grid(coords, data['train_Ux'], grid_resolution)
    train_Uy = interpolate_to_grid(coords, data['train_Uy'], grid_resolution)
    train_P = interpolate_to_grid(coords, data['train_P'], grid_resolution)

    print("Processing test data...")
    test_Ux = interpolate_to_grid(coords, data['test_Ux'], grid_resolution)
    test_Uy = interpolate_to_grid(coords, data['test_Uy'], grid_resolution)
    test_P = interpolate_to_grid(coords, data['test_P'], grid_resolution)

    # Project to divergence-free
    proj = HelmholtzProjection(resolution_hw=grid_resolution)

    print("Projecting training velocities to divergence-free...")
    train_Ux_proj = np.zeros_like(train_Ux)
    train_Uy_proj = np.zeros_like(train_Uy)
    for i in range(len(train_Ux)):
        vel = torch.tensor(np.stack([train_Ux[i], train_Uy[i]]), dtype=torch.float32).unsqueeze(0)
        vel_proj = proj(vel).squeeze().numpy()
        train_Ux_proj[i] = vel_proj[0]
        train_Uy_proj[i] = vel_proj[1]

    print("Projecting test velocities to divergence-free...")
    test_Ux_proj = np.zeros_like(test_Ux)
    test_Uy_proj = np.zeros_like(test_Uy)
    for i in range(len(test_Ux)):
        vel = torch.tensor(np.stack([test_Ux[i], test_Uy[i]]), dtype=torch.float32).unsqueeze(0)
        vel_proj = proj(vel).squeeze().numpy()
        test_Ux_proj[i] = vel_proj[0]
        test_Uy_proj[i] = vel_proj[1]

    # Save
    np.savez(output_path,
             train_Ux=train_Ux_proj, train_Uy=train_Uy_proj, train_P=train_P,
             train_params=data['train_X_params'],
             test_Ux=test_Ux_proj, test_Uy=test_Uy_proj, test_P=test_P,
             test_params=data['test_X_params'],
             x_grid=np.linspace(coords[:, 0].min(), coords[:, 0].max(), grid_resolution[0]),
             y_grid=np.linspace(coords[:, 1].min(), coords[:, 1].max(), grid_resolution[1]),
             grid_resolution=grid_resolution)

    print(f"Saved divergence-free dataset to {output_path}")


if __name__ == '__main__':
    # Test loading
    print("Testing CFD data loader...")
    dataset = CFDDataset(split='train', grid_resolution=(128, 32))
    sample = dataset[0]
    print(f"Input shape: {sample['input'].shape}")
    print(f"Target shape: {sample['target'].shape}")

    # Check divergence of original data
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.metrics import divergence_2d_spectral

    divs = []
    for i in range(min(100, len(dataset))):
        target = dataset[i]['target']
        div = divergence_2d_spectral(target[0:1].unsqueeze(0), target[1:2].unsqueeze(0))
        divs.append(div.pow(2).mean().sqrt().item())

    print(f"\nOriginal CFD data divergence RMS: {np.mean(divs):.4f} +/- {np.std(divs):.4f}")
