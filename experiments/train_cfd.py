"""
Training script for CFD stenosis data experiments.

Compares incompressibility enforcement methods on real OpenFOAM CFD data.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from dataclasses import dataclass
from typing import Dict
import json
import time


@dataclass
class CFDExperimentConfig:
    """Configuration for CFD experiment."""
    model_name: str = 'fno'
    loss_type: str = 'data_only'  # data_only, projection, projection_reg
    lambda_proj: float = 0.001

    # BC loss options
    use_bc_loss: bool = False
    lambda_bc: float = 0.1

    batch_size: int = 32
    learning_rate: float = 1e-3
    n_epochs: int = 100
    weight_decay: float = 1e-4

    data_path: str = 'data/cfd_divfree.npz'
    output_dir: str = 'experiments/cfd'
    experiment_name: str = 'default'


class CFDDataset(torch.utils.data.Dataset):
    """Simple CFD dataset from pre-processed npz."""

    def __init__(self, data_path: str, split: str = 'train', norm_stats: Dict = None):
        data = np.load(data_path)

        prefix = 'train_' if split == 'train' else 'test_'
        self.Ux = data[f'{prefix}Ux']
        self.Uy = data[f'{prefix}Uy']
        self.P = data[f'{prefix}P']
        self.params = data[f'{prefix}params']
        # Phases optional (for steady-state data)
        if f'{prefix}phases' in data:
            self.phases = data[f'{prefix}phases']
        else:
            self.phases = np.zeros(len(self.Ux))  # No phase variation
        self.x_grid = data['x_grid']
        self.y_grid = data['y_grid']

        # Create normalized coordinate grids
        H, W = self.Ux.shape[1:]
        X, Y = np.meshgrid(self.x_grid, self.y_grid, indexing='ij')
        self.X_norm = (X - X.mean()) / X.std()
        self.Y_norm = (Y - Y.mean()) / Y.std()

        # Normalization stats - use provided stats (from training set) or compute
        if norm_stats is not None:
            self.Ux_mean = norm_stats['Ux_mean']
            self.Ux_std = norm_stats['Ux_std']
            self.Uy_mean = norm_stats['Uy_mean']
            self.Uy_std = norm_stats['Uy_std']
            self.P_mean = norm_stats['P_mean']
            self.P_std = norm_stats['P_std']
        else:
            self.Ux_mean = self.Ux.mean()
            self.Ux_std = self.Ux.std()
            self.Uy_mean = self.Uy.mean()
            self.Uy_std = self.Uy.std()
            self.P_mean = self.P.mean()
            self.P_std = self.P.std()

    def get_norm_stats(self) -> Dict:
        """Return normalization statistics for use by test set."""
        return {
            'Ux_mean': self.Ux_mean, 'Ux_std': self.Ux_std,
            'Uy_mean': self.Uy_mean, 'Uy_std': self.Uy_std,
            'P_mean': self.P_mean, 'P_std': self.P_std,
        }

    def __len__(self):
        return len(self.Ux)

    def __getitem__(self, idx):
        # Get and normalize fields
        ux = (self.Ux[idx] - self.Ux_mean) / (self.Ux_std + 1e-8)
        uy = (self.Uy[idx] - self.Uy_mean) / (self.Uy_std + 1e-8)
        p = (self.P[idx] - self.P_mean) / (self.P_std + 1e-8)

        params = self.params[idx]
        # Normalize all 9 parameters using known statistics
        # [severity, Ls_star, xs_star, Re, Wo, A1, A2, A3, A4]
        param_means = np.array([0.66, 3.3, 10.7, 971, 7.9, 0.51, 0.20, 0.10, 0.05])
        param_stds = np.array([0.16, 1.81, 4.42, 488, 2.2, 0.17, 0.11, 0.06, 0.03])
        params_norm = (params - param_means) / (param_stds + 1e-8)

        # Phase with sinusoidal encoding (periodic)
        phase = self.phases[idx]
        phase_sin = np.sin(2 * np.pi * phase)
        phase_cos = np.cos(2 * np.pi * phase)

        # Input: (x, y, 9 parameters, sin_phase, cos_phase) = 13 channels
        input_channels = [self.X_norm, self.Y_norm]
        for i in range(9):
            param_grid = np.full_like(self.X_norm, params_norm[i], dtype=np.float32)
            input_channels.append(param_grid)
        input_channels.append(np.full_like(self.X_norm, phase_sin, dtype=np.float32))
        input_channels.append(np.full_like(self.X_norm, phase_cos, dtype=np.float32))

        input_tensor = np.stack(input_channels, axis=0)
        target_tensor = np.stack([ux, uy, p], axis=0)

        return {
            'input': torch.tensor(input_tensor, dtype=torch.float32),
            'target': torch.tensor(target_tensor, dtype=torch.float32),
        }


class CFDTrainer:
    """Trainer for CFD data experiments."""

    def __init__(self, config: CFDExperimentConfig, device: str = 'cuda'):
        self.config = config
        self.device = device if torch.cuda.is_available() else 'cpu'

        self.output_path = Path(config.output_dir) / config.experiment_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        self._setup_data()
        self._setup_model()
        self._setup_loss()
        self._setup_optimizer()

    def _setup_data(self):
        c = self.config
        self.train_dataset = CFDDataset(c.data_path, 'train')
        # Use training set normalization stats for test set
        self.test_dataset = CFDDataset(c.data_path, 'test',
                                        norm_stats=self.train_dataset.get_norm_stats())

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=c.batch_size, shuffle=True, num_workers=4
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=c.batch_size, shuffle=False, num_workers=4
        )

        print(f"Loaded {len(self.train_dataset)} train, {len(self.test_dataset)} test samples")

    def _setup_model(self):
        from models.baseline import get_model

        sample = self.train_dataset[0]
        H, W = sample['target'].shape[1:]

        kwargs = {
            'fno': {'in_channels': 13, 'out_channels': 3, 'modes1': 24, 'modes2': 8, 'width': 64},
            'unet': {'in_channels': 13, 'out_channels': 3},
        }[self.config.model_name]

        self.model = get_model(self.config.model_name, **kwargs).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model: {self.config.model_name} with {n_params:,} parameters")

    def _setup_loss(self):
        from models.helmholtz import HelmholtzProjection
        from models.wall_metrics import WallMetrics

        sample = self.train_dataset[0]
        H, W = sample['target'].shape[1:]

        self.data_loss = nn.MSELoss()
        self.projection = None
        self.use_projection_reg = False

        if self.config.loss_type in ['projection', 'projection_reg']:
            self.projection = HelmholtzProjection(resolution_hw=(H, W)).to(self.device)
            if self.config.loss_type == 'projection_reg':
                self.use_projection_reg = True

        # BC loss: mask-based boundary detection (robust to orientation)
        self.use_bc_loss = self.config.use_bc_loss
        self.wall_metrics = None
        if self.use_bc_loss:
            # Get coordinate grid from sample input (first two channels are x, y)
            coords = sample['input'][:2]  # (2, H, W)
            self.wall_metrics = WallMetrics.from_coordinates(
                coords, resolution_hw=(H, W), wall_y_threshold=0.05
            )
            self.wall_metrics = self.wall_metrics.to(self.device)
            n_wall = self.wall_metrics.wall_mask.sum().item()
            print(f"BC loss enabled: lambda_bc={self.config.lambda_bc}, {n_wall} wall points")

    def _setup_optimizer(self):
        c = self.config
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=c.learning_rate,
            weight_decay=c.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=c.n_epochs
        )

    def compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        c = self.config
        losses = {}

        if self.use_projection_reg and self.projection is not None:
            pred_vel = pred[:, :2]
            pred_vel_proj = self.projection(pred_vel)

            # Data loss on raw prediction
            data_loss = self.data_loss(pred, target)

            # Projection regularizer
            proj_reg = ((pred_vel - pred_vel_proj) ** 2).mean()
            losses['proj_reg'] = proj_reg

            total = data_loss + c.lambda_proj * proj_reg

        elif self.projection is not None:
            # Hard projection
            pred_vel = pred[:, :2]
            pred_vel_proj = self.projection(pred_vel)
            pred_proj = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)
            data_loss = self.data_loss(pred_proj, target)
            total = data_loss
        else:
            data_loss = self.data_loss(pred, target)
            total = data_loss

        # BC loss: penalize velocity at wall (mask-based, robust to orientation)
        if self.use_bc_loss and self.wall_metrics is not None:
            # Use wall_metrics for geometry-robust BC enforcement
            wall_vel_rms = self.wall_metrics.wall_velocity_norm(pred[:, :2])
            bc_loss = (wall_vel_rms ** 2).mean()
            losses['bc_loss'] = bc_loss
            total = total + c.lambda_bc * bc_loss

        losses['data_loss'] = data_loss
        losses['total_loss'] = total
        return losses

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_losses = {}

        for batch in self.train_loader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(inputs)
            losses = self.compute_loss(pred, targets)

            losses['total_loss'].backward()
            self.optimizer.step()

            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()

        n_batches = len(self.train_loader)
        return {k: v / n_batches for k, v in epoch_losses.items()}

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        from models.metrics import divergence_2d_spectral

        self.model.eval()
        l2_errors, div_rms_list = [], []

        for batch in self.test_loader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)

            pred = self.model(inputs)

            # Apply projection at inference if configured
            if self.projection is not None:
                pred_vel = pred[:, :2]
                pred_vel_proj = self.projection(pred_vel)
                pred = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)

            # L2 error (relative)
            l2 = ((pred - targets) ** 2).mean(dim=(1, 2, 3))
            target_norm = (targets ** 2).mean(dim=(1, 2, 3)) + 1e-8
            rel_l2 = (l2 / target_norm).sqrt()
            l2_errors.extend(rel_l2.cpu().numpy())

            # Divergence
            for i in range(pred.shape[0]):
                div = divergence_2d_spectral(
                    pred[i, 0:1].unsqueeze(0),
                    pred[i, 1:2].unsqueeze(0)
                )
                div_rms = div.pow(2).mean().sqrt().item()
                div_rms_list.append(div_rms)

        return {
            'l2_error': float(np.mean(l2_errors)),
            'l2_std': float(np.std(l2_errors)),
            'div_rms': float(np.mean(div_rms_list)),
            'div_std': float(np.std(div_rms_list)),
        }

    def train(self) -> Dict:
        c = self.config
        history = {'train': [], 'test': []}

        print(f"\nTraining {c.experiment_name}")
        print(f"  Model: {c.model_name}, Loss: {c.loss_type}")
        print(f"  Device: {self.device}")

        best_l2 = float('inf')
        start_time = time.time()

        for epoch in range(c.n_epochs):
            train_losses = self.train_epoch()
            self.scheduler.step()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                test_metrics = self.evaluate()

                print(f"Epoch {epoch+1}/{c.n_epochs}: "
                      f"loss={train_losses['total_loss']:.4e}, "
                      f"L2={test_metrics['l2_error']:.4f}, "
                      f"Div={test_metrics['div_rms']:.2e}")

                history['train'].append({'epoch': epoch + 1, **train_losses})
                history['test'].append({'epoch': epoch + 1, **test_metrics})

                if test_metrics['l2_error'] < best_l2:
                    best_l2 = test_metrics['l2_error']
                    torch.save(self.model.state_dict(), self.output_path / 'best_model.pt')

        elapsed = time.time() - start_time
        print(f"Training complete in {elapsed:.1f}s")

        final_metrics = self.evaluate()
        final_metrics['training_time_s'] = elapsed

        results = {
            'config': {
                'model_name': c.model_name,
                'loss_type': c.loss_type,
                'lambda_proj': c.lambda_proj,
                'n_epochs': c.n_epochs,
            },
            'final_metrics': final_metrics,
            'history': history,
        }

        with open(self.output_path / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)

        return results


def run_cfd_comparison(
    data_path: str = 'data/cfd_divfree.npz',
    output_dir: str = 'experiments/cfd_comparison',
    n_epochs: int = 100,
    device: str = 'cuda',
    model_name: str = 'fno',
    include_pinn: bool = False,
):
    """Run full comparison on CFD data."""

    # (loss_type, lambda_proj, use_bc_loss, lambda_bc)
    configs = [
        ('data_only', 0.0, False, 0.0),
        ('projection', 0.0, False, 0.0),
        ('projection_reg', 0.001, False, 0.0),
    ]

    if include_pinn:
        configs.append(('projection_reg', 0.001, True, 0.5))  # + BC loss

    results = {}

    for loss_type, lambda_proj, use_bc, lambda_bc in configs:
        name = f'{model_name}_{loss_type}'
        if use_bc:
            name += '_bc'

        print(f"\n{'='*60}")
        print(f"Training: {name}")
        print(f"{'='*60}")

        config = CFDExperimentConfig(
            model_name=model_name,
            loss_type=loss_type,
            lambda_proj=lambda_proj,
            use_bc_loss=use_bc,
            lambda_bc=lambda_bc,
            data_path=data_path,
            output_dir=output_dir,
            experiment_name=name,
            n_epochs=n_epochs,
        )

        trainer = CFDTrainer(config, device=device)
        key = f'{loss_type}_bc' if use_bc else loss_type
        results[key] = trainer.train()

    # Print comparison table
    print("\n" + "=" * 70)
    print("CFD COMPARISON RESULTS")
    print("=" * 70)
    print(f"{'Method':<20} {'L2 Error':>15} {'Div RMS':>15} {'Time (s)':>12}")
    print("-" * 70)

    for loss_type, res in results.items():
        m = res['final_metrics']
        print(f"{loss_type:<20} {m['l2_error']:>12.4f} +/- {m['l2_std']:.4f} "
              f"{m['div_rms']:>12.2e} {m['training_time_s']:>12.1f}")

    print("=" * 70)

    with open(Path(output_dir) / 'comparison.json', 'w') as f:
        json.dump({k: v['final_metrics'] for k, v in results.items()}, f, indent=2)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/cfd_divfree.npz')
    parser.add_argument('--output', type=str, default='experiments/cfd_comparison')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--model', type=str, default='fno')
    parser.add_argument('--pinn', action='store_true', help='Include PINN BC variant')
    args = parser.parse_args()

    run_cfd_comparison(
        data_path=args.data,
        output_dir=args.output,
        n_epochs=args.epochs,
        device=args.device,
        model_name=args.model,
        include_pinn=args.pinn,
    )
