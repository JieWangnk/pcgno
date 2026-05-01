"""
Training script for DeepONet on unstructured CFD mesh.

Direct prediction on mesh points without interpolation to regular grid.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple
import json
import time


@dataclass
class DeepONetConfig:
    """Configuration for DeepONet experiment."""
    loss_type: str = 'data_only'  # data_only, projection_reg, pinn
    lambda_proj: float = 0.001
    n_neighbors: int = 12
    divergence_ridge: float = 1e-3
    divergence_weight_power: float = 1.0

    # Physics-informed options (PINN)
    use_wall_distance: bool = False  # Add wall distance as input feature
    use_bc_loss: bool = False        # No-slip + axisymmetry BC loss
    use_momentum_loss: bool = False  # N-S momentum residual (expensive)
    lambda_bc: float = 0.1           # BC loss weight
    lambda_axisym: float = 0.01      # Axisymmetry loss weight
    lambda_momentum: float = 0.001   # Momentum loss weight

    batch_size: int = 32
    learning_rate: float = 1e-3
    n_epochs: int = 200
    weight_decay: float = 1e-4

    # Model architecture
    embed_dim: int = 256
    num_frequencies: int = 64
    freq_scale: float = 10.0

    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz'
    output_dir: str = 'experiments/deeponet'
    experiment_name: str = 'default'


class UnstructuredCFDDataset(Dataset):
    """
    CFD dataset on unstructured mesh - no interpolation.

    Each sample contains:
    - params: (11,) - 9 physics params + 2 phase encoding
    - coords: (1280, 2) - mesh coordinates (shared)
    - fields: (1280, 3) - Ux, Uy, P at each mesh point
    """

    def __init__(self, data_path: str, split: str = 'train'):
        data = np.load(data_path, allow_pickle=True)

        prefix = 'train_' if split == 'train' else 'test_'

        # Load fields on original mesh
        self.Ux = data[f'{prefix}Ux']  # (N, 1280)
        self.Uy = data[f'{prefix}Uy']
        self.P = data[f'{prefix}P']
        self.params = data[f'{prefix}X_params']  # (N, 9)
        self.phases = data[f'{prefix}phases']    # (N,)

        # Shared coordinates (normalized)
        coords = data['coords_normalized']  # (1280, 2) already normalized
        self.coords = torch.tensor(coords, dtype=torch.float32)

        # Normalization statistics
        self.Ux_mean = float(data['Ux_mean'])
        self.Ux_std = float(data['Ux_std'])
        self.Uy_mean = float(data['Uy_mean'])
        self.Uy_std = float(data['Uy_std'])
        self.P_mean = float(data['P_mean'])
        self.P_std = float(data['P_std'])

        # Parameter normalization (from data)
        self.param_mean = data['feature_mean']  # (9,)
        self.param_std = data['feature_std']    # (9,)

        print(f"Loaded {len(self)} {split} samples on {self.coords.shape[0]} mesh points")

    def __len__(self):
        return len(self.Ux)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        # Normalize fields
        ux = (self.Ux[idx] - self.Ux_mean) / (self.Ux_std + 1e-8)
        uy = (self.Uy[idx] - self.Uy_mean) / (self.Uy_std + 1e-8)
        p = (self.P[idx] - self.P_mean) / (self.P_std + 1e-8)

        # Stack fields: (1280, 3)
        fields = np.stack([ux, uy, p], axis=-1)

        # Normalize parameters
        params = (self.params[idx] - self.param_mean) / (self.param_std + 1e-8)

        # Phase encoding (sinusoidal)
        phase = self.phases[idx]
        phase_sin = np.sin(2 * np.pi * phase)
        phase_cos = np.cos(2 * np.pi * phase)

        # Full parameter vector: (11,)
        full_params = np.concatenate([params, [phase_sin, phase_cos]])

        return {
            'params': torch.tensor(full_params, dtype=torch.float32),
            'fields': torch.tensor(fields, dtype=torch.float32),
        }


class DeepONetTrainer:
    """Trainer for DeepONet on unstructured mesh."""

    def __init__(self, config: DeepONetConfig, device: str = 'cuda'):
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
        self.train_dataset = UnstructuredCFDDataset(c.data_path, 'train')
        self.test_dataset = UnstructuredCFDDataset(c.data_path, 'test')

        # Coordinates are shared across all samples
        self.coords = self.train_dataset.coords.to(self.device)

        # Compute wall distance if needed
        self.wall_distance = None
        if c.use_wall_distance or c.use_bc_loss:
            from models.physics_losses import WallDistanceComputer
            wall_computer = WallDistanceComputer(self.coords.cpu())
            self.wall_distance = wall_computer.get_wall_distance().to(self.device)
            self.wall_mask = wall_computer.get_wall_mask().to(self.device)
            self.centerline_mask = wall_computer.get_centerline_mask().to(self.device)
            print(f"Wall distance computed: {self.wall_mask.sum()} wall, {self.centerline_mask.sum()} centerline points")

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=c.batch_size, shuffle=True, num_workers=4
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=c.batch_size, shuffle=False, num_workers=4
        )

    def _setup_model(self):
        from models.deeponet import DeepONet

        c = self.config
        self.model = DeepONet(
            param_dim=11,  # 9 params + 2 phase
            coord_dim=2,
            embed_dim=c.embed_dim,
            num_outputs=3,
            branch_hidden=[128, 256, 256],
            trunk_hidden=[128, 256, 256],
            num_frequencies=c.num_frequencies,
            freq_scale=c.freq_scale,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"DeepONet with {n_params:,} parameters")

    def _setup_loss(self):
        from models.pointcloud import PointCloudDivergenceLoss

        c = self.config
        self.use_projection_reg = c.loss_type in ['projection_reg', 'pinn']
        self.divergence_loss = PointCloudDivergenceLoss(
            coords=self.train_dataset.coords,
            n_neighbors=c.n_neighbors,
            ridge=c.divergence_ridge,
            weight_power=c.divergence_weight_power,
        ).to(self.device)

        # Physics-informed losses
        self.bc_loss = None
        self.axisym_loss = None
        self.momentum_loss = None

        if c.use_bc_loss:
            from models.physics_losses import NoSlipBCLoss, AxisymmetryBCLoss
            self.bc_loss = NoSlipBCLoss(self.train_dataset.coords).to(self.device)
            self.axisym_loss = AxisymmetryBCLoss(self.train_dataset.coords).to(self.device)

        if c.use_momentum_loss:
            from models.physics_losses import MomentumResidualLoss
            self.momentum_loss = MomentumResidualLoss(
                self.train_dataset.coords, n_neighbors=c.n_neighbors
            ).to(self.device)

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

    def compute_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: (batch, num_points, 3)
            target: (batch, num_points, 3)
        """
        c = self.config
        data_loss = ((pred - target) ** 2).mean()
        losses = {'data_loss': data_loss}

        total_loss = data_loss

        # Continuity (divergence) loss
        if self.use_projection_reg:
            continuity_loss = self.divergence_loss(pred[..., :2])
            losses['continuity_loss'] = continuity_loss
            total_loss = total_loss + c.lambda_proj * continuity_loss

        # No-slip BC loss (velocity = 0 at wall)
        if self.bc_loss is not None:
            bc_loss = self.bc_loss(pred[..., :2])
            losses['bc_loss'] = bc_loss
            total_loss = total_loss + c.lambda_bc * bc_loss

        # Axisymmetry BC loss (u_r = 0 at centerline)
        if self.axisym_loss is not None:
            axisym_loss = self.axisym_loss(pred[..., :2])
            losses['axisym_loss'] = axisym_loss
            total_loss = total_loss + c.lambda_axisym * axisym_loss

        # Momentum (N-S) residual loss
        if self.momentum_loss is not None:
            momentum_loss = self.momentum_loss(pred[..., :2], pred[..., 2])
            losses['momentum_loss'] = momentum_loss
            total_loss = total_loss + c.lambda_momentum * momentum_loss

        losses['total_loss'] = total_loss
        return losses

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_losses = {}

        for batch in self.train_loader:
            params = batch['params'].to(self.device)
            targets = batch['fields'].to(self.device)

            self.optimizer.zero_grad()

            # Forward: (batch, num_points, 3)
            pred = self.model(params, self.coords)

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
        self.model.eval()

        l2_errors = []
        field_errors = {'Ux': [], 'Uy': [], 'P': []}
        div_rms = []
        div_rel = []
        wall_vel_errors = []

        for batch in self.test_loader:
            params = batch['params'].to(self.device)
            targets = batch['fields'].to(self.device)

            pred = self.model(params, self.coords)

            batch_div_rms = self.divergence_loss.operator.rms(pred[..., :2])
            batch_div_rel = self.divergence_loss.operator.relative_rms(pred[..., :2])
            div_rms.extend(batch_div_rms.cpu().numpy().tolist())
            div_rel.extend(batch_div_rel.cpu().numpy().tolist())

            # Per-sample L2 error
            for i in range(pred.shape[0]):
                err = ((pred[i] - targets[i]) ** 2).mean()
                norm = (targets[i] ** 2).mean() + 1e-8
                l2_errors.append((err / norm).sqrt().item())

                # Per-field errors
                for j, name in enumerate(['Ux', 'Uy', 'P']):
                    field_err = ((pred[i, :, j] - targets[i, :, j]) ** 2).mean()
                    field_norm = (targets[i, :, j] ** 2).mean() + 1e-8
                    field_errors[name].append((field_err / field_norm).sqrt().item())

                # Wall velocity (should be ~0 for no-slip)
                if hasattr(self, 'wall_mask') and self.wall_mask is not None:
                    wall_vel = pred[i, self.wall_mask, :2]
                    wall_vel_errors.append((wall_vel**2).mean().sqrt().item())

        results = {
            'l2_error': float(np.mean(l2_errors)),
            'l2_std': float(np.std(l2_errors)),
            'Ux_error': float(np.mean(field_errors['Ux'])),
            'Uy_error': float(np.mean(field_errors['Uy'])),
            'P_error': float(np.mean(field_errors['P'])),
            'div_rms': float(np.mean(div_rms)),
            'div_std': float(np.std(div_rms)),
            'div_rel': float(np.mean(div_rel)),
        }

        if wall_vel_errors:
            results['wall_vel'] = float(np.mean(wall_vel_errors))

        return results

    def train(self) -> Dict:
        c = self.config
        history = {'train': [], 'test': []}

        print(f"\nTraining {c.experiment_name}")
        print(f"  Loss: {c.loss_type}, Device: {self.device}")
        if c.use_bc_loss:
            print(f"  BC loss: λ_bc={c.lambda_bc}, λ_axisym={c.lambda_axisym}")
        if c.use_momentum_loss:
            print(f"  Momentum loss: λ={c.lambda_momentum}")

        best_l2 = float('inf')
        start_time = time.time()

        for epoch in range(c.n_epochs):
            train_losses = self.train_epoch()
            self.scheduler.step()

            if (epoch + 1) % 20 == 0 or epoch == 0:
                test_metrics = self.evaluate()

                print(f"Epoch {epoch+1}/{c.n_epochs}: "
                      f"loss={train_losses['total_loss']:.4e}, "
                      f"L2={test_metrics['l2_error']:.4f}, "
                        f"Div={test_metrics['div_rms']:.4e}, "
                      f"Ux={test_metrics['Ux_error']:.4f}, "
                      f"Uy={test_metrics['Uy_error']:.4f}, "
                      f"P={test_metrics['P_error']:.4f}")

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
                'loss_type': c.loss_type,
                'lambda_proj': c.lambda_proj,
                'embed_dim': c.embed_dim,
                'n_epochs': c.n_epochs,
                'n_neighbors': c.n_neighbors,
                'divergence_ridge': c.divergence_ridge,
            },
            'final_metrics': final_metrics,
            'history': history,
        }

        with open(self.output_path / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)

        return results


def run_deeponet_experiment(
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
    output_dir: str = 'experiments/deeponet',
    n_epochs: int = 200,
    device: str = 'cuda',
    loss_type: str = 'data_only',
    lambda_proj: float = 0.001,
    n_neighbors: int = 12,
    use_bc_loss: bool = False,
    lambda_bc: float = 0.1,
    use_momentum_loss: bool = False,
    lambda_momentum: float = 0.001,
):
    """Run DeepONet experiment on unstructured mesh."""

    # Build experiment name
    name = 'deeponet_unstructured'
    if loss_type != 'data_only':
        name += f'_{loss_type}'
    if use_bc_loss:
        name += '_bc'
    if use_momentum_loss:
        name += '_momentum'

    config = DeepONetConfig(
        loss_type=loss_type,
        lambda_proj=lambda_proj,
        n_neighbors=n_neighbors,
        use_bc_loss=use_bc_loss,
        lambda_bc=lambda_bc,
        use_momentum_loss=use_momentum_loss,
        lambda_momentum=lambda_momentum,
        data_path=data_path,
        output_dir=output_dir,
        experiment_name=name,
        n_epochs=n_epochs,
        embed_dim=256,
        num_frequencies=64,
    )

    trainer = DeepONetTrainer(config, device=device)
    results = trainer.train()

    print("\n" + "=" * 60)
    print("DEEPONET RESULTS (Unstructured Mesh)")
    print("=" * 60)
    m = results['final_metrics']
    print(f"Overall L2 Error: {m['l2_error']:.4f} +/- {m['l2_std']:.4f}")
    print(f"  Div RMS:  {m['div_rms']:.4e}")
    print(f"  Ux Error: {m['Ux_error']:.4f}")
    print(f"  Uy Error: {m['Uy_error']:.4f}")
    print(f"  P Error:  {m['P_error']:.4f}")
    if 'wall_vel' in m:
        print(f"  Wall Vel: {m['wall_vel']:.4f} (should be ~0)")
    print("=" * 60)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--output', type=str, default='experiments/deeponet')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--loss', type=str, default='data_only',
                        choices=['data_only', 'projection_reg', 'pinn'])
    parser.add_argument('--lambda_proj', type=float, default=0.1)
    parser.add_argument('--neighbors', type=int, default=12)
    # Physics-informed options
    parser.add_argument('--bc-loss', action='store_true', help='Add no-slip BC loss')
    parser.add_argument('--lambda_bc', type=float, default=0.1)
    parser.add_argument('--momentum-loss', action='store_true', help='Add N-S momentum loss')
    parser.add_argument('--lambda_momentum', type=float, default=0.001)
    args = parser.parse_args()

    run_deeponet_experiment(
        data_path=args.data,
        output_dir=args.output,
        n_epochs=args.epochs,
        device=args.device,
        loss_type=args.loss,
        lambda_proj=args.lambda_proj,
        n_neighbors=args.neighbors,
        use_bc_loss=args.bc_loss,
        lambda_bc=args.lambda_bc,
        use_momentum_loss=args.momentum_loss,
        lambda_momentum=args.lambda_momentum,
    )
