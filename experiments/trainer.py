"""
Training loop and experiment runner for the comparison study.

Trains models with different loss configurations and evaluates all metrics.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
import time


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    # Model
    model_name: str = 'fno'
    model_kwargs: Dict = field(default_factory=dict)

    # Loss
    # Options: 'data_only', 'strong_physics', 'weak_physics', 'projection',
    #          'projection_reg' (data + projection regularizer),
    #          'stream_function' (div-free by construction)
    loss_type: str = 'data_only'
    lambda_data: float = 1.0
    lambda_physics: float = 0.1
    lambda_proj: float = 0.1  # Weight for projection regularizer

    # Training
    batch_size: int = 16
    learning_rate: float = 1e-3
    n_epochs: int = 100
    weight_decay: float = 1e-4

    # Data
    data_path: str = 'data/channel/channel_dataset.npz'
    train_ratio: float = 0.8

    # Output
    output_dir: str = 'experiments/results'
    experiment_name: str = 'default'


class ChannelDataset(Dataset):
    """Dataset for constricted channel flows."""

    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        train_ratio: float = 0.8,
    ):
        data = np.load(data_path, allow_pickle=True)
        all_data = data['data']

        # Filter out samples with NaN/Inf values
        valid_data = []
        for sample in all_data:
            u = sample['fields']['u']
            if not (np.isnan(u).any() or np.isinf(u).any()):
                valid_data.append(sample)

        n_total = len(valid_data)
        n_train = int(n_total * train_ratio)

        if split == 'train':
            self.data = valid_data[:n_train]
        else:
            self.data = valid_data[n_train:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        # Extract fields
        u = torch.from_numpy(sample['fields']['u'])
        v = torch.from_numpy(sample['fields']['v'])
        p = torch.from_numpy(sample['fields']['p'])

        # Stack as (3, H, W)
        fields = torch.stack([u, v, p], dim=0)

        # Parameters as input conditioning
        constriction = sample['params']['constriction']
        Re = sample['params']['Re']

        # Create input: broadcast params to spatial grid with positional encoding
        H, W = u.shape

        # Normalized coordinate grids [0, 1]
        y_grid = torch.linspace(0, 1, H).view(H, 1).expand(H, W)
        x_grid = torch.linspace(0, 1, W).view(1, W).expand(H, W)

        constr_field = torch.full((H, W), constriction, dtype=torch.float32)
        Re_field = torch.full((H, W), Re / 500.0, dtype=torch.float32)  # Normalize

        # Input: (4, H, W) - x, y, constriction, Re
        inputs = torch.stack([x_grid, y_grid, constr_field, Re_field], dim=0)

        # Mask
        mask = torch.from_numpy(sample['mask']).float()

        return {
            'input': inputs,
            'target': fields,
            'mask': mask,
            'params': {'constriction': constriction, 'Re': Re},
        }


class Trainer:
    """Trainer for neural operator comparison experiments."""

    def __init__(self, config: ExperimentConfig, device: str = 'cuda'):
        self.config = config
        self.device = device if torch.cuda.is_available() else 'cpu'

        # Create output directory
        self.output_path = Path(config.output_dir) / config.experiment_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self._setup_data()
        self._setup_model()
        self._setup_loss()
        self._setup_optimizer()

    def _setup_data(self):
        """Setup data loaders."""
        c = self.config
        self.train_dataset = ChannelDataset(c.data_path, 'train', c.train_ratio)
        self.test_dataset = ChannelDataset(c.data_path, 'test', c.train_ratio)

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=c.batch_size, shuffle=True
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=c.batch_size, shuffle=False
        )

    def _setup_model(self):
        """Setup neural operator model."""
        from models.baseline import get_model

        default_kwargs = {
            'fno': {'in_channels': 4, 'out_channels': 3, 'modes1': 16, 'modes2': 8, 'width': 32},
            'unet': {'in_channels': 4, 'out_channels': 3},
            'mlp': {'input_dim': 4, 'output_dim': 3},
        }

        kwargs = default_kwargs.get(self.config.model_name, {})
        kwargs.update(self.config.model_kwargs)

        self.model = get_model(self.config.model_name, **kwargs).to(self.device)

    def _setup_loss(self):
        """Setup loss function based on configuration."""
        from models.weak_form import WeakFormLoss, CombinedLoss
        from models.helmholtz import HelmholtzProjection

        c = self.config

        # Get resolution from data
        sample = self.train_dataset[0]
        H, W = sample['target'].shape[1:]

        self.data_loss = nn.MSELoss()
        self.use_projection_reg = False
        self.use_stream_function = False

        if c.loss_type == 'data_only':
            self.physics_loss = None
            self.projection = None

        elif c.loss_type == 'strong_physics':
            self.physics_loss = WeakFormLoss(resolution=H)
            self.physics_loss_type = 'strong'
            self.projection = None

        elif c.loss_type == 'weak_physics':
            self.physics_loss = WeakFormLoss(resolution=H)
            self.physics_loss_type = 'weak'
            self.projection = None

        elif c.loss_type == 'projection':
            self.physics_loss = None
            self.projection = HelmholtzProjection(resolution_hw=(H, W)).to(self.device)
            self.use_projection_reg = False

        elif c.loss_type == 'projection_reg':
            # Data loss + projection regularizer (encourages div-free without forcing it)
            self.physics_loss = None
            self.projection = HelmholtzProjection(resolution_hw=(H, W)).to(self.device)
            self.use_projection_reg = True

        elif c.loss_type == 'stream_function':
            # Model predicts stream function, velocities derived (div-free by construction)
            self.physics_loss = None
            self.projection = None
            self.use_stream_function = True

        else:
            raise ValueError(f"Unknown loss type: {c.loss_type}")

    def _setup_optimizer(self):
        """Setup optimizer."""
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
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute loss based on configuration."""
        c = self.config
        losses = {}

        # Handle stream function: derive velocities from predicted stream function
        if self.use_stream_function:
            # pred[:, 0] is stream function psi, pred[:, 1] is placeholder, pred[:, 2] is pressure
            psi = pred[:, 0:1]  # (batch, 1, H, W)
            # u = d(psi)/dy, v = -d(psi)/dx (div-free by construction)
            # Use finite differences
            dy = 1.0 / psi.shape[2]
            dx = 1.0 / psi.shape[3]
            u = torch.gradient(psi, dim=2)[0] / dy
            v = -torch.gradient(psi, dim=3)[0] / dx
            pred_vel = torch.cat([u, v], dim=1)
            pred = torch.cat([pred_vel.squeeze(1) if pred_vel.dim() > 4 else pred_vel, pred[:, 2:3]], dim=1)

        # Projection regularizer mode: compute loss on raw pred, add regularizer
        if self.use_projection_reg and self.projection is not None:
            pred_vel = pred[:, :2]
            pred_vel_proj = self.projection(pred_vel)

            # Data loss on RAW prediction (not projected)
            data_loss = ((pred - target) ** 2 * mask.unsqueeze(1)).mean()

            # Projection regularizer: encourage pred to be close to its projection
            proj_reg = ((pred_vel - pred_vel_proj) ** 2).mean()
            losses['proj_reg'] = proj_reg

            # For evaluation, use projected prediction
            pred_for_eval = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)

        # Standard projection mode: compute loss on projected prediction
        elif self.projection is not None and not self.use_projection_reg:
            pred_vel = pred[:, :2]
            pred_vel_proj = self.projection(pred_vel)
            pred = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)
            data_loss = ((pred - target) ** 2 * mask.unsqueeze(1)).mean()

        else:
            # No projection
            data_loss = ((pred - target) ** 2 * mask.unsqueeze(1)).mean()

        losses['data_loss'] = data_loss

        # Physics loss
        if self.physics_loss is not None:
            physics_result = self.physics_loss(
                pred, loss_type=self.physics_loss_type
            )
            losses['momentum_loss'] = physics_result['momentum_loss']
            losses['continuity_loss'] = physics_result['continuity_loss']
            losses['physics_loss'] = physics_result['total_loss']

        # Total loss
        total = c.lambda_data * data_loss
        if 'physics_loss' in losses:
            total = total + c.lambda_physics * losses['physics_loss']
        if 'proj_reg' in losses:
            total = total + c.lambda_proj * losses['proj_reg']

        losses['total_loss'] = total

        return losses

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = {}

        for batch in self.train_loader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            masks = batch['mask'].to(self.device)

            self.optimizer.zero_grad()

            pred = self.model(inputs)
            losses = self.compute_loss(pred, targets, masks)

            losses['total_loss'].backward()
            self.optimizer.step()

            # Accumulate losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()

        # Average
        n_batches = len(self.train_loader)
        return {k: v / n_batches for k, v in epoch_losses.items()}

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on test set with all metrics."""
        from models.metrics import divergence_violation, relative_l2_error

        self.model.eval()
        metrics = {
            'l2_error': 0.0,
            'div_rms': 0.0,
            'div_max': 0.0,
            'pressure_error': 0.0,
        }
        n_samples = 0

        for batch in self.test_loader:
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            masks = batch['mask'].to(self.device)

            pred = self.model(inputs)

            # Apply projection if configured
            if self.projection is not None:
                pred_vel = pred[:, :2]
                pred_vel_proj = self.projection(pred_vel)
                pred = torch.cat([pred_vel_proj, pred[:, 2:3]], dim=1)

            batch_size = pred.shape[0]

            # L2 error
            l2 = relative_l2_error(pred, targets)
            metrics['l2_error'] += l2.item() * batch_size

            # Divergence metrics
            pred_vel = pred[:, :2]
            div_metrics = divergence_violation(pred_vel)
            metrics['div_rms'] += div_metrics['rms'] * batch_size
            metrics['div_max'] += div_metrics['max_abs'] * batch_size

            # Pressure error
            p_pred, p_target = pred[:, 2], targets[:, 2]
            p_error = ((p_pred - p_target) ** 2 * masks).sum() / masks.sum()
            metrics['pressure_error'] += p_error.item() * batch_size

            n_samples += batch_size

        # Average
        return {k: v / n_samples for k, v in metrics.items()}

    def train(self) -> Dict:
        """Full training loop."""
        c = self.config
        history = {'train': [], 'test': []}

        print(f"Training {c.experiment_name}")
        print(f"  Model: {c.model_name}, Loss: {c.loss_type}")
        print(f"  Device: {self.device}")

        best_l2 = float('inf')
        start_time = time.time()

        for epoch in range(c.n_epochs):
            train_losses = self.train_epoch()
            self.scheduler.step()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                test_metrics = self.evaluate()

                print(f"Epoch {epoch+1}/{c.n_epochs}")
                print(f"  Train loss: {train_losses['total_loss']:.4e}")
                print(f"  Test L2: {test_metrics['l2_error']:.4f}, "
                      f"Div RMS: {test_metrics['div_rms']:.2e}")

                history['train'].append({'epoch': epoch + 1, **train_losses})
                history['test'].append({'epoch': epoch + 1, **test_metrics})

                # Save best model
                if test_metrics['l2_error'] < best_l2:
                    best_l2 = test_metrics['l2_error']
                    torch.save(self.model.state_dict(), self.output_path / 'best_model.pt')

        elapsed = time.time() - start_time
        print(f"Training complete in {elapsed:.1f}s")

        # Final evaluation
        final_metrics = self.evaluate()

        # Inference time
        self.model.eval()
        sample_input = self.test_dataset[0]['input'].unsqueeze(0).to(self.device)
        start = time.perf_counter()
        for _ in range(100):
            _ = self.model(sample_input)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        inference_time = (time.perf_counter() - start) / 100 * 1000  # ms

        final_metrics['inference_time_ms'] = inference_time
        final_metrics['training_time_s'] = elapsed

        # Save results
        results = {
            'config': {
                'model_name': c.model_name,
                'loss_type': c.loss_type,
                'n_epochs': c.n_epochs,
            },
            'final_metrics': final_metrics,
            'history': history,
        }

        with open(self.output_path / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)

        return results


def run_comparison(
    data_path: str = 'data/channel/channel_dataset.npz',
    output_dir: str = 'experiments/comparison',
    n_epochs: int = 100,
    device: str = 'cuda',
    model_name: str = 'unet',
) -> Dict[str, Dict]:
    """
    Run full comparison experiment.

    Trains models with all loss configurations and builds the comparison table.
    """
    # Configurations: (loss_type, lambda_physics)
    # Tuned lambda values: strong needs very small, weak needs moderate
    configs = [
        ('data_only', 0.0),
        ('strong_physics', 0.001),   # Very small - physics loss is large
        ('weak_physics', 0.01),      # Moderate
        ('projection', 0.0),
    ]

    results = {}

    for loss_type, lambda_phys in configs:
        name = f'{model_name}_{loss_type}'
        print(f"\n{'='*60}")
        print(f"Training: {name} (lambda_physics={lambda_phys})")
        print(f"{'='*60}")

        config = ExperimentConfig(
            model_name=model_name,
            loss_type=loss_type,
            lambda_physics=lambda_phys,
            data_path=data_path,
            output_dir=output_dir,
            experiment_name=name,
            n_epochs=n_epochs,
        )

        trainer = Trainer(config, device=device)
        results[loss_type] = trainer.train()

    # Print comparison table
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Method':<20} {'L2 Error':>12} {'Div RMS':>12} {'P Error':>12} {'Time (ms)':>12}")
    print("-" * 80)

    for loss_type, res in results.items():
        m = res['final_metrics']
        print(f"{loss_type:<20} {m['l2_error']:>12.4f} {m['div_rms']:>12.2e} "
              f"{m['pressure_error']:>12.4f} {m['inference_time_ms']:>12.2f}")

    print("=" * 80)

    # Save comparison
    with open(Path(output_dir) / 'comparison.json', 'w') as f:
        json.dump({k: v['final_metrics'] for k, v in results.items()}, f, indent=2)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run comparison experiments')
    parser.add_argument('--data', type=str, default='data/channel/channel_dataset.npz')
    parser.add_argument('--output', type=str, default='experiments/comparison')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    run_comparison(
        data_path=args.data,
        output_dir=args.output,
        n_epochs=args.epochs,
        device=args.device,
    )
