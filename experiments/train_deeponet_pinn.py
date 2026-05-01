"""
Physics-Informed DeepONet training with:
1. Wall distance as input feature
2. Momentum (Navier-Stokes) residual loss
3. No-slip boundary condition loss
4. Continuity (divergence) loss
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from dataclasses import dataclass
from typing import Dict
import json
import time


@dataclass
class PINNDeepONetConfig:
    """Configuration for Physics-Informed DeepONet."""
    # Loss weights
    lambda_data: float = 1.0
    lambda_div: float = 0.1
    lambda_momentum: float = 0.0  # Start with 0, enable after baseline
    lambda_bc: float = 0.1
    lambda_axisym: float = 0.01

    # Physics options
    use_momentum: bool = False  # Expensive, enable if needed
    use_bc: bool = True
    use_wall_distance: bool = True

    # Training
    batch_size: int = 32
    learning_rate: float = 1e-3
    n_epochs: int = 200
    weight_decay: float = 1e-4

    # Model
    embed_dim: int = 256
    num_frequencies: int = 64
    freq_scale: float = 10.0
    n_neighbors: int = 12

    # Data
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz'
    output_dir: str = 'experiments/deeponet_pinn'
    experiment_name: str = 'default'


class PINNCFDDataset(Dataset):
    """
    CFD dataset with wall distance feature.
    """

    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        wall_distance: torch.Tensor = None,
    ):
        data = np.load(data_path, allow_pickle=True)

        prefix = 'train_' if split == 'train' else 'test_'

        self.Ux = data[f'{prefix}Ux']
        self.Uy = data[f'{prefix}Uy']
        self.P = data[f'{prefix}P']
        self.params = data[f'{prefix}X_params']
        self.phases = data[f'{prefix}phases']

        coords = data['coords_normalized']
        self.coords = torch.tensor(coords, dtype=torch.float32)

        # Normalization
        self.Ux_mean = float(data['Ux_mean'])
        self.Ux_std = float(data['Ux_std'])
        self.Uy_mean = float(data['Uy_mean'])
        self.Uy_std = float(data['Uy_std'])
        self.P_mean = float(data['P_mean'])
        self.P_std = float(data['P_std'])
        self.param_mean = data['feature_mean']
        self.param_std = data['feature_std']

        # Wall distance feature
        self.wall_distance = wall_distance

        print(f"Loaded {len(self)} {split} samples")

    def __len__(self):
        return len(self.Ux)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        # Normalize fields
        ux = (self.Ux[idx] - self.Ux_mean) / (self.Ux_std + 1e-8)
        uy = (self.Uy[idx] - self.Uy_mean) / (self.Uy_std + 1e-8)
        p = (self.P[idx] - self.P_mean) / (self.P_std + 1e-8)
        fields = np.stack([ux, uy, p], axis=-1)

        # Normalize parameters
        params = (self.params[idx] - self.param_mean) / (self.param_std + 1e-8)

        # Phase encoding
        phase = self.phases[idx]
        phase_sin = np.sin(2 * np.pi * phase)
        phase_cos = np.cos(2 * np.pi * phase)

        full_params = np.concatenate([params, [phase_sin, phase_cos]])

        return {
            'params': torch.tensor(full_params, dtype=torch.float32),
            'fields': torch.tensor(fields, dtype=torch.float32),
        }


class DeepONetWithWallDistance(nn.Module):
    """
    DeepONet with wall distance as additional trunk input.
    """

    def __init__(
        self,
        param_dim: int = 11,
        coord_dim: int = 2,
        embed_dim: int = 256,
        num_outputs: int = 3,
        branch_hidden: list = [128, 256, 256],
        trunk_hidden: list = [128, 256, 256],
        num_frequencies: int = 64,
        freq_scale: float = 10.0,
        use_wall_distance: bool = True,
    ):
        super().__init__()

        from models.deeponet import BranchNetwork, FourierFeatures

        self.param_dim = param_dim
        self.coord_dim = coord_dim
        self.embed_dim = embed_dim
        self.num_outputs = num_outputs
        self.use_wall_distance = use_wall_distance

        # Branch networks (one per output)
        self.branch_nets = nn.ModuleList([
            BranchNetwork(param_dim, branch_hidden, embed_dim)
            for _ in range(num_outputs)
        ])

        # Trunk network with wall distance
        # Input: Fourier features of coords + wall distance
        self.fourier = FourierFeatures(coord_dim, num_frequencies, freq_scale)
        trunk_input_dim = self.fourier.output_dim
        if use_wall_distance:
            trunk_input_dim += 1  # Add wall distance

        # Build trunk MLP
        trunk_layers = []
        prev_dim = trunk_input_dim
        for hidden_dim in trunk_hidden:
            trunk_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
            ])
            prev_dim = hidden_dim
        trunk_layers.append(nn.Linear(prev_dim, embed_dim))
        self.trunk_net = nn.Sequential(*trunk_layers)

        # Output biases
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(1)) for _ in range(num_outputs)
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        params: torch.Tensor,  # (batch, param_dim)
        coords: torch.Tensor,  # (num_points, coord_dim)
        wall_distance: torch.Tensor = None,  # (num_points,)
    ) -> torch.Tensor:
        batch_size = params.shape[0]
        num_points = coords.shape[0]

        # Trunk features
        fourier_features = self.fourier(coords)  # (num_points, fourier_dim)

        if self.use_wall_distance and wall_distance is not None:
            # Concatenate wall distance
            wall_dist = wall_distance.unsqueeze(-1)  # (num_points, 1)
            trunk_input = torch.cat([fourier_features, wall_dist], dim=-1)
        else:
            trunk_input = fourier_features

        trunk_embed = self.trunk_net(trunk_input)  # (num_points, embed_dim)

        # Branch + trunk product
        outputs = []
        for branch_net, bias in zip(self.branch_nets, self.biases):
            branch_embed = branch_net(params)  # (batch, embed_dim)
            output = torch.einsum('be,pe->bp', branch_embed, trunk_embed) + bias
            outputs.append(output)

        return torch.stack(outputs, dim=-1)  # (batch, num_points, num_outputs)


class PINNDeepONetTrainer:
    """Trainer with physics-informed losses."""

    def __init__(self, config: PINNDeepONetConfig, device: str = 'cuda'):
        self.config = config
        self.device = device if torch.cuda.is_available() else 'cpu'

        self.output_path = Path(config.output_dir) / config.experiment_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        self._setup_data()
        self._setup_physics()
        self._setup_model()
        self._setup_optimizer()

    def _setup_data(self):
        c = self.config

        # First load without wall distance to get coords
        temp_dataset = PINNCFDDataset(c.data_path, 'train')
        self.coords = temp_dataset.coords.to(self.device)

        # Compute wall distance
        from models.physics_losses import WallDistanceComputer
        wall_computer = WallDistanceComputer(self.coords.cpu())
        self.wall_distance = wall_computer.get_wall_distance().to(self.device)

        # Now create datasets
        self.train_dataset = PINNCFDDataset(
            c.data_path, 'train', self.wall_distance.cpu()
        )
        self.test_dataset = PINNCFDDataset(
            c.data_path, 'test', self.wall_distance.cpu()
        )

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=c.batch_size, shuffle=True, num_workers=4
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=c.batch_size, shuffle=False, num_workers=4
        )

    def _setup_physics(self):
        c = self.config

        from models.physics_losses import PhysicsInformedLoss

        self.physics_loss = PhysicsInformedLoss(
            coords=self.coords.cpu(),
            lambda_data=c.lambda_data,
            lambda_div=c.lambda_div,
            lambda_momentum=c.lambda_momentum,
            lambda_bc=c.lambda_bc,
            lambda_axisym=c.lambda_axisym,
            n_neighbors=c.n_neighbors,
            use_momentum=c.use_momentum,
            use_bc=c.use_bc,
        ).to(self.device)

    def _setup_model(self):
        c = self.config

        self.model = DeepONetWithWallDistance(
            param_dim=11,
            coord_dim=2,
            embed_dim=c.embed_dim,
            num_outputs=3,
            branch_hidden=[128, 256, 256],
            trunk_hidden=[128, 256, 256],
            num_frequencies=c.num_frequencies,
            freq_scale=c.freq_scale,
            use_wall_distance=c.use_wall_distance,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"DeepONet (PINN) with {n_params:,} parameters")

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

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        epoch_losses = {}

        for batch in self.train_loader:
            params = batch['params'].to(self.device)
            targets = batch['fields'].to(self.device)

            self.optimizer.zero_grad()

            # Forward with wall distance
            pred = self.model(params, self.coords, self.wall_distance)

            # Physics-informed loss
            losses = self.physics_loss(pred, targets)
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
        wall_errors = []

        wall_mask = self.physics_loss.noslip_loss.wall_mask if self.config.use_bc else None

        for batch in self.test_loader:
            params = batch['params'].to(self.device)
            targets = batch['fields'].to(self.device)

            pred = self.model(params, self.coords, self.wall_distance)

            # Compute divergence
            batch_div = self.physics_loss.div_loss.operator.rms(pred[..., :2])
            div_rms.extend(batch_div.cpu().numpy().tolist())

            # L2 errors
            for i in range(pred.shape[0]):
                err = ((pred[i] - targets[i])**2).mean()
                norm = (targets[i]**2).mean() + 1e-8
                l2_errors.append((err / norm).sqrt().item())

                for j, name in enumerate(['Ux', 'Uy', 'P']):
                    field_err = ((pred[i, :, j] - targets[i, :, j])**2).mean()
                    field_norm = (targets[i, :, j]**2).mean() + 1e-8
                    field_errors[name].append((field_err / field_norm).sqrt().item())

                # Wall velocity (should be ~0)
                if wall_mask is not None:
                    wall_vel = pred[i, wall_mask, :2]
                    wall_errors.append((wall_vel**2).mean().sqrt().item())

        return {
            'l2_error': float(np.mean(l2_errors)),
            'l2_std': float(np.std(l2_errors)),
            'Ux_error': float(np.mean(field_errors['Ux'])),
            'Uy_error': float(np.mean(field_errors['Uy'])),
            'P_error': float(np.mean(field_errors['P'])),
            'div_rms': float(np.mean(div_rms)),
            'wall_vel': float(np.mean(wall_errors)) if wall_errors else 0.0,
        }

    def train(self) -> Dict:
        c = self.config
        history = {'train': [], 'test': []}

        print(f"\nTraining {c.experiment_name}")
        print(f"  Wall distance: {c.use_wall_distance}")
        print(f"  BC loss: {c.use_bc} (λ={c.lambda_bc})")
        print(f"  Momentum loss: {c.use_momentum} (λ={c.lambda_momentum})")
        print(f"  Div loss: λ={c.lambda_div}")

        best_l2 = float('inf')
        start_time = time.time()

        for epoch in range(c.n_epochs):
            train_losses = self.train_epoch()
            self.scheduler.step()

            if (epoch + 1) % 20 == 0 or epoch == 0:
                test_metrics = self.evaluate()

                loss_str = f"loss={train_losses['total_loss']:.4e}"
                if 'noslip_loss' in train_losses:
                    loss_str += f", bc={train_losses['noslip_loss']:.4e}"

                print(f"Epoch {epoch+1}/{c.n_epochs}: {loss_str}, "
                      f"L2={test_metrics['l2_error']:.4f}, "
                      f"Div={test_metrics['div_rms']:.4e}, "
                      f"Wall={test_metrics['wall_vel']:.4f}")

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
                'use_wall_distance': c.use_wall_distance,
                'use_bc': c.use_bc,
                'use_momentum': c.use_momentum,
                'lambda_div': c.lambda_div,
                'lambda_bc': c.lambda_bc,
            },
            'final_metrics': final_metrics,
            'history': history,
        }

        with open(self.output_path / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)

        return results


def run_pinn_experiment(
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
    output_dir: str = 'experiments/deeponet_pinn',
    n_epochs: int = 200,
    use_wall_distance: bool = True,
    use_bc: bool = True,
    lambda_bc: float = 0.1,
    lambda_div: float = 0.1,
):
    """Run PINN DeepONet experiment."""

    name = 'pinn'
    if use_wall_distance:
        name += '_walldist'
    if use_bc:
        name += '_bc'

    config = PINNDeepONetConfig(
        data_path=data_path,
        output_dir=output_dir,
        experiment_name=name,
        n_epochs=n_epochs,
        use_wall_distance=use_wall_distance,
        use_bc=use_bc,
        lambda_bc=lambda_bc,
        lambda_div=lambda_div,
    )

    trainer = PINNDeepONetTrainer(config)
    results = trainer.train()

    print("\n" + "=" * 60)
    print("PINN DEEPONET RESULTS")
    print("=" * 60)
    m = results['final_metrics']
    print(f"L2 Error: {m['l2_error']:.4f} +/- {m['l2_std']:.4f}")
    print(f"Div RMS:  {m['div_rms']:.4e}")
    print(f"Wall Vel: {m['wall_vel']:.4f} (should be ~0)")
    print(f"  Ux: {m['Ux_error']:.4f}")
    print(f"  Uy: {m['Uy_error']:.4f}")
    print(f"  P:  {m['P_error']:.4f}")
    print("=" * 60)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--output', type=str, default='experiments/deeponet_pinn')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--no-wall-distance', action='store_true')
    parser.add_argument('--no-bc', action='store_true')
    parser.add_argument('--lambda-bc', type=float, default=0.1)
    parser.add_argument('--lambda-div', type=float, default=0.1)
    args = parser.parse_args()

    run_pinn_experiment(
        data_path=args.data,
        output_dir=args.output,
        n_epochs=args.epochs,
        use_wall_distance=not args.no_wall_distance,
        use_bc=not args.no_bc,
        lambda_bc=args.lambda_bc,
        lambda_div=args.lambda_div,
    )
