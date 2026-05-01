"""
Legacy filename, native evaluation logic.

This script compares DeepONet checkpoints on the original unstructured mesh
using the mesh-native continuity operator. Grid Helmholtz projection is no
longer the default evaluation path for DeepONet.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import json
from typing import Dict, List, Tuple

from experiments.train_deeponet import UnstructuredCFDDataset
from models.deeponet import DeepONet
from models.pointcloud import PointCloudDivergenceOperator


def load_model(model_path: str, device: str) -> DeepONet:
    model = DeepONet(
        param_dim=11,
        coord_dim=2,
        embed_dim=256,
        num_outputs=3,
        branch_hidden=[128, 256, 256],
        trunk_hidden=[128, 256, 256],
        num_frequencies=64,
        freq_scale=10.0,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_model(
    model: DeepONet,
    dataset: UnstructuredCFDDataset,
    operator: PointCloudDivergenceOperator,
    device: str,
    keep_samples: int = 0,
) -> Tuple[Dict[str, Dict[str, float]], List[np.ndarray], List[np.ndarray], np.ndarray]:
    coords_tensor = dataset.coords.to(device)
    coords = dataset.coords.cpu().numpy()
    metrics = {'l2': [], 'Ux': [], 'Uy': [], 'P': [], 'div': [], 'div_rel': []}
    pred_samples = []
    gt_samples = []

    with torch.no_grad():
        for sample_idx in range(len(dataset)):
            sample = dataset[sample_idx]
            params = sample['params'].unsqueeze(0).to(device)
            target = sample['fields']

            pred = model(params, coords_tensor)[0]
            div_rms = operator.rms(pred[:, :2]).item()
            div_rel = operator.relative_rms(pred[:, :2]).item()
            pred = pred.cpu()

            target_np = target.numpy()
            pred_np = pred.numpy()

            total_err = ((pred_np - target_np) ** 2).mean()
            total_norm = (target_np ** 2).mean() + 1e-8
            metrics['l2'].append(np.sqrt(total_err / total_norm))
            metrics['div'].append(div_rms)
            metrics['div_rel'].append(div_rel)

            for field_idx, name in enumerate(['Ux', 'Uy', 'P']):
                field_err = ((pred_np[:, field_idx] - target_np[:, field_idx]) ** 2).mean()
                field_norm = (target_np[:, field_idx] ** 2).mean() + 1e-8
                metrics[name].append(np.sqrt(field_err / field_norm))

            if len(pred_samples) < keep_samples:
                pred_samples.append(pred_np)
                gt_samples.append(target_np)

    summary = {
        metric: {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
        }
        for metric, values in metrics.items()
    }
    return summary, pred_samples, gt_samples, coords


def evaluate_model_pair(
    data_path: str = '/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz',
    raw_model_path: str = 'experiments/deeponet/deeponet_unstructured/best_model.pt',
    regularized_model_path: str = 'experiments/deeponet/deeponet_unstructured_projection_reg/best_model.pt',
    n_neighbors: int = 12,
    keep_samples: int = 5,
):
    """Compare raw and mesh-regularized DeepONet checkpoints."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset = UnstructuredCFDDataset(data_path, 'test')
    operator = PointCloudDivergenceOperator(dataset.coords, n_neighbors=n_neighbors).to(device)
    raw_model = load_model(raw_model_path, device)
    reg_model = load_model(regularized_model_path, device)

    print(f"Evaluating {len(dataset)} test samples on native mesh divergence...")

    raw_summary, raw_samples, gt_samples, coords = evaluate_model(
        raw_model, dataset, operator, device=device, keep_samples=keep_samples
    )
    reg_summary, reg_samples, _, _ = evaluate_model(
        reg_model, dataset, operator, device=device, keep_samples=keep_samples
    )

    results = {
        'raw': raw_summary,
        'regularized': reg_summary,
    }

    print("\n" + "=" * 70)
    print("DEEPONET NATIVE MESH CONTINUITY RESULTS")
    print("=" * 70)
    print(f"{'Metric':<15} {'Raw':>20} {'Regularized':>20}")
    print("-" * 70)

    for metric in ['l2', 'Ux', 'Uy', 'P', 'div', 'div_rel']:
        raw = results['raw'][metric]
        reg = results['regularized'][metric]
        print(f"{metric:<15} {raw['mean']:>12.4f} +/- {raw['std']:.4f}   "
              f"{reg['mean']:>12.4f} +/- {reg['std']:.4f}")

    print("=" * 70)

    output_path = Path(regularized_model_path).parent / 'comparison_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return results, {'raw': raw_samples, 'regularized': reg_samples}, gt_samples, coords


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str,
                        default='/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz')
    parser.add_argument('--raw-model', type=str,
                        default='experiments/deeponet/deeponet_unstructured/best_model.pt')
    parser.add_argument('--regularized-model', type=str,
                        default='experiments/deeponet/deeponet_unstructured_projection_reg/best_model.pt')
    parser.add_argument('--neighbors', type=int, default=12)
    args = parser.parse_args()

    evaluate_model_pair(
        data_path=args.data,
        raw_model_path=args.raw_model,
        regularized_model_path=args.regularized_model,
        n_neighbors=args.neighbors,
    )
