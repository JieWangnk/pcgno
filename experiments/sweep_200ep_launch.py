"""Rerun the DeepONet hyperparameter sweep at 200 epochs to match the canonical
training length used elsewhere in the paper. The original sweep ran at 20 epochs
(via --quick), which leaves the 'best lambda' selection unvalidated at convergence.

Grid mirrors the paper's reported sweep table (k in {8,12}, lambda in {1e-3,1e-2},
2 seeds = 8 runs). Output goes to experiments/deeponet_sweep_200ep/ so the
existing 20-epoch results remain on disk for comparison.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.sweep_deeponet import SweepConfig, run_sweep

if __name__ == "__main__":
    cfg = SweepConfig(
        k_values=(8, 12),
        lambda_values=(1e-3, 1e-2),
        n_seeds=2,
        n_epochs=200,
        batch_size=32,
        embed_dim=256,
        data_path="/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz",
        output_dir="experiments/deeponet_sweep_200ep",
    )
    df, df_agg = run_sweep(cfg, device="cuda")
    print("\nWrote experiments/deeponet_sweep_200ep/sweep_aggregated.csv")
