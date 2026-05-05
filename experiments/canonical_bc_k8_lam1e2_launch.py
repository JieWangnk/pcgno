"""Rerun the DeepONet + Div + BC variant at the same (k=8, lambda=1e-2) config used
by the canonical Div Reg run. Removes the lambda=1e-1 inconsistency flagged in
Tables 1/3 and Section 5.4 of paper/main.tex.

Single seed=0 for reproducibility, output kept separate from prior BC run."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.train_deeponet import run_deeponet_experiment

if __name__ == "__main__":
    seed = 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    run_deeponet_experiment(
        data_path="/home/mchi4jw4/GitHub/cfd-ml-surrogate/data/field_dataset_100cases.npz",
        output_dir="experiments/deeponet_canonical_bc_k8_lam1e2",
        n_epochs=200,
        device="cuda",
        loss_type="projection_reg",
        lambda_proj=1e-2,
        n_neighbors=8,
        use_bc_loss=True,
        lambda_bc=0.1,
    )
