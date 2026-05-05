"""Rerun the headline DeepONet result using the in-sweep best config (k=8, lambda=1e-2)
at full training length. Replaces the prior canonical run that used lambda=1e-1 (outside
the sweep grid) and made the paper's "selected from sweep" framing inconsistent.

Single seed (seed=0) for reproducibility. Output goes to a separate directory so the
existing canonical at experiments/deeponet/deeponet_unstructured_projection_reg/ is
preserved as a historical record.
"""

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
        output_dir="experiments/deeponet_canonical_k8_lam1e2",
        n_epochs=200,
        device="cuda",
        loss_type="projection_reg",
        lambda_proj=1e-2,
        n_neighbors=8,
    )
