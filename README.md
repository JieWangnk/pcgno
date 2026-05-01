# PCGNO: Physics-Constrained Neural Operators

Systematic comparison of incompressibility enforcement strategies for velocity-form neural surrogates.

**Target:** DT4H MICCAI 2026 (June 20 deadline)

## Key Finding

This repository currently has two maturity levels:

1. **Grid-based FNO/UNet path**: fully integrated and validated. Exact Helmholtz projection and projection-regularized training are implemented on regular grids.
2. **Unstructured DeepONet path**: exploratory. It now includes a native point-cloud continuity regularizer on the mesh, but it does **not** have an exact unstructured Helmholtz projection with machine-precision guarantees.

**Helmholtz projection achieves machine-precision divergence-free outputs with NO accuracy penalty when ground truth is divergence-free:**

### With Divergence-Free Ground Truth (Recommended)
| Method | L2 Error | Div RMS | Notes |
|--------|----------|---------|-------|
| data_only | 0.15 | 8.76 | No conservation |
| **projection_reg** | **0.15** | **1.9e-05** | **Best: same accuracy + conservation** |

### With Original (Non-Div-Free) Ground Truth
| Method | L2 Error | Div RMS | Notes |
|--------|----------|---------|-------|
| data_only | 0.15 | 8.76 | Baseline |
| projection | 0.46 | 3.1e-05 | 3x accuracy cost |
| projection_reg | 0.32 | 2.0e-05 | 2x accuracy cost |

**Key insight:** The apparent "accuracy loss" when using projection was an artifact of comparing divergence-free predictions to non-divergence-free ground truth. The ground truth itself has ~35% divergent component - removing it necessarily changes the field.

## Methods Compared

1. **data_only** - Pure data-driven, no physics constraints
2. **strong_physics** - Pointwise divergence penalty loss
3. **weak_physics** - Integral-form continuity loss
4. **projection** - Helmholtz projection at inference (hard constraint)
5. **projection_reg** - On regular grids: soft regularizer during training + hard projection at inference

For the unstructured DeepONet experiments, `projection_reg` refers to a mesh-native continuity regularizer built from local least-squares gradient estimates. It improves continuity on the native mesh, but it is not equivalent to exact spectral Helmholtz projection.

## Installation

```bash
cd pcgno
python -m venv venv
source venv/bin/activate
pip install torch numpy matplotlib
```

## Quick Start

### Generate Data
```bash
python -c "
from data.simple_channel import generate_channel_dataset
generate_channel_dataset('data/channel/channel_dataset.npz', n_samples=500)
"
```

### Train Single Model
```python
from experiments.trainer import ExperimentConfig, Trainer

config = ExperimentConfig(
    model_name='fno',  # or 'unet'
    loss_type='projection_reg',  # our best method
    lambda_proj=0.001,
    data_path='data/channel/channel_dataset.npz',
    output_dir='experiments/my_run',
    n_epochs=100,
)
trainer = Trainer(config, device='cuda')  # or 'cpu'
results = trainer.train()
```

### Train DeepONet On The Native Mesh
```bash
python experiments/train_deeponet.py \
  --loss projection_reg \
  --lambda_proj 0.001 \
  --neighbors 12 \
  --epochs 200
```

This uses the unstructured point-cloud continuity penalty instead of a mesh-grid-mesh projection surrogate.

### Run Full Comparison
```python
from experiments.trainer import run_comparison

run_comparison(
    data_path='data/channel/channel_dataset.npz',
    output_dir='experiments/comparison',
    n_epochs=100,
    device='cuda',
    model_name='fno',
)
```

## Project Structure

```
pcgno/
├── models/
│   ├── baseline.py      # FNO, UNet, MLP architectures
│   ├── helmholtz.py     # Helmholtz projection layer
│   ├── weak_form.py     # Grid-based physics loss functions
│   ├── pointcloud.py    # Unstructured continuity operators
│   └── metrics.py       # Evaluation metrics
├── data/
│   ├── simple_channel.py    # Analytical channel flow generator
│   └── channel/             # Generated dataset
├── experiments/
│   ├── trainer.py           # Training pipeline
│   ├── visualize.py         # Metric visualization
│   ├── visualize_fields.py  # Field visualization
│   ├── comparison_fno_fixed/    # FNO results
│   ├── comparison_unet_posenc/  # UNet results
│   ├── lambda_sweep/            # projection_reg hyperparameter sweep
│   └── figures/                 # Generated figures
└── README.md
```

## Key Technical Details

### Positional Encoding
FNO requires (x, y) coordinate grids as input channels for spatial learning:
```python
# Input: (4, H, W) = (x, y, constriction, Re)
```

### Helmholtz Projection
Removes divergent component via spectral method:
```python
from models.helmholtz import HelmholtzProjection
proj = HelmholtzProjection(resolution_hw=(H, W))
u_divfree = proj(u)  # Guaranteed div(u_divfree) ≈ 0
```

### Projection Regularizer Loss
```python
# Training loss = data_loss + lambda_proj * ||pred - project(pred)||^2
# Inference: apply projection to guarantee conservation
```

### Unstructured Continuity Regularizer
```python
# DeepONet on the native mesh uses a local least-squares divergence penalty
# over point-cloud neighborhoods instead of exact spectral projection.
```

## Results

### Main Result: Divergence-Free Ground Truth

| Method | L2 Error | Div RMS |
|--------|----------|---------|
| data_only | 0.15 | 8.76 |
| **projection_reg (λ=0.001)** | **0.15** | **1.9e-05** |

With proper divergence-free ground truth, the grid-based `projection_reg` method achieves **both baseline accuracy AND machine-precision conservation**.

### Key Insights

1. **Helmholtz projection works on grids** - Achieves ~1e-05 divergence (machine precision)
2. **No accuracy trade-off** - When GT is divergence-free, projection adds zero error
3. **Data quality matters** - Non-div-free GT causes apparent accuracy loss (~35%)
4. **Pre-process your data** - Project ground truth before training for best results on the grid path
5. **Unstructured DeepONet is improving, not solved** - Use native mesh divergence metrics for that path and treat grid projection only as an offline diagnostic

### Technical Notes

**Nyquist Mode Fix:** Spectral derivatives (`1j * k * f_hat`) break Hermitian symmetry at Nyquist frequencies. **Fix:** Zero out Nyquist modes (`k = N/2`) in both divergence computation and projection.

**Divergence-Free Dataset:** Use `channel_dataset_divfree.npz` for training. Generated by projecting original velocity fields onto divergence-free subspace.

## Citation

```bibtex
@inproceedings{pcgno2026,
  title={On Enforcing Incompressibility in Velocity-Form Neural Operators},
  author={...},
  booktitle={DT4H Workshop, MICCAI},
  year={2026}
}
```

## References

- [Neural Conservation Laws (NeurIPS 2022)](https://arxiv.org/abs/2210.01741)
- [HelmFluid (ICML 2024)](https://arxiv.org/abs/2310.10565)
- [Conservation-preserved FNO (2025)](https://arxiv.org/abs/2505.24579)
