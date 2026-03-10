# PCGNO: Physics-Constrained Neural Operators

Systematic comparison of incompressibility enforcement strategies for velocity-form neural surrogates.

**Target:** DT4H MICCAI 2026 (June 20 deadline)

## Key Finding

**Projection-aware training with soft regularization achieves both high accuracy and near-perfect conservation:**

| Method | L2 Error | Div RMS | L2 Cost | Div Improvement |
|--------|----------|---------|---------|-----------------|
| data_only (baseline) | 0.15 | 9.18 | 1.0x | 1x |
| strong_physics | 0.47 | 2.81 | 3.1x | 3.3x |
| projection (hard) | 0.51 | 0.11 | 3.4x | 84x |
| **projection_reg (ours)** | **0.32** | **0.006** | **2.1x** | **1323x** |

## Methods Compared

1. **data_only** - Pure data-driven, no physics constraints
2. **strong_physics** - Pointwise divergence penalty loss
3. **weak_physics** - Integral-form continuity loss
4. **projection** - Helmholtz projection at inference (hard constraint)
5. **projection_reg** - Soft regularizer during training + hard projection at inference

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
│   ├── weak_form.py     # Physics loss functions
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

## Results

### Comparison (FNO, 100 epochs, 500 samples)

| Method | L2 Error | Div RMS |
|--------|----------|---------|
| data_only | 0.15 | 9.18 |
| strong_physics (λ=0.001) | 0.47 | 2.81 |
| weak_physics (λ=0.01) | 0.50 | 11.78 |
| projection | 0.51 | 0.11 |
| **projection_reg (λ=0.001)** | **0.32** | **0.006** |

### Key Insights

1. **Weak-form loss doesn't help** - Integral formulation doesn't translate well to neural operators
2. **Hard projection hurts accuracy** - Removes signal the network learned to predict
3. **Soft regularizer + hard projection = best of both** - Network learns near-div-free outputs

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
