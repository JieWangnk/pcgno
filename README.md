# PCGNO: Representation-Matched Incompressibility for Neural Operators

Systematic comparison of incompressibility-enforcement strategies for neural operators predicting hemodynamic velocity fields, on both regular grids and patient-specific unstructured meshes.

**Target venue:** DT4H Workshop, MICCAI 2026.
**Paper draft:** [`paper/main.tex`](paper/main.tex) (Springer LNCS, double-blind).

## Headline result

The best incompressibility mechanism depends on the **representation class** of the surrogate.

| Method                 | Repr. | L2    | Div RMS  | Wall vel. |
|------------------------|-------|-------|----------|-----------|
| FNO data-only          | grid  | 0.495 | 4.95     | —         |
| FNO + Helmholtz        | grid  | 0.527 | 1.7e-05  | —         |
| **FNO + Helm. + Reg**  | grid  | **0.521** | **1.5e-05** | —     |
| FNO + Helm. + BC       | grid  | 0.731 | 1.4e-05  | —         |
| DeepONet raw           | mesh  | 0.529 | —        | —         |
| **DeepONet + Div Reg** | mesh  | **0.472** | 0.37  | —         |
| DeepONet + Div + BC    | mesh  | 0.528 | 0.38     | **0.17**  |

- On structured grids, exact spectral Helmholtz projection delivers machine-precision conservation while keeping competitive accuracy.
- On native meshes, a local point-cloud divergence regulariser is more effective than borrowing grid projection through an auxiliary mesh-grid-mesh pipeline.
- Boundary-condition penalties hurt grid accuracy when projection is already present, but help wall-sensitive targets on the mesh.
- Radial component (uy) is the residual hard case: relative error stays near 100% across all tested methods. Treated as an honest limitation, not solved.

Sweep stability: best DeepONet config (k=12, lambda=1e-2) reaches L2 = 0.512 ± 0.003, Div RMS = 0.46, with similar performance at k=8.

## Repository layout

```
pcgno/
├── models/
│   ├── baseline.py          # FNO, U-Net, MLP backbones
│   ├── deeponet.py          # branch/trunk DeepONet
│   ├── helmholtz.py         # spectral Helmholtz projection (grid)
│   ├── pointcloud.py        # k-NN least-squares divergence (mesh)
│   ├── physics_losses.py    # divergence / momentum / BC penalties
│   ├── weak_form.py         # weak-form continuity loss
│   ├── weak_form_v2.py      # local-patch weak-form variant
│   ├── wall_metrics.py      # wall-velocity diagnostics
│   └── metrics.py           # spectral divergence + L2 metrics
├── data/
│   ├── cfd_loader.py        # OpenFOAM stenotic dataset
│   ├── stenosis_loader.py   # native-mesh DeepONet loader
│   ├── simple_channel.py    # analytical channel-flow generator
│   └── *.npz                # generated datasets (gitignored)
├── experiments/
│   ├── train_cfd.py                     # FNO trainer (grid)
│   ├── train_deeponet.py                # DeepONet trainer (mesh)
│   ├── train_deeponet_pinn.py           # DeepONet + BC variant
│   ├── trainer.py                       # shared training pipeline
│   ├── sweep_deeponet.py                # k / lambda sweep
│   ├── run_headline_experiments.py      # one-shot table reproduction
│   ├── regenerate_paper_figures.py      # paper Figure 1 + tradeoff
│   ├── evaluate_deeponet_projection.py  # offline projection diagnostic
│   ├── cfd_comparison/ deeponet/ ...    # results.json + checkpoints
│   └── figures/                          # working figure outputs
├── paper/
│   ├── main.tex                          # LNCS double-blind draft
│   └── figures/                          # publication PDFs
└── pyproject.toml
```

## Installation

```bash
cd pcgno
python -m venv venv
source venv/bin/activate
pip install -e .[full]            # torch, numpy, matplotlib, tensorboard
```

For mesh experiments you also need a working `scipy` (k-NN search) and, optionally, `pyvista` if you want to load patient-specific surface meshes.

## Reproducing the headline numbers

```bash
# Grid path: FNO + Helmholtz on the stenotic CFD dataset
python experiments/train_cfd.py --loss projection_reg --lambda_proj 1e-3 \
       --epochs 100 --output_dir experiments/cfd_comparison/fno_projection_reg

# Mesh path: DeepONet with the native point-cloud divergence regulariser
python experiments/train_deeponet.py --loss projection_reg --lambda_proj 1e-2 \
       --neighbors 12 --epochs 200 \
       --output_dir experiments/deeponet/deeponet_unstructured_projection_reg

# DeepONet hyperparameter sweep (k, lambda) x 2 seeds
python experiments/sweep_deeponet.py --output_dir experiments/deeponet_sweep
```

Each run writes `results.json` (containing `final_metrics` and `history`) and a `best_model.pt` checkpoint.

## Reproducing the paper figures

```bash
python experiments/regenerate_paper_figures.py
```

This loads the FNO `data_only` and `projection_reg` checkpoints from `experiments/cfd_comparison/`, applies hard Helmholtz projection at inference for the projection_reg model, and writes:

- `paper/figures/main_figure.{pdf,png}` — Ux / Uy / div(u) for ground truth, data-only FNO, and Helmholtz-projected FNO.
- `paper/figures/tradeoff_summary.{pdf,png}` — accuracy vs conservation scatter (FNO variants) plus DeepONet component-wise error bars.

Divergence is computed in the same normalised model space as `models/metrics.py:divergence_2d_spectral` (`domain_size=1.0`, full Nyquist row/column masking), so panel-(i) RMS in `main_figure.pdf` is directly comparable to Table 1 in the paper.

## Implementation notes

**Nyquist masking.** Spectral derivatives `1j * k * f_hat` violate Hermitian symmetry at the Nyquist frequency (`k = N/2`). Both `models/helmholtz.py` and `models/metrics.py` zero the Nyquist row and column of the Fourier coefficients before transforming back. Skipping this step is the most common reason a "machine-precision" claim fails to reproduce.

**Inference path for projection_reg.** Training adds a soft penalty
`lambda_proj * ||u - Pi(u)||^2` to the data loss, but the conservation guarantee comes from applying hard Helmholtz projection `Pi` once at inference. The figure generator and the evaluation pipeline both apply this final projection.

**Native-mesh divergence regulariser.** For DeepONet on the patient mesh, divergence is estimated from local k-NN least-squares gradient fits (`models/pointcloud.py`) and added as a soft penalty during training. This is intentionally not equivalent to exact Helmholtz projection: there is no FEM Poisson solve. It is reported in the paper as an empirical regularisation strategy, not a hard constraint.

**Cardiac phase.** The pulsatile dataset includes `phases` per sample. They enter the model as `sin(2*pi*phi)`, `cos(2*pi*phi)` channels alongside the 9 case parameters and the (x, y) coordinate grids — 13 input channels total.

## Citation

```bibtex
@inproceedings{pcgno2026,
  title     = {Representation-Matched Incompressibility Enforcement for Neural
               Operators in Hemodynamic Flow Prediction},
  author    = {Anonymous},
  booktitle = {Proceedings of the MICCAI Workshop on Digital Twin for Healthcare
               (DT4H)},
  year      = {2026}
}
```

## References

- Raissi et al., *Physics-informed neural networks*, J. Comput. Phys. 2019
- Li et al., *Fourier neural operator for parametric PDEs*, ICLR 2021
- Lu et al., *DeepONet*, Nat. Mach. Intell. 2021
- Wang et al., *HelmFluid*, ICML 2024
- Richter-Powell et al., *Neural conservation laws for PDEs*, NeurIPS 2022
