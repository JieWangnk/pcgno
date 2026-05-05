"""Regenerate paper figures: main field-comparison figure and accuracy/conservation tradeoff.

Outputs:
  paper/figures/main_figure.{pdf,png}  -- Ux, Uy, div(u) for GT vs data-only vs Helmholtz
  paper/figures/tradeoff_summary.{pdf,png}  -- accuracy-vs-conservation scatter + DeepONet bars

Run from repo root:
  python experiments/regenerate_paper_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.train_cfd import CFDDataset  # noqa: E402
from models import FNO2d, HelmholtzProjection  # noqa: E402

PAPER_FIG_DIR = REPO / "paper" / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "data_only": "#d62728",
    "projection": "#1f77b4",
    "projection_reg": "#2ca02c",
    "proj_bc": "#9467bd",
    "deeponet_raw": "#ff7f0e",
    "deeponet_div": "#17becf",
    "deeponet_div_bc": "#8c564b",
}

RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.0,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def load_models():
    in_ch = 13
    m_data = FNO2d(in_channels=in_ch, out_channels=3, width=64, modes1=24, modes2=8)
    m_proj = FNO2d(in_channels=in_ch, out_channels=3, width=64, modes1=24, modes2=8)
    m_data.load_state_dict(
        torch.load(REPO / "experiments/cfd_comparison/fno_data_only/best_model.pt",
                   map_location="cpu", weights_only=False))
    m_proj.load_state_dict(
        torch.load(REPO / "experiments/cfd_comparison/fno_projection_reg/best_model.pt",
                   map_location="cpu", weights_only=False))
    m_data.eval(); m_proj.eval()
    return m_data, m_proj


def pick_sample(test_ds: CFDDataset) -> int:
    """Pick a sample with strong, visible Ux structure (high Re, mid-cycle phase)."""
    re = test_ds.params[:, 3]
    sev = test_ds.params[:, 0]
    phase = test_ds.phases
    score = re / re.max() + sev / sev.max() - np.abs(phase - 0.25) * 2.0
    return int(np.argmax(score))


def predict(model: FNO2d, ds: CFDDataset, idx: int, project: bool = False):
    """Return (denormalised, normalised) (3, H, W) predictions. If project=True, apply
    Helmholtz projection on (Ux, Uy) in normalised model space (matching the paper's
    projection_reg inference path and Table 1's div RMS metric)."""
    sample = ds[idx]
    x = sample["input"].unsqueeze(0)
    with torch.no_grad():
        y = model(x)
        if project:
            uv = y[:, :2]
            uv_proj = HelmholtzProjection()(uv)
            y = torch.cat([uv_proj, y[:, 2:]], dim=1)
        y_norm = y[0].cpu().numpy()
    y_phys = np.empty_like(y_norm)
    y_phys[0] = y_norm[0] * ds.Ux_std + ds.Ux_mean
    y_phys[1] = y_norm[1] * ds.Uy_std + ds.Uy_mean
    y_phys[2] = y_norm[2] * ds.P_std + ds.P_mean
    return y_phys, y_norm


def spectral_div(ux: np.ndarray, uy: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Spectral divergence with full Nyquist row/column masking, matching
    models/metrics.py:divergence_2d_spectral so panel RMS values are comparable
    to the paper's Table 1."""
    H, W = ux.shape
    kx = 2 * np.pi * np.fft.fftfreq(H, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(W, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    div_hat = 1j * KX * np.fft.fft2(ux) + 1j * KY * np.fft.fft2(uy)
    if H % 2 == 0:
        div_hat[H // 2, :] = 0.0
    if W % 2 == 0:
        div_hat[:, W // 2] = 0.0
    return np.real(np.fft.ifft2(div_hat))


def panel_label(ax, txt: str):
    ax.text(0.015, 0.92, txt, transform=ax.transAxes,
            fontsize=9, fontweight="bold", color="white",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none",
                      boxstyle="round,pad=0.18"))


def draw_field_row(fig, axes, fields, titles, cmap, norm, row_label, show_xticks):
    """Render one row of fields with shared colorbar appended on the right."""
    ims = []
    for ax, f, t in zip(axes, fields, titles):
        im = ax.imshow(f.T, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                       interpolation="nearest")
        ims.append(im)
        ax.set_title(t, pad=4)
        ax.set_yticks([0, f.shape[1] - 1])
        ax.set_yticklabels(["0", "1"])
        if show_xticks:
            ax.set_xticks([0, f.shape[0] // 2, f.shape[0] - 1])
            ax.set_xticklabels(["0", "L/2", "L"])
            ax.set_xlabel("axial coordinate")
        else:
            ax.set_xticks([])
    axes[0].set_ylabel(row_label, labelpad=2)
    cbar = fig.colorbar(ims[0], ax=axes, orientation="vertical",
                        fraction=0.022, pad=0.012, aspect=14)
    cbar.ax.tick_params(labelsize=7)
    return cbar


def make_main_figure():
    plt.rcParams.update(RC)

    test_ds = CFDDataset(str(REPO / "data/cfd_divfree_with_phase.npz"), split="test")
    idx = pick_sample(test_ds)
    print(f"  sample idx={idx}, Re={test_ds.params[idx, 3]:.0f}, "
          f"severity={test_ds.params[idx, 0]:.2f}, phase={test_ds.phases[idx]:.2f}")

    m_data, m_proj = load_models()
    pred_data, pred_data_n = predict(m_data, test_ds, idx, project=False)
    pred_proj, pred_proj_n = predict(m_proj, test_ds, idx, project=True)
    gt = np.stack([test_ds.Ux[idx], test_ds.Uy[idx], test_ds.P[idx]], axis=0)
    gt_norm = np.stack([
        (gt[0] - test_ds.Ux_mean) / (test_ds.Ux_std + 1e-8),
        (gt[1] - test_ds.Uy_mean) / (test_ds.Uy_std + 1e-8),
    ], axis=0).astype(np.float64)

    H, W = gt.shape[1:]
    # Divergence is computed in the same normalised model space and with the same
    # domain_size=1.0 convention used by models/metrics.py and HelmholtzProjection,
    # so the panel-(i) RMS matches the paper's Table 1 entry quantitatively.
    dx = 1.0 / H
    dy = 1.0 / W
    div_data = spectral_div(pred_data_n[0].astype(np.float64),
                            pred_data_n[1].astype(np.float64), dx, dy)
    div_proj = spectral_div(pred_proj_n[0].astype(np.float64),
                            pred_proj_n[1].astype(np.float64), dx, dy)

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 4.0), constrained_layout=True)

    ux_lim = float(np.percentile(np.abs(gt[0]), 99))
    uy_lim = float(np.percentile(np.abs(gt[1]), 99))
    div_lim = float(np.percentile(np.abs(div_data), 99)) or 1e-3
    norm_ux = TwoSlopeNorm(vmin=-ux_lim, vcenter=0.0, vmax=ux_lim)
    norm_uy = TwoSlopeNorm(vmin=-uy_lim, vcenter=0.0, vmax=uy_lim)
    norm_div = TwoSlopeNorm(vmin=-div_lim, vcenter=0.0, vmax=div_lim)

    titles = ["Ground truth", "Data-only FNO", "Helmholtz-projected FNO"]
    draw_field_row(fig, axes[0], [gt[0], pred_data[0], pred_proj[0]], titles,
                   "RdBu_r", norm_ux, r"$u_x$", show_xticks=False)
    draw_field_row(fig, axes[1], [gt[1], pred_data[1], pred_proj[1]],
                   ["", "", ""], "RdBu_r", norm_uy, r"$u_y$", show_xticks=False)

    div_gt = spectral_div(gt_norm[0], gt_norm[1], dx, dy)
    draw_field_row(fig, axes[2], [div_gt, div_data, div_proj],
                   ["", "", ""], "RdBu_r", norm_div,
                   r"$\nabla\!\cdot\!\mathbf{u}$ (normalised)",
                   show_xticks=True)

    rms_gt = float(np.sqrt(np.mean(div_gt ** 2)))
    rms_data = float(np.sqrt(np.mean(div_data ** 2)))
    rms_proj = float(np.sqrt(np.mean(div_proj ** 2)))
    rms_text = [(0, f"RMS\n{rms_gt:.2f}", "black"),
                (1, f"RMS\n{rms_data:.2f}", PALETTE["data_only"]),
                (2, f"RMS\n{rms_proj:.1e}", PALETTE["projection_reg"])]
    for col, txt, col_color in rms_text:
        axes[2, col].text(0.985, 0.95, txt, transform=axes[2, col].transAxes,
                          ha="right", va="top", fontsize=7.5, color=col_color,
                          bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                                    boxstyle="round,pad=0.18"))

    labels = list("abcdefghi")
    for ax, lab in zip(axes.ravel(), labels):
        panel_label(ax, f"({lab})")

    out_pdf = PAPER_FIG_DIR / "main_figure.pdf"
    out_png = PAPER_FIG_DIR / "main_figure.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  wrote {out_pdf}  ({out_pdf.stat().st_size/1024:.0f} kB)")
    print(f"  wrote {out_png}  ({out_png.stat().st_size/1024:.0f} kB)")


def collect_metrics():
    """Pull headline metrics from results.json files matching the paper's Table 1."""
    runs = {
        "FNO\ndata-only":      "experiments/cfd_comparison/fno_data_only/results.json",
        "FNO\n+ Helmholtz":    "experiments/cfd_comparison/fno_projection/results.json",
        "FNO\n+ Helm. + Reg":  "experiments/cfd_comparison/fno_projection_reg/results.json",
        "FNO\n+ Helm. + BC":   "experiments/cfd_pinn/fno_proj_bc/results.json",
    }
    out = {}
    for label, rel in runs.items():
        p = REPO / rel
        if not p.exists():
            print(f"  missing {rel}")
            continue
        m = json.load(open(p))["final_metrics"]
        out[label] = {
            "l2": float(m["l2_error"]),
            "l2_std": float(m.get("l2_std", 0.0)),
            "div": float(m["div_rms"]),
        }
    return out


def collect_deeponet():
    runs = {
        "DeepONet\nraw":        "experiments/deeponet/deeponet_unstructured/results.json",
        "DeepONet\n+ Div Reg":  "experiments/deeponet/deeponet_unstructured_projection_reg/results.json",
        "DeepONet\n+ Div + BC": "experiments/deeponet/deeponet_unstructured_projection_reg_bc/results.json",
    }
    out = {}
    for label, rel in runs.items():
        p = REPO / rel
        if not p.exists():
            continue
        m = json.load(open(p))["final_metrics"]
        out[label] = {
            "l2": float(m["l2_error"]),
            "l2_std": float(m.get("l2_std", 0.0)),
            "ux": float(m.get("Ux_error", np.nan)),
            "uy": float(m.get("Uy_error", np.nan)),
            "p":  float(m.get("P_error", np.nan)),
        }
    return out


def make_tradeoff_figure():
    plt.rcParams.update(RC)
    fno = collect_metrics()
    deep = collect_deeponet()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(8.4, 3.4),
                                     gridspec_kw={"width_ratios": [1.0, 1.0]},
                                     constrained_layout=True)

    label_colors = {
        "FNO\ndata-only":     PALETTE["data_only"],
        "FNO\n+ Helmholtz":   PALETTE["projection"],
        "FNO\n+ Helm. + Reg": PALETTE["projection_reg"],
        "FNO\n+ Helm. + BC":  PALETTE["proj_bc"],
    }
    label_offsets = {
        "FNO\ndata-only":     (10, -2),
        "FNO\n+ Helmholtz":   (-10, 22),
        "FNO\n+ Helm. + Reg": (10, 14),
        "FNO\n+ Helm. + BC":  (-12, -22),
    }
    for label, m in fno.items():
        c = label_colors.get(label, "gray")
        x, y = m["l2"], max(m["div"], 1e-6)
        ax_l.scatter(x, y, s=80, c=c, edgecolor="black", linewidth=0.7, zorder=3)
        dx, dy = label_offsets.get(label, (8, 8))
        ha = "left" if dx >= 0 else "right"
        ax_l.annotate(label.replace("\n", " "), xy=(x, y),
                      xytext=(dx, dy), textcoords="offset points",
                      fontsize=8, color=c, ha=ha,
                      arrowprops=dict(arrowstyle="-", color=c, lw=0.6,
                                      shrinkA=5, shrinkB=2))
    ax_l.set_yscale("log")
    ax_l.set_xlim(0.45, 0.80)
    ax_l.set_ylim(1e-6, 30.0)
    ax_l.set_xlabel("L2 error  (lower is better)")
    ax_l.set_ylabel(r"Divergence RMS  $|\nabla\!\cdot\!\mathbf{u}|$  (lower is better)")
    ax_l.set_title("Grid-based methods: accuracy vs conservation", pad=6)
    ax_l.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax_l.axhspan(1e-6, 1e-3, color="#2ca02c", alpha=0.07, zorder=0)
    ax_l.text(0.79, 1.5e-6, "machine-precision\nconservation",
              fontsize=7.5, color="#2ca02c", ha="right", va="bottom",
              style="italic")

    labels = list(deep.keys())
    x = np.arange(len(labels))
    w = 0.26
    ux = [deep[k]["ux"] for k in labels]
    uy = [deep[k]["uy"] for k in labels]
    p_ = [deep[k]["p"] for k in labels]
    ax_r.bar(x - w, ux, w, label=r"$u_x$ rel. err.", color=PALETTE["deeponet_raw"],
             edgecolor="black", linewidth=0.4)
    ax_r.bar(x,     uy, w, label=r"$u_y$ rel. err.", color=PALETTE["deeponet_div"],
             edgecolor="black", linewidth=0.4)
    ax_r.bar(x + w, p_, w, label=r"$p$ rel. err.",   color=PALETTE["deeponet_div_bc"],
             edgecolor="black", linewidth=0.4)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels, fontsize=8)
    ax_r.set_ylim(0, max(uy) * 1.18)
    ax_r.set_ylabel("relative error")
    ax_r.set_title("DeepONet on native mesh: component-wise error", pad=6)
    ax_r.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax_r.legend(loc="upper right", framealpha=0.92, frameon=True)
    ax_r.set_axisbelow(True)
    for xi, vals in zip(x, zip(ux, uy, p_)):
        for off, v in zip([-w, 0, w], vals):
            ax_r.text(xi + off, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                      fontsize=6.8, color="black")

    panel_label(ax_l, "(a)")
    panel_label(ax_r, "(b)")

    out_pdf = PAPER_FIG_DIR / "tradeoff_summary.pdf"
    out_png = PAPER_FIG_DIR / "tradeoff_summary.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  wrote {out_pdf}  ({out_pdf.stat().st_size/1024:.0f} kB)")
    print(f"  wrote {out_png}  ({out_png.stat().st_size/1024:.0f} kB)")


if __name__ == "__main__":
    print("[1/2] main field-comparison figure")
    make_main_figure()
    print("[2/2] tradeoff + DeepONet figure")
    make_tradeoff_figure()
    print("done.")
