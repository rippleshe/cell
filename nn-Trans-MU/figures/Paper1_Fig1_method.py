"""Fig 1: KKT-MU Matrix-Geometry Architecture, Parameter-Free KKT Shunting & Closed-Form MU (150 x 102 mm)."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, WIDTH_IN, apply_pub_style, read_dict_table

HEIGHT_IN = 10.2 / 2.54


def _box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#2B3A4A", lw=0.9, fontsize=8.5, bold=False, sub=None, sub_y=0.28, top_y=0.72):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transData,
    )
    ax.add_patch(patch)
    cy = y + h * (top_y if sub else 0.50)
    ax.text(x + w * 0.5, cy, text, ha="center", va="center",
            fontsize=fontsize, fontweight=("bold" if bold else "normal"), color="#111827")
    if sub:
        ax.text(x + w * 0.5, y + h * sub_y, sub, ha="center", va="center",
                fontsize=8.5, color="#374151")


def _arrow(ax, x1, y1, x2, y2, color="#2B3A4A", lw=1.0, style="-|>", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def _mini_heatmap(fig, rect, mat: np.ndarray, cmap: str, vmin: float = 0.0, vmax: float = 1.0, ec: str = "#374151") -> None:
    iax = fig.add_axes(rect)
    iax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color(ec)


def main() -> None:
    apply_pub_style(with_ticks=False)
    rng = np.random.default_rng(2026)

    # Schematic non-negative matrices illustrating dimensions & Gram overlap competition
    x_sch = np.kron(np.eye(3), np.ones((5, 5))) * 0.65 + rng.uniform(0.0, 0.25, (15, 15))
    x_sch = np.clip(x_sch, 0.0, 1.0)
    w_sch = np.kron(np.eye(3), np.ones((5, 3))) * 0.85 + rng.uniform(0.0, 0.08, (15, 9))
    w_sch = np.clip(w_sch[:, :8], 0.0, 1.0)
    c_sch = np.kron(np.eye(3), np.ones((5, 3))) * 0.85 + rng.uniform(0.0, 0.08, (15, 9))
    c_sch = np.clip(c_sch[:, :8], 0.0, 1.0)
    h_sch = np.kron(np.eye(3), np.ones((3, 5))) * 0.85 + rng.uniform(0.0, 0.08, (9, 15))
    h_sch = np.clip(h_sch[:8, :], 0.0, 1.0)
    hh_sch = np.eye(8) * 0.90 + 0.22 * (rng.random((8, 8)) < 0.35)
    hh_sch = 0.5 * (hh_sch + hh_sch.T)
    np.fill_diagonal(hh_sch, 0.95)
    hh_sch = np.clip(hh_sch, 0.0, 1.0)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    ax1 = fig.add_axes([0.02, 0.48, 0.96, 0.49])
    ax2 = fig.add_axes([0.02, 0.03, 0.96, 0.41])

    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.75)
            sp.set_color("#1F2937")

    # ---- Panel (a): Minimalist 2-Matrix KKT-MU Forward Architecture ----
    ax1.text(0.015, 0.93, "(a) Decoupled Positive Proposal & Parameter-Free KKT Divisive Shunting",
             fontsize=9.5, fontweight="bold", va="center", color="#111827")

    _box(ax1, 0.14, 0.75, 0.74, 0.125,
         "NNDSVD + 20 Ortho-NMF Anchor -> deterministic positive W (G x K) & H (K x G)",
         fc="#FFFBEB", ec="#B45309", lw=0.85, fontsize=8.5, bold=False)

    _box(ax1, 0.024, 0.16, 0.145, 0.52, "Input X", fc="#EEF4FB", ec="#0072B2", bold=True,
         sub=r"$N \times G\ (\geq 0)$", top_y=0.83, sub_y=0.14)
    _box(ax1, 0.205, 0.16, 0.215, 0.52, "Marker Proposal", fc="#EBF7F2", ec="#009E73", bold=True,
         sub=r"$C_0 = X W\ \ (W \neq H^{\mathsf{T}})$", top_y=0.83, sub_y=0.14)
    _box(ax1, 0.456, 0.16, 0.282, 0.52, "KKT Divisive Shunt", fc="#FFF4E6", ec="#D55E00", lw=1.2, bold=True,
         sub=r"$C = C_0 \odot \frac{X H^{\mathsf{T}}}{C_0 (H H^{\mathsf{T}}) + \varepsilon}$", top_y=0.83, sub_y=0.14)
    _box(ax1, 0.774, 0.16, 0.202, 0.52, r"Decode $\widehat{X} = CH$", fc="#F5EEF8", ec="#6A1B9A", bold=True,
         sub=r"$\mathcal{L}_{\mathrm{MSE}}$ ($N\times K \cdot K\times G$)", top_y=0.83, sub_y=0.14)

    _mini_heatmap(fig, [0.068, 0.640, 0.064, 0.085], x_sch, "Blues", ec="#0072B2")
    _mini_heatmap(fig, [0.275, 0.640, 0.072, 0.085], w_sch, "Greens", ec="#009E73")
    _mini_heatmap(fig, [0.552, 0.640, 0.088, 0.085], hh_sch, "Oranges", vmax=1.0, ec="#D55E00")
    _mini_heatmap(fig, [0.775, 0.640, 0.044, 0.085], c_sch, "Purples", ec="#6A1B9A")
    _mini_heatmap(fig, [0.832, 0.640, 0.095, 0.085], h_sch, "Purples", ec="#6A1B9A")

    _arrow(ax1, 0.174, 0.42, 0.200, 0.42)
    _arrow(ax1, 0.425, 0.42, 0.451, 0.42)
    _arrow(ax1, 0.743, 0.42, 0.769, 0.42)

    _arrow(ax1, 0.312, 0.745, 0.312, 0.688, color="#B45309", lw=0.85, ls="--")
    _arrow(ax1, 0.875, 0.745, 0.875, 0.688, color="#B45309", lw=0.85, ls="--")

    ax1.text(0.50, 0.075,
             r"Constraints: Only 2 params ($W \geq 10^{-8},\ H \geq 10^{-10}$); 0 extra lateral weights; homogeneous $C(\alpha X)=\alpha C(X)$",
             ha="center", va="center", fontsize=8.5, color="#374151")

    # ---- Panel (b): Closed-Form Alternating MU Loop & OOS Inference ----
    ax2.text(0.015, 0.90, "(b) Exact Closed-Form Alternating Multiplicative Updates & Zero-Refit Inference",
             fontsize=9.5, fontweight="bold", va="center", color="#111827")

    _box(ax2, 0.022, 0.10, 0.276, 0.68,
         "Step 1: Encoder W (H fixed)", fc="#EBF7F2", ec="#009E73", bold=True, top_y=0.76, sub_y=0.33,
         sub="Closed-Form Quadratic MU\n" + r"$W \leftarrow W \odot \frac{Q H^{\mathsf{T}}}{(Q W)(H H^{\mathsf{T}})}$" + "\n(no LR, no autograd, 0% inc.)")

    _box(ax2, 0.398, 0.10, 0.272, 0.68,
         "Step 2: Dictionary H (C fixed)", fc="#EEF4FB", ec="#0072B2", bold=True, top_y=0.76, sub_y=0.33,
         sub="De-spiked Ortho-MU\n" + r"$\beta=0.35,\ \gamma=0$" + "\n(uses KKT-refined C)")

    _box(ax2, 0.700, 0.49, 0.282, 0.35,
         r"Row $L_1$ Decoupling", fc="#F5EEF8", ec="#6A1B9A", bold=True, top_y=0.76, sub_y=0.31,
         sub=r"$\bar{H}_{k:} = H_{k:}/\|H_{k:}\|_1$" + "\n" + r"$\bar{C}_{:k} = \|H_{k:}\|_1 C_{:k}$")

    qpath = DATA / "query_scaling_summary.csv"
    sub_oos = "7.3ms GPU | 68ms E2E\n98ms CPU (50k PBMC68k)"
    if qpath.exists():
        qs = read_dict_table(qpath, ("device", "n_query", "model"))
        if ("gpu_cuda", "50000", "KKT-MU") in qs and ("cpu_1t", "50000", "KKT-MU") in qs and ("cpu_1t", "50000", "sklearn-CD") in qs:
            ker_ms = qs[("gpu_cuda", "50000", "KKT-MU")]["kernel_ms_mean"]
            gpu_ms = qs[("gpu_cuda", "50000", "KKT-MU")]["query_ms_mean"]
            cpu_ms = qs[("cpu_1t", "50000", "KKT-MU")]["query_ms_mean"]
            sk_ms = qs[("cpu_1t", "50000", "sklearn-CD")]["query_ms_mean"]
            nnd_cpu = qs.get(("cpu_1t", "50000", "NNDSVD-Ortho"), {}).get("query_ms_mean", 0.0)
            nnd_gpu = qs.get(("gpu_cuda", "50000", "NNDSVD-Ortho"), {}).get("kernel_ms_mean", 0.0)
            cpu_part = f"{cpu_ms:.0f}ms CPU ({sk_ms/cpu_ms:.0f}x CD" + (f", {nnd_cpu/cpu_ms:.1f}x NND)" if nnd_cpu > 0 else ")")
            gpu_part = f"{ker_ms:.1f}ms GPU ({nnd_gpu/ker_ms:.1f}x) | {gpu_ms:.0f}ms E2E" if nnd_gpu > 0 else f"{ker_ms:.1f}ms GPU | {gpu_ms:.0f}ms E2E"
            sub_oos = f"{cpu_part}\n{gpu_part}"

    _box(ax2, 0.700, 0.08, 0.282, 0.33,
         "Zero-Refit OOS Query", fc="#FFF4E6", ec="#D55E00", bold=True, top_y=0.74, sub_y=0.31,
         sub=sub_oos)

    _arrow(ax2, 0.305, 0.52, 0.391, 0.52, color="#0072B2", lw=1.1, rad=-0.10)
    _arrow(ax2, 0.391, 0.36, 0.305, 0.36, color="#009E73", lw=1.1, rad=-0.10)
    _arrow(ax2, 0.674, 0.58, 0.696, 0.63, color="#6A1B9A", lw=1.0)
    _arrow(ax2, 0.841, 0.485, 0.841, 0.415, color="#D55E00", lw=1.0)

    ax2.text(0.348, 0.63, r"KKT $C$", ha="center", va="center", fontsize=8.5, color="#0072B2")
    ax2.text(0.348, 0.25, r"update $H$", ha="center", va="center", fontsize=8.5, color="#009E73")

    fig.savefig(OUT / "Paper1_Fig1_method.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig1_method.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig1_method.{pdf,png}")


if __name__ == "__main__":
    main()
