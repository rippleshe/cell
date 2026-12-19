"""Fig 6 (Mechanism): Explaining-Away vs Pan-Cell IFN Isolation on Kang2018 (150 x 110 mm)."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _fig_common import FIG_DIR as OUT, MODEL_COLORS as COLORS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 11.2 / 2.54
RAW_DIR = FIG_DIR = OUT.parent / "results" / "paper1"


def main() -> None:
    apply_pub_style()
    d = np.load(RAW_DIR / "kang2018_repr.npz", allow_pickle=True)
    df_isg = pd.read_csv(RAW_DIR / "kang2018_raw_isg_audit.csv")
    y, s, gn = d["y_test"], d["stim_test"], list(d["gene_names"])

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.975, top=0.90, bottom=0.115, wspace=0.40, hspace=0.52)

    # (a) Raw UMI ground truth (log scale) for ISG15 across 5 key immune types
    ax_a = fig.add_subplot(gs[0, 0])
    cts_a = ["CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells", "B cells", "CD4 T cells"]
    ct_short_a = ["CD14+\nMono", "FCGR3A\nMono", "DC", "B", "CD4 T"]
    x_pos = np.arange(len(cts_a))
    w = 0.25
    ctrl_isg = [float(df_isg.loc[(df_isg.cell_type == c) & (df_isg.stim == "ctrl"), "ISG15_raw_mean"].iloc[0]) for c in cts_a]
    stim_isg = [float(df_isg.loc[(df_isg.cell_type == c) & (df_isg.stim == "stim"), "ISG15_raw_mean"].iloc[0]) for c in cts_a]
    stim_ifi = [float(df_isg.loc[(df_isg.cell_type == c) & (df_isg.stim == "stim"), "IFI6_raw_mean"].iloc[0]) for c in cts_a]
    b1 = ax_a.bar(x_pos - w, ctrl_isg, w, color="#CBD5E1", edgecolor="#475569", linewidth=0.5, label="ISG15 (Ctrl)")
    b2 = ax_a.bar(x_pos, stim_isg, w, color="#0072B2", edgecolor="none", label="ISG15 (Stim)")
    b3 = ax_a.bar(x_pos + w, stim_ifi, w, color="#E69F00", edgecolor="none", label="IFI6 (Stim)")
    for xi, val in zip(x_pos, stim_isg):
        ax_a.text(xi, val * 1.13, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4, color="#004C78", fontweight="bold")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.15, 290)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(ct_short_a, fontsize=7.5)
    ax_a.set_ylabel("Mean raw UMI count")
    ax_a.legend(loc="upper right", fontsize=6.3, handlelength=1.0, labelspacing=0.18)
    ax_a.set_title("(a) Ground Truth: Stim Raw ISG UMIs", loc="left", fontweight="bold", fontsize=8.8)

    # (b) P02 (Myeloid Chemokine/IFN) Top Gene Weights Heatmap -> shows ISG15 stolen into P02!
    ax_b = fig.add_subplot(gs[0, 1])
    genes_b = ["ISG15", "IFI6", "IFIT3", "CXCL10", "APOBEC3A", "CCL8", "CCL2", "IDO1"]
    g_idx = [gn.index(g) for g in genes_b]
    models_b = [("sklearn_CD", "sklearn-CD"), ("NNDSVD_Ortho", "NNDSVD-Ortho"), ("Tied_KKT", "Tied-KKT"), ("KKT_MU", "KKT-MU")]
    mat_b = np.zeros((len(models_b), len(genes_b)), dtype=float)
    rank_labels = []
    for ri, (mk, _) in enumerate(models_b):
        p2 = d[f"{mk}_h"][2]
        order = np.argsort(-p2)
        ranks = {int(g): int(r + 1) for r, g in enumerate(order)}
        p2_max = max(float(p2.max()), 1e-8)
        for ci, gi in enumerate(g_idx):
            mat_b[ri, ci] = float(p2[gi]) / p2_max
        rank_labels.append(ranks[g_idx[0]])
    im = ax_b.imshow(mat_b, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    for ri in range(len(models_b)):
        for ci in range(len(genes_b)):
            v = mat_b[ri, ci]
            txt = f"#{rank_labels[ri]}" if ci == 0 else f"{v:.2f}"
            ax_b.text(ci, ri, txt, ha="center", va="center",
                      fontsize=6.2 if ci > 0 else 6.8,
                      fontweight="bold" if ci == 0 else "normal",
                      color="white" if v > 0.58 else "#111827")
    ax_b.set_xticks(np.arange(len(genes_b)))
    ax_b.set_xticklabels(genes_b, rotation=32, ha="right", fontsize=7.0)
    ax_b.set_yticks(np.arange(len(models_b)))
    ax_b.set_yticklabels(["sklearn-CD", "NNDSVD-\nOrtho", "Tied-KKT", "KKT-MU"], fontsize=7.2)
    ax_b.axvline(2.5, color="#111827", linestyle="--", linewidth=0.9)
    ax_b.text(1.0, -0.60, "Pan-ISG", ha="center", fontsize=6.4, color="#B91C1C", fontweight="bold")
    ax_b.text(5.0, -0.60, "Myeloid chemokine", ha="center", fontsize=6.4, color="#374151")
    ax_b.set_title("(b) P02 Weights (ISG15 Rank)", loc="left", fontweight="bold", fontsize=8.8, pad=16)

    # (c) Pan-IFN P01 Activation in STIM cells relative to B cells (=1.0) across all 8 types
    ax_c = fig.add_subplot(gs[1, 0])
    cts_8 = ["CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells", "Megakaryocytes",
             "CD8 T cells", "NK cells", "CD4 T cells", "B cells"]
    ct_short_8 = ["CD14+", "FCGR3A", "DC", "Mega", "CD8 T", "NK", "CD4 T", "B"]
    xp8 = np.arange(len(cts_8))
    series_c = [
        ("KKT_MU", "KKT-MU", 1, COLORS["KKT-MU"], "P-", 1.6, "0.06"),
        ("Tied_KKT", "Tied-KKT", 1, COLORS["Tied-KKT"], "d--", 1.1, "0.13"),
        ("sklearn_CD", "sklearn-CD", 1, COLORS["sklearn-CD"], "^-", 1.15, "0.66"),
        ("NNDSVD_Ortho", "NNDSVD-Ortho", 1, COLORS["NNDSVD-Ortho"], "s-", 1.15, "0.70"),
    ]
    for mk, label, p_idx, col, fmt, lw, eta_s in series_c:
        cvec = d[f"{mk}_c_test"][:, p_idx]
        b_ref = float(cvec[(s == "stim") & (y == "B cells")].mean())
        vals = [float(cvec[(s == "stim") & (y == ct)].mean()) / max(b_ref, 1e-8) for ct in cts_8]
        ax_c.plot(xp8, vals, fmt, color=col, linewidth=lw, markersize=3.8, label=f"{label} (η²={eta_s})")
    ax_c.axhline(1.0, color="#6B7280", linestyle=":", linewidth=0.8)
    ax_c.set_xticks(xp8)
    ax_c.set_xticklabels(ct_short_8, rotation=28, ha="right", fontsize=7.2)
    ax_c.set_ylabel("Stim P01 / B-cell mean")
    ax_c.set_ylim(0.0, 1.18)
    ax_c.legend(loc="lower right", fontsize=6.4, handlelength=1.4, labelspacing=0.16)
    ax_c.set_title("(c) P01 Retention in Stim (Within-Stim η²)", loc="left", fontweight="bold", fontsize=8.8)

    # (d) P02 leakage check: Stim myeloid vs Stim lymphoid vs Ctrl myeloid (normalized to Stim CD14+)
    ax_d = fig.add_subplot(gs[1, 1])
    groups = [
        ("Ctrl\nCD14+", (s == "ctrl") & (y == "CD14+ Monocytes")),
        ("Ctrl\nCD4 T", (s == "ctrl") & (y == "CD4 T cells")),
        ("Stim\nCD4 T", (s == "stim") & (y == "CD4 T cells")),
        ("Stim\nB cell", (s == "stim") & (y == "B cells")),
        ("Stim\nCD14+", (s == "stim") & (y == "CD14+ Monocytes")),
    ]
    xg = np.arange(len(groups))
    bw = 0.20
    for mi, (mk, ml, col) in enumerate([
        ("KKT_MU", "KKT-MU", COLORS["KKT-MU"]),
        ("Tied_KKT", "Tied-KKT", COLORS["Tied-KKT"]),
        ("NNDSVD_Ortho", "NNDSVD-Ortho", COLORS["NNDSVD-Ortho"]),
        ("sklearn_CD", "sklearn-CD", COLORS["sklearn-CD"]),
    ]):
        cvec = d[f"{mk}_c_test"][:, 2]
        ref = float(cvec[(s == "stim") & (y == "CD14+ Monocytes")].mean())
        vals = [float(cvec[msk].mean()) / max(ref, 1e-8) for _, msk in groups]
        ax_d.bar(xg + (mi - 1.5) * bw, vals, bw, color=col, label=ml)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([gl for gl, _ in groups], fontsize=7.0)
    ax_d.set_ylabel("P02 / Stim CD14+ mean")
    ax_d.set_ylim(0.0, 1.15)
    ax_d.legend(loc="upper left", fontsize=6.4, handlelength=1.0, labelspacing=0.16)
    ax_d.set_title("(d) P02 Myeloid Specificity & Bleed", loc="left", fontweight="bold", fontsize=8.8)

    fig.savefig(OUT / "Paper1_Fig6_mechanism_isg15.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig6_mechanism_isg15.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig6_mechanism_isg15.{pdf,png}")


if __name__ == "__main__":
    main()
