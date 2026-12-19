"""Supp Fig S3: HCA Held-Out Biology, Subject Query Fidelity & Kang2018 Disentanglement (150 x 124 mm)."""
from __future__ import annotations

import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, MODEL_COLORS as COLORS, MODEL_MARKERS as MARKERS, WIDTH_IN, apply_pub_style, read_dict_table

HEIGHT_IN = 12.4 / 2.54
CT_COLORS = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#F0E442", "#7F8C8D", "#332288", "#882255", "#44AA99",
]


def main() -> None:
    apply_pub_style()
    b = np.load(DATA / "fig4_bio_bundle.npz", allow_pickle=True)
    umap_xy = b["hca_umap"]
    y_all = b["hca_y"].astype(str)
    c_mat = b["hca_c"]
    h_mat = b["hca_h"]
    genes = b["hca_genes"].astype(str)

    hc_s = {}
    with (DATA / "hca_by_seed.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = hc_s.setdefault(r["model"], {"mse": [], "ms": []})
            d["mse"].append(float(r["test_mse"]))
            d["ms"].append(float(r["infer_s"]) * 1000.0)
    kg = read_dict_table(DATA / "kang2018_summary.csv", ("model",))

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    ax_a = fig.add_axes([0.070, 0.58, 0.255, 0.35])
    ax_b = fig.add_axes([0.385, 0.58, 0.220, 0.35])
    cax_b = fig.add_axes([0.613, 0.58, 0.012, 0.35])
    ax_c = fig.add_axes([0.785, 0.58, 0.195, 0.35])

    short_map = {
        "Ventricular_Cardiomyocyte": "V.Cardio", "Atrial_Cardiomyocyte": "A.Cardio",
        "Endothelial": "Endo", "Fibroblast": "Fibro", "Pericytes": "Peric",
        "Smooth_muscle_cells": "SMC", "Myeloid": "Myeloid", "Lymphoid": "Lymph",
        "Adipocytes": "Adip", "Neuronal": "Neuro", "Mesothelial": "Mesoth",
    }
    cts = [k for k in short_map if (y_all == k).any()]
    for i, ct in enumerate(cts):
        m = y_all == ct
        ax_a.scatter(umap_xy[m, 0], umap_xy[m, 1], s=1.8, alpha=0.68,
                     color=CT_COLORS[i % len(CT_COLORS)], edgecolors="none", label=short_map[ct], rasterized=True)
    ylo, yhi = np.quantile(umap_xy[:, 1], [0.002, 0.998])
    ax_a.set_ylim(ylo - 10.5, yhi + 1.5)
    ax_a.set_xlabel("UMAP 1")
    ax_a.set_ylabel("UMAP 2")
    ax_a.legend(loc="lower center", ncol=3, markerscale=2.2, handletextpad=0.02,
                columnspacing=0.14, labelspacing=0.12, borderaxespad=0.10, fontsize=6.4)
    ax_a.set_title("(a) HCA Test Subjects", loc="left", fontweight="bold")

    usage = c_mat[:, 14].astype(float)
    q_hi = float(np.quantile(usage, 0.99))
    u_plot = np.clip(usage / max(q_hi, 1e-8), 0.0, 1.0)
    order = np.argsort(u_plot)
    sc_plot = ax_b.scatter(umap_xy[order, 0], umap_xy[order, 1], c=u_plot[order], cmap="viridis",
                           s=1.9, alpha=0.82, edgecolors="none", vmin=0.0, vmax=1.0, rasterized=True)
    cb = fig.colorbar(sc_plot, cax=cax_b)
    cb.ax.tick_params(labelsize=7.5, direction="in", width=0.6)
    ax_b.set_ylim(ylo - 10.5, yhi + 1.5)
    ax_b.set_xlabel("UMAP 1")
    ax_b.set_ylabel("UMAP 2")
    ax_b.set_title("(b) P14 (V.Cardio/MYL2)", loc="left", fontweight="bold")

    prog_specs = [(14, "P14", "#0072B2"), (2, "P02", "#E69F00"), (15, "P15", "#009E73"), (5, "P05", "#D55E00")]
    labels_g, vals_g, bar_cols = [], [], []
    for pid, plab, col in prog_specs:
        for gi in np.argsort(-h_mat[pid])[:3][::-1]:
            labels_g.append(f"{genes[gi]} ({plab})")
            vals_g.append(float(h_mat[pid, gi]))
            bar_cols.append(col)
    yp = np.arange(len(labels_g))
    ax_c.barh(yp, vals_g, color=bar_cols, height=0.72, edgecolor="#1F2937", linewidth=0.35)
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels(labels_g, fontsize=7.4)
    ax_c.set_xlabel(r"Weight $\bar{H}_{kg}$")
    ax_c.set_xlim(0, max(vals_g) * 1.62)
    hc_sum = read_dict_table(DATA / "hca_summary.csv", ("model",))
    hc_st = read_dict_table(DATA / "hca_stability.csv", ("model",))
    cos_hca = hc_st[("KKT-MU",)]["pair_cos_mean"]
    leid_hca = hc_sum[("KKT-MU",)]["test_leiden_ari"]
    ax_c.text(0.95, 0.72, f"3-seed\ncos={cos_hca:.3f}\nLeid={leid_hca:.3f}", transform=ax_c.transAxes,
              ha="right", va="center", fontsize=6.8, color="#111827",
              bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#0072B2", alpha=0.92))
    ax_c.set_title("(c) Cardiac Markers", loc="left", fontweight="bold")

    ax_d = fig.add_axes([0.090, 0.095, 0.215, 0.32])
    ax_e = fig.add_axes([0.420, 0.095, 0.215, 0.32])
    ax_f = fig.add_axes([0.750, 0.095, 0.215, 0.32])

    mods = ["KKT-MU", "NoKKT-MU", "Tied-KKT", "scPNMF", "NNDSVD-Ortho", "sklearn-CD", "Ortho-NMF", "MU-NMF"]
    short_leg = {
        "KKT-MU": "KKT-MU", "NoKKT-MU": "NoKKT", "Tied-KKT": "Tied", "scPNMF": "scPNMF",
        "NNDSVD-Ortho": "NND-Orth", "sklearn-CD": "skl-CD", "Ortho-NMF": "Ortho", "MU-NMF": "MU",
    }
    # (d) Kang2018 IFN Isolation: Identity Contamination (ct_eta2) vs Stim AUC
    for m in mods:
        ax_d.plot(kg[(m,)]["ifn_ct_eta2"], kg[(m,)]["ifn_auc"], marker=MARKERS[m], color=COLORS[m], linestyle="none",
                  markersize=7.0 if m == "KKT-MU" else 5.4, markeredgecolor="#111827", markeredgewidth=0.6,
                  label=short_leg[m], zorder=4 if m == "KKT-MU" else 3)
    ax_d.set_xlim(-0.01, 0.19)
    ax_d.set_ylim(0.928, 1.000)
    ax_d.set_xlabel(r"IFN identity leakage ($\eta^2_{\mathrm{cell}}$)")
    ax_d.set_ylabel(r"IFN-$\beta$ Stim AUC")
    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.51, 0.475), ncol=8,
               fontsize=6.8, handletextpad=0.08, columnspacing=0.35)
    ax_d.set_title("(d) Kang IFN Isolation", loc="left", fontweight="bold")

    # (e) HCA Held-Out Subject MSE vs Query Time
    draw_e = [m for m in mods if m != "Tied-KKT"] + ["Tied-KKT"]
    for m in draw_e:
        d = hc_s[m]
        mx, sx = float(np.mean(d["ms"])), float(np.std(d["ms"]))
        my, sy = float(np.mean(d["mse"])), float(np.std(d["mse"]))
        msize = 7.0 if m == "KKT-MU" else (3.6 if m == "Tied-KKT" else (6.2 if m == "scPNMF" else 5.4))
        zord = 5 if m in ("KKT-MU", "Tied-KKT") else 3
        ax_e.errorbar(mx, my, xerr=sx, yerr=sy, fmt=MARKERS[m], color=COLORS[m],
                      markersize=msize, markeredgecolor="#111827",
                      markeredgewidth=0.6, elinewidth=0.9, capsize=2.0, zorder=zord)
    ax_e.text(12.0, 0.1897, "scPNMF / Tied\n(~0.190 overlap)", fontsize=6.5, color="#374151", va="center", ha="left")
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.30, 2000.0)
    ax_e.set_ylim(0.175, 0.193)
    ax_e.set_xlabel("HCA query / refit (ms, log)")
    ax_e.set_ylabel("Query MSE (lower better)")
    ax_e.set_title("(e) HCA MSE vs Time", loc="left", fontweight="bold")

    # (f) Kang2018 Biological Co-Activation: Off-Diagonal Crosstalk vs Natural Doublet AUC
    for m in mods:
        ax_f.scatter(kg[(m,)]["h_offdiag_cos"], kg[(m,)]["dbl_auc"], marker=MARKERS[m], s=42 if m == "KKT-MU" else 34,
                     color=COLORS[m], edgecolors="#111827", linewidth=0.6, zorder=4 if m == "KKT-MU" else 3)
    ax_f.set_xlim(0.00, 0.29)
    ax_f.set_ylim(0.580, 0.678)
    ax_f.set_xlabel("Program crosstalk (OffCos)")
    ax_f.set_ylabel("Natural doublet AUROC")
    ax_f.set_title("(f) Crosstalk vs Doublet", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Supp_S3_hca_and_transfer.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Supp_S3_hca_and_transfer.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Supp_S3_hca_and_transfer.{pdf,png}")


if __name__ == "__main__":
    main()
