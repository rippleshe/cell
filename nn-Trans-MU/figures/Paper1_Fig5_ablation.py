"""Fig 5: 10-Model Comprehensive Benchmark, Real PBMC68k 50k Scaling & Paired Gains (150 x 148 mm)."""
from __future__ import annotations

import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import (
    DATA_DIR as DATA,
    FIG_DIR as OUT,
    MODEL_COLORS as COLORS,
    MODEL_MARKERS as MARKERS,
    WIDTH_IN,
    apply_pub_style,
    read_dict_table,
)

HEIGHT_IN = 14.8 / 2.54


def _plot_paired_diff(
    ax,
    labels: list[str],
    diffs_by_model: list[np.ndarray],
    xlabel: str,
    title: str,
    positive_means_kkt_better: bool = True,
) -> None:
    y_pos = np.arange(len(labels))
    ax.axvline(0.0, linestyle="--", color="#111827", linewidth=0.9)
    for i, vals in enumerate(diffs_by_model):
        med = float(np.median(vals))
        q25, q75 = float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
        good = (med > 0) if positive_means_kkt_better else (med < 0)
        col = "#0072B2" if good else "#D55E00"
        ax.plot([q25, q75], [i, i], color=col, linewidth=2.2, zorder=2)
        ax.scatter(vals, [i] * len(vals), s=13, color=col, alpha=0.35, edgecolors="none", zorder=3)
        ax.scatter([med], [i], s=36, color=col, edgecolors="#111827", linewidth=0.6, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")


def main() -> None:
    apply_pub_style()

    kg = read_dict_table(DATA / "kang2018_summary.csv", ("model",))
    hc = read_dict_table(DATA / "hca_summary.csv", ("model",))
    pb = read_dict_table(DATA / "pbmc68k_summary.csv", ("model",))
    qscale = read_dict_table(DATA / "query_scaling_summary.csv", ("device", "n_query", "model"))

    sim_ec_all: dict[tuple[str, str, str], float] = {}
    sim_eh_all: dict[tuple[str, str, str], float] = {}
    with (DATA / "sim_noise_metrics.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ec_k = "e_c_oos" if "e_c_oos" in r and r["e_c_oos"] != "" else "e_c"
            sim_ec_all[(r["noise"], r["sim_seed"], r["model"])] = float(r[ec_k])
            sim_eh_all[(r["noise"], r["sim_seed"], r["model"])] = float(r["e_h"])

    fig, axes = plt.subplots(3, 2, figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    fig.subplots_adjust(left=0.175, right=0.975, top=0.955, bottom=0.070, wspace=0.45, hspace=0.44)

    # (a) 11-Model Benchmark Summary across Core Same-Space Axes
    ax_a = axes[0, 0]
    row_models = [
        "KKT-MU", "NoKKT-MU", "Tied-KKT", "PGD-KKT", "KKT-H0", "RandInit-KKT",
        "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "Ortho-NMF", "MU-NMF",
    ]
    col_labels = ["Sim\n1-eH", "Kang\nIFN", "Kang\nDbl", "Kang\n1-Off", "HCA\nLeid", "68k\nPur"]
    raw_mat = np.zeros((len(row_models), len(col_labels)), dtype=float)
    sim_seeds_str = sorted({sd for (_, sd, _) in sim_eh_all})
    for r_i, m in enumerate(row_models):
        eh45 = float(np.median([sim_eh_all[("0.45", sd_s, m)] for sd_s in sim_seeds_str]))
        raw_mat[r_i, 0] = 1.0 - eh45
        raw_mat[r_i, 1] = kg[(m,)]["ifn_auc"]
        raw_mat[r_i, 2] = kg[(m,)]["dbl_auc"]
        raw_mat[r_i, 3] = 1.0 - kg[(m,)]["h_offdiag_cos"]
        raw_mat[r_i, 4] = hc[(m,)]["test_leiden_ari"]
        raw_mat[r_i, 5] = pb[(m,)]["test_pur"]

    norm_mat = np.zeros_like(raw_mat)
    for c_j in range(raw_mat.shape[1]):
        col = raw_mat[:, c_j]
        lo, hi = col.min(), col.max()
        norm_mat[:, c_j] = (col - lo) / max(hi - lo, 1e-8)

    ax_a.imshow(norm_mat, cmap="YlGnBu", vmin=0.0, vmax=1.05, aspect="auto")
    for r_i in range(len(row_models)):
        for c_j in range(len(col_labels)):
            v = raw_mat[r_i, c_j]
            txt = f"{v:.3f}" if c_j == 1 else f"{v:.2f}"
            fg = "#FFFFFF" if norm_mat[r_i, c_j] > 0.62 else "#111827"
            ax_a.text(c_j, r_i, txt, ha="center", va="center", fontsize=7.3, color=fg,
                      fontweight=("bold" if r_i == 0 else "normal"))
    ax_a.set_xticks(range(len(col_labels)))
    ax_a.set_xticklabels(col_labels, fontsize=7.2)
    ax_a.set_yticks(range(len(row_models)))
    ax_a.set_yticklabels(row_models, fontsize=7.4)
    ax_a.set_title("(a) 11-Model Benchmark (raw)", loc="left", fontweight="bold")

    # (b) 1-Core CPU Real Query Scaling (N=2k..50k PBMC68k)
    ax_b = axes[0, 1]
    n_grid = [2000, 10000, 25000, 50000]
    n_k = [2, 10, 25, 50]
    scale_mods = ["KKT-MU", "NoKKT-MU", "Tied-KKT", "scPNMF", "NNDSVD-Ortho", "Ortho-NMF", "MU-NMF", "sklearn-CD"]
    for m in scale_mods:
        ms_m = [qscale[("cpu_1t", str(nq), m)]["query_ms_mean"] for nq in n_grid]
        ms_s = [qscale[("cpu_1t", str(nq), m)]["query_ms_std"] for nq in n_grid]
        ls = "--" if m in ("NoKKT-MU", "Tied-KKT", "sklearn-CD") else "-"
        ax_b.errorbar(n_k, ms_m, yerr=ms_s, fmt=MARKERS[m], linestyle=ls, color=COLORS[m],
                      linewidth=1.45 if m == "KKT-MU" else 1.0, markersize=4.4,
                      markeredgecolor="#111827", markeredgewidth=0.5, capsize=2.0, label=m,
                      zorder=4 if m == "KKT-MU" else 3)
    ax_b.set_yscale("log")
    ax_b.set_xticks(n_k)
    ax_b.set_xticklabels(["2k", "10k", "25k", "50k"])
    ax_b.set_ylim(1.0, 9.0e4)
    ax_b.set_xlabel("Held-out PBMC68k batch size (CPU 1t)")
    ax_b.set_ylabel("Query latency (ms, log)")
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.6, handletextpad=0.18, columnspacing=0.42, labelspacing=0.13)
    ax_b.set_title("(b) Real Query Scaling (2k -> 50k)", loc="left", fontweight="bold")

    # (c) Paired OOS Loading Error Delta on Sim-Overlap
    comp_b = ["RandInit-KKT", "scPNMF", "Tied-KKT", "MU-NMF", "Ortho-NMF", "NoKKT-MU", "PGD-KKT"]
    diffs_b = []
    pairs_b = [(ns, sd) for ns in ("0.1", "0.25", "0.45", "0.7", "1.0") for sd in sim_seeds_str]
    for cm in comp_b:
        vals = [sim_ec_all[(n_s, s_s, cm)] - sim_ec_all[(n_s, s_s, "KKT-MU")] for n_s, s_s in pairs_b]
        diffs_b.append(np.array(vals))
    _plot_paired_diff(axes[1, 0], comp_b[::-1], diffs_b[::-1], r"$\Delta e_C^{\mathrm{OOS}}$ (Comp $-$ KKT-MU)",
                      f"(c) Sim OOS Diff. (n={len(pairs_b)} pairs)", positive_means_kkt_better=True)

    # (d) Paired Crosstalk Delta across Kang2018(3s) + HCA(3s) + PBMC68k(3s)
    kg_s = read_dict_table(DATA / "kang2018_by_seed.csv", ("model", "seed"))
    hc_s = read_dict_table(DATA / "hca_by_seed.csv", ("model", "seed"))
    pb_s = read_dict_table(DATA / "pbmc68k_by_seed.csv", ("model", "seed"))
    comp_c = ["MU-NMF", "sklearn-CD", "Ortho-NMF", "NNDSVD-Ortho", "Tied-KKT", "KKT-H0", "NoKKT-MU", "scPNMF"]
    diffs_c = []
    for cm in comp_c:
        vals = []
        for sd in ("42", "43", "44"):
            vals.append(kg_s[(cm, sd)]["h_offdiag_cos"] - kg_s[("KKT-MU", sd)]["h_offdiag_cos"])
            vals.append(hc_s[(cm, sd)]["h_offdiag_cos"] - hc_s[("KKT-MU", sd)]["h_offdiag_cos"])
            vals.append(pb_s[(cm, sd)]["h_offdiag_cos"] - pb_s[("KKT-MU", sd)]["h_offdiag_cos"])
        diffs_c.append(np.array(vals))
    _plot_paired_diff(axes[1, 1], comp_c[::-1], diffs_c[::-1], r"$\Delta\,\mathrm{OffCos}$ (Comp $-$ KKT-MU)",
                      "(d) Real Crosstalk Diff. (n=9 runs)", positive_means_kkt_better=True)

    # (e) 50k Real PBMC68k Query Fidelity vs 1-Core CPU Speed
    ax_e = axes[2, 0]
    for m in scale_mods:
        d = qscale[("cpu_1t", "50000", m)]
        mx = d["query_s_mean"]
        sx = d["query_ms_std"] / 1000.0
        my = d["query_mse_mean"]
        ax_e.errorbar(mx, my, xerr=sx, fmt=MARKERS[m], color=COLORS[m],
                      markersize=7.0 if m == "KKT-MU" else 5.4,
                      markeredgecolor="#111827", markeredgewidth=0.6, elinewidth=0.9, capsize=2.0,
                      label=m, zorder=4 if m == "KKT-MU" else 3)
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.03, 25.0)
    ax_e.set_ylim(0.220, 0.248)
    ax_e.set_xlabel("50k CPU query time (s, log)")
    ax_e.set_ylabel("50k Query MSE (lower better)")
    kkt_cpu = qscale[("cpu_1t", "50000", "KKT-MU")]["query_s_mean"]
    kkt_mse = qscale[("cpu_1t", "50000", "KKT-MU")]["query_mse_mean"]
    sk_cpu = qscale[("cpu_1t", "50000", "sklearn-CD")]["query_s_mean"]
    td_mse = qscale.get(("cpu_1t", "50000", "Tied-KKT"), {}).get("query_mse_mean", 0.0)
    ax_e.text(0.97, 0.94, f"KKT-MU: {kkt_cpu:.2f}s, MSE={kkt_mse:.4f}\n(CD: {sk_cpu:.1f}s | Tied MSE={td_mse:.4f})",
              transform=ax_e.transAxes, ha="right", va="top", fontsize=6.7, color="#111827",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#0072B2", alpha=0.92))
    ax_e.set_title("(e) 50k PBMC68k MSE vs Speed", loc="left", fontweight="bold")

    # (f) Same-Device 50k Query Speedup over Iterative NMF & sklearn-CD
    ax_f = axes[2, 1]
    ref_mods = ["sklearn-CD", "MU-NMF", "Ortho-NMF", "NNDSVD-Ortho"]
    kkt_gpu_ms = qscale[("gpu_cuda", "50000", "KKT-MU")]["kernel_ms_mean"]
    kkt_cpu_ms = qscale[("cpu_1t", "50000", "KKT-MU")]["query_ms_mean"]
    sp_cpu = [qscale[("cpu_1t", "50000", m)]["query_ms_mean"] / kkt_cpu_ms for m in ref_mods]
    sp_gpu = [
        None if m == "sklearn-CD" else qscale[("gpu_cuda", "50000", m)]["kernel_ms_mean"] / kkt_gpu_ms
        for m in ref_mods
    ]
    xp = np.arange(len(ref_mods))
    ax_f.bar(xp - 0.20, sp_cpu, width=0.34, color="#009E73", edgecolor="#111827", linewidth=0.5, label=f"CPU 1t ({kkt_cpu_ms:.0f}ms)")
    gpu_x = [xi for xi, v in enumerate(sp_gpu) if v is not None]
    gpu_v = [v for v in sp_gpu if v is not None]
    ax_f.bar(np.array(gpu_x) + 0.20, gpu_v, width=0.34, color="#0072B2", edgecolor="#111827", linewidth=0.5, label=f"GPU kern ({kkt_gpu_ms:.1f}ms)")
    ax_f.set_yscale("log")
    for xi, (v1, v2) in enumerate(zip(sp_cpu, sp_gpu)):
        ax_f.text(xi - 0.20, v1 * 1.15, f"{v1:.0f}x" if v1 >= 10 else f"{v1:.1f}x", ha="center", va="bottom", fontsize=6.6, color="#006B4F", fontweight="bold")
        if v2 is not None:
            ax_f.text(xi + 0.20, v2 * 1.15, f"{v2:.0f}x" if v2 >= 10 else f"{v2:.1f}x", ha="center", va="bottom", fontsize=6.6, color="#004C78", fontweight="bold")
        else:
            ax_f.text(xi + 0.20, 1.8, "CPU\nonly", ha="center", va="bottom", fontsize=6.2, color="#6B7280")
    ax_f.set_xticks(xp)
    ax_f.set_xticklabels(["sklearn-CD", "MU-NMF", "Ortho-NMF", "NND-Ortho"], rotation=14, ha="right", fontsize=7.9)
    ax_f.set_ylabel("Same-device 50k speedup (log)")
    ax_f.set_ylim(1.2, 300.0)
    ax_f.legend(loc="upper right", ncol=1, fontsize=7.0, handletextpad=0.25)
    ax_f.set_title("(f) Same-Device 50k Speedup", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Fig5_ablation.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig5_ablation.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig5_ablation.{pdf,png}")


if __name__ == "__main__":
    main()
