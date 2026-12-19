"""Fig 7 (Theory, Pareto & Sparse Scale): Unbeatable Pareto Corner, KKT Residual Proof, 1-Core CSR & 1M Wall-Time."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _fig_common import FIG_DIR as OUT, MODEL_COLORS as COLORS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 11.4 / 2.54
RAW_DIR = OUT.parent / "results" / "paper1"


def main() -> None:
    apply_pub_style()
    df_par = pd.read_csv(RAW_DIR / "upgrade_pareto_quality.csv")
    df_base = pd.read_csv(RAW_DIR / "upgrade_baselines_summary.csv")
    df_kkt = pd.read_csv(RAW_DIR / "kkt_residual_convergence.csv")
    df_t50 = pd.read_csv(RAW_DIR / "timing_50k_sparse_20rep.csv")
    df_str = pd.read_csv(RAW_DIR / "timing_streaming_50k_to_1m.csv")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.155, right=0.975, top=0.92, bottom=0.11, wspace=0.31, hspace=0.45)

    # (a) Kang2018 Pareto Frontier: test_mse vs ifn_ct_eta2 (log scale)
    ax_a = fig.add_subplot(gs[0, 0])
    kp = df_par[df_par["dataset"] == "kang2018"].groupby(["family", "k_steps"], as_index=False).mean(numeric_only=True)
    tied = kp[kp["family"] == "Tied/NNDSVD-Ortho"].sort_values("k_steps")
    kkt = kp[kp["family"] == "KKT-MU"].sort_values("k_steps")

    ax_a.plot(tied["test_mse"], tied["ifn_ct_eta2"], "s--", color=COLORS["NNDSVD-Ortho"], linewidth=1.25, markersize=3.8, label="Tied/NNDSVD (k=0..50)")
    label_offs = {
        0: (-0.0045, 1.24),
        1: (0.0005, 1.26),
        5: (0.0018, 0.96),
        10: (0.0024, 1.05),
        50: (0.0040, 1.50),
    }
    for _, r in tied.iterrows():
        ks = int(r["k_steps"])
        if ks in label_offs:
            dx, dy = label_offs[ks]
            ax_a.text(r["test_mse"] + dx, r["ifn_ct_eta2"] * dy, f"k={ks}", fontsize=5.6, color="#92400E")

    ax_a.plot(kkt["test_mse"], kkt["ifn_ct_eta2"], "P-", color=COLORS["KKT-MU"], linewidth=1.6, markersize=4.6, zorder=5, label="KKT-MU (k=0,1,2,5)")
    r_k1 = kkt[kkt["k_steps"] == 1].iloc[0]
    ax_a.text(r_k1["test_mse"] - 0.0038, r_k1["ifn_ct_eta2"] * 1.48, "KKT-MU\nk=0..5", fontsize=5.4, color=COLORS["KKT-MU"], fontweight="bold")

    kb = df_base[df_base["dataset"] == "kang2018"].set_index("model")
    for m, lbl, col, mk, ox, oy in [
        ("Ridge-Clip", "Ridge", "#64748B", "X", 0.0030, 0.96),
        ("sklearn-CD", "CD", COLORS["sklearn-CD"], "^", -0.0045, 0.62),
        ("scPNMF", "scPNMF", COLORS["scPNMF"], "D", 0.0016, 0.92),
        ("NN-AE", "NN-AE", "#EC4899", "o", 0.0018, 0.85),
    ]:
        if m in kb.index:
            x, yv = float(kb.loc[m, "test_mse"]), float(kb.loc[m, "ifn_ct_eta2"])
            ax_a.scatter([x], [yv], color=col, marker=mk, s=22, zorder=4)
            ax_a.text(x + ox, yv * oy, lbl, fontsize=5.5, color=col)

    ax_a.set_yscale("log")
    ax_a.set_xlim(0.356, 0.432)
    ax_a.set_ylim(0.0055, 0.34)
    ax_a.set_xlabel("Kang2018 test MSE (lower better)")
    ax_a.set_ylabel(r"IFN cell-type $\eta^2$ (lower better)")
    ax_a.legend(loc="upper right", fontsize=5.5, handlelength=1.2, labelspacing=0.18)
    ax_a.set_title("(a) Accuracy-Leakage Pareto Frontier", loc="left", fontweight="bold", fontsize=8.4)

    # (b) Normalized KKT Complementarity Residual Convergence (k = 0..10)
    ax_b = fig.add_subplot(gs[0, 1])
    ds_styles = [
        ("PBMC68k", "#0072B2", "o"),
        ("Kang2018", "#D55E00", "s"),
        ("Sim_ov1.0", "#009E73", "^"),
    ]
    for dname, col, mk in ds_styles:
        sub_t = df_kkt[(df_kkt["dataset"] == dname) & (df_kkt["init"] == "Tied_H_unitT")].sort_values("step")
        sub_d = df_kkt[(df_kkt["dataset"] == dname) & (df_kkt["init"] == "Decoupled_W")].sort_values("step")
        ax_b.plot(sub_t["step"], sub_t["kkt_res_norm"], linestyle="--", marker=mk, markersize=2.5, linewidth=0.95, color=col, alpha=0.65)
        ax_b.plot(sub_d["step"], sub_d["kkt_res_norm"], linestyle="-", marker=mk, markersize=3.0, linewidth=1.35, color=col, label=dname)
    ax_b.plot([], [], "-", color="#111827", linewidth=1.3, label="Decoupled W")
    ax_b.plot([], [], "--", color="#111827", linewidth=0.95, alpha=0.65, label=r"Tied $H_{\mathrm{unit}}^\top$")
    ax_b.axvline(1, color="#6B7280", linestyle=":", linewidth=0.8)
    ax_b.text(1.22, 0.006, "k=1: 2.8–3.7x\nlower residual", fontsize=5.6, color="#111827", fontweight="bold")
    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.2, 10.2)
    ax_b.set_ylim(0.004, 0.48)
    ax_b.set_xlabel("KKT multiplicative refinement step k")
    ax_b.set_ylabel(r"Normalized KKT residual $R_{\mathrm{KKT}}$")
    ax_b.legend(loc="upper right", ncol=1, fontsize=5.4, handlelength=1.4, labelspacing=0.14)
    ax_b.set_title("(b) Distance to Exact NNLS KKT Point", loc="left", fontweight="bold", fontsize=8.4)

    # (c) Fair Sparse CSR 50k PBMC68k Single-Core CPU Latency (20-repeat median + IQR)
    ax_c = fig.add_subplot(gs[1, 0])
    cpu_csr = df_t50[(df_t50["device"] == "cpu_1t") & (df_t50["format"] == "sparse_csr")].set_index("model")
    order_c = [
        ("scPNMF", "scPNMF", COLORS["scPNMF"]),
        ("NoKKT-MU (k=0)", "NoKKT-MU", COLORS["NoKKT-MU"]),
        ("Ridge-Clip", "Ridge-Clip", "#64748B"),
        ("KKT-MU (k=1)", "KKT-MU (k=1)", COLORS["KKT-MU"]),
        ("Tied-KKT (k=5)", "Tied-KKT (k=5)", COLORS["Tied-KKT"]),
        ("sklearn-CD", "sklearn-CD", COLORS["sklearn-CD"]),
        ("NNDSVD-Ortho (t=50)", "NNDSVD (t=50)", COLORS["NNDSVD-Ortho"]),
    ]
    yp = np.arange(len(order_c))
    meds = [float(cpu_csr.loc[k, "kernel_med_ms"]) for k, _, _ in order_c]
    err_lo = [float(cpu_csr.loc[k, "kernel_med_ms"] - cpu_csr.loc[k, "kernel_q25_ms"]) for k, _, _ in order_c]
    err_hi = [float(cpu_csr.loc[k, "kernel_q75_ms"] - cpu_csr.loc[k, "kernel_med_ms"]) for k, _, _ in order_c]
    ax_c.barh(yp, meds, xerr=[err_lo, err_hi], height=0.62, color=[c for _, _, c in order_c], error_kw=dict(lw=0.7, capsize=1.5))
    ax_c.set_xscale("log")
    ax_c.set_xlim(2.5, 1900)
    for yi, mv in zip(yp, meds):
        ax_c.text(mv * 1.16, yi, f"{mv:.1f} ms", va="center", fontsize=5.8, color="#111827")
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([lbl for _, lbl, _ in order_c], fontsize=6.6)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("1-core CPU CSR latency (ms, 20-rep med/IQR)")
    ax_c.set_title("(c) Fair 50k PBMC68k CSR Latency", loc="left", fontweight="bold", fontsize=8.4)

    # (d) 50k -> 1,000,000 Cells Streaming Wall-Time (log-log linear scaling!)
    ax_d = fig.add_subplot(gs[1, 1])
    for m, lbl, col, ls, mk in [
        ("NoKKT-MU (CSR, k=0)", "NoKKT (CPU CSR)", COLORS["NoKKT-MU"], "--", "h"),
        ("KKT-MU (CSR, k=1)", "KKT-MU (CPU CSR)", COLORS["KKT-MU"], "-", "P"),
        ("NNDSVD-Ortho (GPU stream, t=50)", "NNDSVD (GPU E2E*)", "#94A3B8", ":", "s"),
        ("KKT-MU (GPU stream, k=1)", "KKT-MU (GPU E2E*)", "#475569", ":", "o"),
        ("sklearn-CD (CSR)", "CD (CPU CSR)", COLORS["sklearn-CD"], "-", "^"),
        ("NNDSVD-Ortho (CSR, t=50)", "NNDSVD (CPU CSR)", COLORS["NNDSVD-Ortho"], "-", "s"),
    ]:
        sub = df_str[df_str["model"] == m].sort_values("n_cells")
        if len(sub):
            ax_d.plot(sub["n_cells"], sub["total_s"], linestyle=ls, marker=mk,
                      color=col, linewidth=1.45 if m == "KKT-MU (CSR, k=1)" else 1.0,
                      markersize=3.4, label=lbl)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xticks([50000, 100000, 250000, 500000, 1000000])
    ax_d.set_xticklabels(["50k", "100k", "250k", "500k", "1M"], fontsize=6.8)
    ax_d.set_ylim(0.0008, 22)
    ax_d.set_xlabel("Streamed cells (tiled PBMC68k)")
    ax_d.set_ylabel("Total wall-clock time (s)")
    ax_d.legend(loc="lower right", ncol=2, fontsize=4.65, handlelength=1.1, columnspacing=0.6, labelspacing=0.14)
    ax_d.text(0.03, 0.90, "*GPU E2E is PCIe-bound", transform=ax_d.transAxes, fontsize=5.4, color="#475569")
    ax_d.set_title("(d) Streaming Scale: 50k → 1M Cells", loc="left", fontweight="bold", fontsize=8.4)

    fig.savefig(OUT / "Paper1_Fig7_pareto_and_kkt.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig7_pareto_and_kkt.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig7_pareto_and_kkt.{pdf,png}")


if __name__ == "__main__":
    main()
