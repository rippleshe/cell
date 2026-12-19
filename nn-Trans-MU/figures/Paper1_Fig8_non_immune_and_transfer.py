"""Fig 8 (Generalization & Transfer): Baron2016 Pancreas, Norman2019 Perturb-seq, PBMC68k Transfer & 5-Dataset 3-Seed ORA."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _fig_common import FIG_DIR as OUT, MODEL_COLORS as COLORS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 11.4 / 2.54
RAW_DIR = OUT.parent / "results" / "paper1"

EXTRA_COLORS = {
    "Ridge-Clip": "#64748B",
    "Pinv-Clip": "#94A3B8",
    "NN-AE": "#EC4899",
    "NN-AE-Ortho": "#A855F7",
}


def _col(m: str) -> str:
    return COLORS.get(m, EXTRA_COLORS.get(m, "#374151"))


def main() -> None:
    apply_pub_style()
    df_bar = pd.read_csv(RAW_DIR / "baron2016_summary.csv").set_index("model")
    df_nor = pd.read_csv(RAW_DIR / "norman2019_summary.csv").set_index("model")
    df_up = pd.read_csv(RAW_DIR / "upgrade_baselines_summary.csv")
    df_pb = df_up[df_up["dataset"] == "pbmc68k"].set_index("model")
    df_pb_old = pd.read_csv(RAW_DIR / "pbmc68k_summary.csv").set_index("model")

    ora_up = pd.read_csv(RAW_DIR / "upgrade_ora_3seed_summary.csv")
    ora_b = pd.read_csv(RAW_DIR / "baron2016_ora_summary.csv")
    ora_b.insert(0, "dataset", "baron2016")
    ora_n = pd.read_csv(RAW_DIR / "norman2019_ora_summary.csv")
    ora_n.insert(0, "dataset", "norman2019")
    df_ora = pd.concat([ora_up, ora_b, ora_n], ignore_index=True)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.975, top=0.915, bottom=0.115, wspace=0.31, hspace=0.49)

    # (a) Baron2016 Human Pancreas (cross-donor human4): L2-ARI, Best-res Leiden, kNN-15 Macro-F1
    ax_a = fig.add_subplot(gs[0, 0])
    mods_a = ["KKT-MU", "NoKKT-MU", "NN-AE", "Ridge-Clip", "NNDSVD-Ortho", "sklearn-CD", "scPNMF"]
    lbls_a = ["KKT-MU", "NoKKT", "NN-AE", "Ridge", "NNDSVD", "CD", "scPNMF"]
    xp = np.arange(len(mods_a))
    bw = 0.26
    v_ari = [float(df_bar.loc[m, "l2_ari"]) for m in mods_a]
    v_leid = [float(df_bar.loc[m, "leiden_best_ari"]) for m in mods_a]
    v_f1 = [float(df_bar.loc[m, "knn15_macro_f1"]) for m in mods_a]
    ax_a.bar(xp - bw, v_ari, bw, color="#0072B2", label="L2-KMeans ARI")
    ax_a.bar(xp, v_leid, bw, color="#009E73", label="Best-res Leiden")
    ax_a.bar(xp + bw, v_f1, bw, color="#E69F00", label="kNN Macro-F1")
    ax_a.text(0 - bw, v_ari[0] + 0.02, f"{v_ari[0]:.2f}", ha="center", va="bottom", fontsize=5.2, color="#004C78", fontweight="bold")
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(lbls_a, rotation=26, ha="right", fontsize=6.6)
    ax_a.set_ylim(0.35, 1.07)
    ax_a.set_ylabel("Score (higher better)")
    ax_a.legend(loc="upper right", ncol=1, fontsize=5.3, handlelength=1.0, labelspacing=0.14)
    ax_a.set_title("(a) Baron2016 Pancreas (Unseen Donor)", loc="left", fontweight="bold", fontsize=8.4)

    # (b) Norman2019 K562 Combinatorial Perturb-seq: Program Crosstalk (OffCos) vs Dual-Combo Vector Alignment (combo_cos)
    ax_b = fig.add_subplot(gs[0, 1])
    mods_b = ["KKT-MU", "NoKKT-MU", "NN-AE", "NN-AE-Ortho", "scPNMF", "Tied-KKT", "NNDSVD-Ortho", "Ridge-Clip", "sklearn-CD"]
    offs_b = {"KKT-MU": (0.016, -0.0024), "NoKKT-MU": (0.024, 0.0022), "NN-AE": (0.014, -0.0010),
              "NN-AE-Ortho": (0.013, -0.0040), "scPNMF": (-0.028, 0.0044), "Tied-KKT": (-0.032, 0.0035),
              "NNDSVD-Ortho": (-0.055, -0.0048), "Ridge-Clip": (0.013, 0.0012), "sklearn-CD": (-0.025, 0.0032)}
    for m in mods_b:
        xv = float(df_nor.loc[m, "h_offdiag_cos"])
        yv = float(df_nor.loc[m, "combo_cos"])
        sz = 46 if m == "KKT-MU" else 28
        mk = "P" if m == "KKT-MU" else ("^" if m == "sklearn-CD" else ("D" if m == "scPNMF" else "o"))
        ax_b.scatter([xv], [yv], s=sz, color=_col(m), marker=mk, edgecolors="#111827", linewidth=0.5, zorder=4 if m == "KKT-MU" else 3)
        dx, dy = offs_b[m]
        short = m.replace("NNDSVD-Ortho", "NNDSVD").replace("NN-AE-Ortho", "AE-O").replace("Ridge-Clip", "Ridge").replace("sklearn-CD", "CD")
        ax_b.text(xv + dx, yv + dy, short, fontsize=5.3, fontweight=("bold" if m == "KKT-MU" else "normal"), color=_col(m))
    ax_b.set_xlim(0.03, 0.59)
    ax_b.set_ylim(0.478, 0.533)
    ax_b.set_xlabel("Program crosstalk OffCos (lower better)")
    ax_b.set_ylabel(r"Dual-combo $\cos(\Delta_{A+B}, \Delta_A+\Delta_B)$")
    ax_b.text(0.97, 0.06, "Note: CD R@2=0.153\nvs KKT-MU 0.105", transform=ax_b.transAxes, ha="right", va="bottom",
              fontsize=5.2, color="#475569", bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.5))
    ax_b.set_title("(b) Norman2019 Perturb-seq (A+B)", loc="left", fontweight="bold", fontsize=8.4)

    # (c) PBMC68k 50k Diagnostics: Why fixed-11 Leiden ARI misled vs supervised transfer & best-res Leiden
    ax_c = fig.add_subplot(gs[1, 0])
    mods_c = ["KKT-MU", "NoKKT-MU", "NNDSVD-Ortho", "sklearn-CD", "Tied-KKT", "scPNMF"]
    lbls_c = ["KKT-MU", "NoKKT", "NNDSVD", "CD*", "Tied", "scPNMF"]
    xpc = np.arange(len(mods_c))
    bwc = 0.21
    v_fix = [float(df_pb_old.loc[m, "test_leiden_ari"]) for m in mods_c]
    v_best = [float(df_pb.loc[m, "leiden_best_ari"]) for m in mods_c]
    v_kf1 = [float(df_pb.loc[m, "knn15_weighted_f1"]) for m in mods_c]
    v_lrf1 = [float(df_pb.loc[m, "linprobe_weighted_f1"]) for m in mods_c]
    ax_c.bar(xpc - 1.5 * bwc, v_fix, bwc, color="#94A3B8", label="Fixed-11 Leiden")
    ax_c.bar(xpc - 0.5 * bwc, v_best, bwc, color="#009E73", label="Best-res Leiden")
    ax_c.bar(xpc + 0.5 * bwc, v_kf1, bwc, color="#0072B2", label="kNN-15 W-F1")
    ax_c.bar(xpc + 1.5 * bwc, v_lrf1, bwc, color="#E69F00", label="LinProbe W-F1")
    ax_c.set_xticks(xpc)
    ax_c.set_xticklabels(lbls_c, rotation=26, ha="right", fontsize=6.4)
    ax_c.set_ylim(0.0, 0.88)
    ax_c.set_ylabel("Score (higher better)")
    ax_c.legend(loc="upper center", ncol=2, fontsize=5.0, handlelength=0.9, columnspacing=0.6, labelspacing=0.14)
    ax_c.set_title("(c) PBMC68k 50k Label-Transfer Audit", loc="left", fontweight="bold", fontsize=8.4)

    # (d) 3-Seed ORA Redundancy (dup_ratio) across ALL 5 real datasets (lower = cleaner, non-redundant pathways)
    ax_d = fig.add_subplot(gs[1, 1])
    ds_list = [("kang2018", "Kang"), ("hca", "HCA"), ("pbmc68k", "68k"), ("baron2016", "Baron"), ("norman2019", "Norman")]
    mods_d = [("KKT-MU", "KKT-MU"), ("NN-AE", "NN-AE"), ("NNDSVD-Ortho", "NNDSVD"), ("sklearn-CD", "CD")]
    xpd = np.arange(len(ds_list))
    bwd = 0.20
    for mi, (mk, ml) in enumerate(mods_d):
        vals, errs = [], []
        for dk, _ in ds_list:
            row = df_ora[(df_ora["dataset"] == dk) & (df_ora["model"] == mk)]
            vals.append(float(row["dup_ratio_mean"].iloc[0]) if len(row) else 0.0)
            sd_v = row["dup_ratio_std"].iloc[0] if len(row) else 0.0
            errs.append(0.0 if pd.isna(sd_v) else float(sd_v))
        ax_d.bar(xpd + (mi - 1.5) * bwd, vals, bwd, yerr=errs, color=_col(mk), label=ml, error_kw=dict(lw=0.6, capsize=1.2))
    ax_d.axhline(1.0, color="#6B7280", linestyle=":", linewidth=0.8)
    ax_d.set_xticks(xpd)
    ax_d.set_xticklabels([dl for _, dl in ds_list], fontsize=7.0)
    ax_d.set_ylim(0.8, 3.6)
    ax_d.set_ylabel("ORA dup ratio (total / unique)")
    ax_d.legend(loc="upper left", ncol=2, fontsize=5.4, handlelength=0.95, columnspacing=0.6, labelspacing=0.14)
    ax_d.set_title("(d) 3-Seed Pathway Redundancy (5 Sets)", loc="left", fontweight="bold", fontsize=8.4)

    fig.savefig(OUT / "Paper1_Fig8_non_immune_and_transfer.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig8_non_immune_and_transfer.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig8_non_immune_and_transfer.{pdf,png}")


if __name__ == "__main__":
    main()
