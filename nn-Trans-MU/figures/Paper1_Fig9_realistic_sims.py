"""Fig 9 (Realistic NB Simulations): NB-scsim, K-Misspecification, Continuous Trajectory & MSigDB Hallmark."""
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
    "NN-AE": "#EC4899",
    "NN-AE-Ortho": "#A855F7",
    "PCA": "#334155",
}


def _col(m: str) -> str:
    return COLORS.get(m, EXTRA_COLORS.get(m, "#475569"))


def main() -> None:
    apply_pub_style()
    nb = pd.read_csv(RAW_DIR / "sim_nb_scsim_summary.csv").set_index("model")
    nb_k = pd.read_csv(RAW_DIR / "sim_nb_ksweep_summary.csv")
    tr = pd.read_csv(RAW_DIR / "sim_trajectory_summary.csv").set_index("model")
    ms = pd.read_csv(RAW_DIR / "sim_msigdb_summary.csv").set_index("model")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.975, top=0.915, bottom=0.115, wspace=0.31, hspace=0.49)

    # (a) NB-scsim (13 id + 1 act + 25% overlap + 2% bg + 6% doublets)
    ax_a = fig.add_subplot(gs[0, 0])
    mods_a = ["KKT-MU", "NoKKT-MU", "NN-AE", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "PCA"]
    lbls_a = ["KKT-MU", "NoKKT", "NN-AE", "NNDSVD", "CD", "scPNMF", "PCA"]
    xp = np.arange(len(mods_a))
    bw = 0.25
    v_gram = [float(nb.loc[m, "gram_err"]) for m in mods_a]
    v_act = [float(nb.loc[m, "act_auc"]) for m in mods_a]
    v_dbl = [float(nb.loc[m, "dbl_auc"]) for m in mods_a]
    ax_a.bar(xp - bw, v_act, bw, color="#0072B2", label="Activity AUC")
    ax_a.bar(xp, v_dbl, bw, color="#009E73", label="Doublet AUC")
    ax_a.bar(xp + bw, v_gram, bw, color="#D55E00", label="Gram err (↓)")
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(lbls_a, rotation=26, ha="right", fontsize=6.4)
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_ylabel("Score / error")
    ax_a.legend(loc="upper center", ncol=3, fontsize=4.85, handlelength=0.85, columnspacing=0.45, labelspacing=0.12)
    ax_a.set_title("(a) NB-scsim (Overlap + 6% Doublets)", loc="left", fontweight="bold", fontsize=8.3)

    # (b) K-misspecification sweep on NB-scsim (true K*=14)
    ax_b = fig.add_subplot(gs[0, 1])
    for m, ls, mk in [
        ("KKT-MU", "-", "P"),
        ("NoKKT-MU", "--", "h"),
        ("NNDSVD-Ortho", "-", "s"),
        ("sklearn-CD", ":", "^"),
        ("scPNMF", "-", "D"),
    ]:
        sub = nb_k[nb_k["model"] == m].sort_values("K_fit")
        ax_b.plot(sub["K_fit"], sub["true_prog_cos_mean"], linestyle=ls, marker=mk,
                  color=_col(m), linewidth=1.45 if m == "KKT-MU" else 1.0, markersize=3.8, label=m)
    ax_b.axvline(14, color="#6B7280", linestyle="--", linewidth=0.8)
    ax_b.text(14.15, 0.72, "K*=14", fontsize=5.6, color="#475569")
    ax_b.set_xticks([10, 12, 14, 16, 18])
    ax_b.set_ylim(0.68, 1.02)
    ax_b.set_xlabel("Fitted rank K (true K*=14)")
    ax_b.set_ylabel("Best-match cos to H*")
    ax_b.legend(loc="lower right", fontsize=5.3, handlelength=1.3, labelspacing=0.13)
    ax_b.set_title("(b) Rank Misspecification (NB-scsim)", loc="left", fontweight="bold", fontsize=8.3)

    # (c) Trajectory-Corr: wave Pearson r vs program correlation error (Gram err)
    ax_c = fig.add_subplot(gs[1, 0])
    mods_c = ["KKT-MU", "NoKKT-MU", "NN-AE", "NN-AE-Ortho", "Ridge-Clip", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "Tied-KKT", "PCA"]
    for m in mods_c:
        xv = float(tr.loc[m, "gram_err"])
        yv = float(tr.loc[m, "wave_r_mean"])
        sz = 48 if m == "KKT-MU" else 26
        mk = "P" if m == "KKT-MU" else ("^" if m == "sklearn-CD" else ("X" if m == "PCA" else "o"))
        ax_c.scatter([xv], [yv], s=sz, color=_col(m), marker=mk, edgecolors="#111827", linewidth=0.5, zorder=4 if m == "KKT-MU" else 3)
    # Place non-overlapping short labels cleanly dynamically (simple small offsets tuned post-check)
    lab_pos = {
        "KKT-MU": (0.014, 0.000),
        "NoKKT-MU": (-0.018, 0.042),
        "NN-AE": (0.014, -0.008),
        "NNDSVD-Ortho": (0.010, 0.010),
        "sklearn-CD": (0.010, -0.008),
        "scPNMF": (0.012, -0.018),
        "Tied-KKT": (0.010, -0.025),
        "PCA": (-0.032, 0.020),
    }
    for m, (dx, dy) in lab_pos.items():
        xv, yv = float(tr.loc[m, "gram_err"]), float(tr.loc[m, "wave_r_mean"])
        short = m.replace("NNDSVD-Ortho", "NNDSVD").replace("sklearn-CD", "CD")
        ax_c.text(xv + dx, yv + dy, short, fontsize=5.1, fontweight=("bold" if m == "KKT-MU" else "normal"), color=_col(m))
    ax_c.set_xlim(0.220, 0.545)
    ax_c.set_ylim(0.35, 0.835)
    ax_c.set_xlabel("H correlation matrix error (lower better)")
    ax_c.set_ylabel("Smooth wave Pearson r (↑)")
    ax_c.set_title("(c) Continuous Trajectory (NB + ρ≈0.51)", loc="left", fontweight="bold", fontsize=8.3)

    # (d) MSigDB-SemiSynth (12 real Hallmark + 38 decoys): Top-1 Exact, ORA F1, Cross-Seed Jaccard
    ax_d = fig.add_subplot(gs[1, 1])
    mods_d = ["KKT-MU", "NoKKT-MU", "NN-AE", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "PCA"]
    lbls_d = ["KKT-MU", "NoKKT", "NN-AE", "NNDSVD", "CD", "scPNMF", "PCA"]
    xpd = np.arange(len(mods_d))
    bwd = 0.25
    v_top1 = [float(ms.loc[m, "top1_exact_rate"]) for m in mods_d]
    v_f1 = [float(ms.loc[m, "ora_f1"]) for m in mods_d]
    v_jac = [float(ms.loc[m, "ora_seed_jacc"]) for m in mods_d]
    ax_d.bar(xpd - bwd, v_top1, bwd, color="#0072B2", label="Top-1 Exact")
    ax_d.bar(xpd, v_f1, bwd, color="#E69F00", label="ORA F1 (50 db)")
    ax_d.bar(xpd + bwd, v_jac, bwd, color="#009E73", label="Seed Jaccard")
    ax_d.set_xticks(xpd)
    ax_d.set_xticklabels(lbls_d, rotation=26, ha="right", fontsize=6.4)
    ax_d.set_ylim(0.0, 1.18)
    ax_d.set_ylabel("Score (higher better)")
    ax_d.legend(loc="upper center", ncol=3, fontsize=4.85, handlelength=0.85, columnspacing=0.45, labelspacing=0.12)
    ax_d.set_title("(d) Real Hallmark Semi-Synth (12/50)", loc="left", fontweight="bold", fontsize=8.3)

    fig.savefig(OUT / "Paper1_Fig9_realistic_sims.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig9_realistic_sims.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig9_realistic_sims.{pdf,png}")


if __name__ == "__main__":
    main()
