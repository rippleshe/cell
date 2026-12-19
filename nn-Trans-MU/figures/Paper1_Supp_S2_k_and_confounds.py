"""Supp Fig S2: Kang2018 Rank-K Sensitivity (K=8..24) & Depth/Donor Confounds (150 x 122 mm)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, MODEL_COLORS as COLORS, MODEL_MARKERS as MARKERS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 12.2 / 2.54


def _load_conf(path: Path, mods: list[str]) -> dict[str, dict[str, list[float]]]:
    out = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            m = r["model"]
            if m not in mods:
                continue
            d = out.setdefault(m, {"depth": [], "eta2": []})
            d["depth"].append(abs(float(r["depth_spearman"])))
            if r["batch_eta2"] not in ("", "nan"):
                d["eta2"].append(float(r["batch_eta2"]))
    return out


def main() -> None:
    apply_pub_style()
    k_rows = {}
    with (DATA / "kang2018_k_sensitivity.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k_rows[(r["model"], int(r["K"]))] = {k: float(v) for k, v in r.items() if k not in ("K", "model")}

    conf_mods = ["KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "sklearn-CD", "Ortho-NMF", "scPNMF"]
    conf_short = ["KKT-MU", "NoKKT", "Tied", "NND-Orth", "skl-CD", "Ortho", "scPNMF"]
    kg_c = _load_conf(DATA / "kang2018_confounds.csv", conf_mods)
    hc_c = _load_conf(DATA / "hca_confounds.csv", conf_mods)

    ks = [8, 12, 16, 24]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.94, bottom=0.11, wspace=0.44, hspace=0.46)

    for ax, col, ylab, title, ylim in [
        (axes[0, 0], "ifn_auc", r"IFN-$\beta$ Stim AUC", "(a) State Isolation vs K", (0.91, 1.018)),
        (axes[0, 1], "h_offdiag_cos", "Off-diagonal cosine\n(OffCos)", "(b) Crosstalk vs Rank K", (0.0, 0.45)),
        (axes[0, 2], "dbl_auc", "Natural Doublet AUC", "(c) Doublet AUC vs K", (0.55, 0.725)),
    ]:
        for mod in ("KKT-MU", "NoKKT-MU", "Tied-KKT", "sklearn-CD", "NNDSVD-Ortho", "scPNMF", "Ortho-NMF"):
            vals = [k_rows[(mod, k)][col] for k in ks]
            ls = "--" if mod in ("NoKKT-MU", "sklearn-CD") else "-"
            ax.plot(ks, vals, marker=MARKERS[mod], linestyle=ls, color=COLORS[mod],
                    linewidth=1.3 if mod == "KKT-MU" else 0.95, markersize=4.3, label=mod,
                    zorder=4 if mod == "KKT-MU" else 3)
        ax.set_xticks(ks)
        ax.set_xlabel("Program rank K (Kang2018)")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontweight="bold")
        if col == "h_offdiag_cos":
            ax.legend(loc="upper right", ncol=1, fontsize=6.5, handlelength=1.1, labelspacing=0.14)

    for ax, src, col_key, ylab, title in [
        (axes[1, 0], kg_c, "depth", r"Per-program $|\rho_{\mathrm{depth}}|$", "(d) Kang2018 Depth"),
        (axes[1, 1], hc_c, "depth", r"Per-program $|\rho_{\mathrm{depth}}|$", "(e) HCA Depth"),
        (axes[1, 2], hc_c, "eta2", r"Donor ANOVA $\eta^2$", "(f) HCA Donor ANOVA"),
    ]:
        data = [src[m][col_key] for m in conf_mods]
        ax.boxplot(data, positions=np.arange(len(conf_mods)), widths=0.52, patch_artist=True, showfliers=False,
                   medianprops=dict(color="#D55E00", linewidth=1.1),
                   boxprops=dict(facecolor="#E8F4FA", edgecolor="#0072B2", linewidth=0.75))
        for xi, vals in enumerate(data):
            ax.scatter([xi] * len(vals), vals, s=10, color="#0072B2", alpha=0.65, zorder=3)
        ax.set_xticks(range(len(conf_mods)))
        ax.set_xticklabels(conf_short, rotation=26, ha="right", fontsize=7.6)
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.02, 0.90 if col_key == "depth" else 0.72)
        ax.set_title(title, loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Supp_S2_k_and_confounds.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Supp_S2_k_and_confounds.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Supp_S2_k_and_confounds.{pdf,png}")


if __name__ == "__main__":
    main()
