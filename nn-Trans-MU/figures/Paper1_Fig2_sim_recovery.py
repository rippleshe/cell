"""Fig 2: Overlapping Co-Activation Phase Transition & Noise Recovery Benchmark (150 x 114 mm)."""
from __future__ import annotations

import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, MODEL_COLORS as COLORS, MODEL_MARKERS as MARKERS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 11.4 / 2.54


def _load_curves(filename: str, x_col: str, x_vals: list[float], mods: tuple[str, ...]) -> dict[str, tuple[np.ndarray, ...]]:
    bucket: dict[tuple[str, float], list[tuple[float, float]]] = {}
    with (DATA / filename).open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ec_key = "e_c_oos" if "e_c_oos" in r and r["e_c_oos"] != "" else "e_c"
            bucket.setdefault((r["model"], float(r[x_col])), []).append((float(r[ec_key]), float(r["e_h"])))
    xs = np.array(x_vals, dtype=float)
    out = {}
    for m in mods:
        ecm, ec25, ec75, ehm, eh25, eh75 = [], [], [], [], [], []
        for xv in xs:
            arr = np.array(bucket[(m, float(xv))], dtype=float)
            ecm.append(np.median(arr[:, 0]))
            ec25.append(np.quantile(arr[:, 0], 0.25))
            ec75.append(np.quantile(arr[:, 0], 0.75))
            ehm.append(np.median(arr[:, 1]))
            eh25.append(np.quantile(arr[:, 1], 0.25))
            eh75.append(np.quantile(arr[:, 1], 0.75))
        out[m] = (xs, np.array(ecm), np.array(ec25), np.array(ec75), np.array(ehm), np.array(eh25), np.array(eh75))
    return out


def main() -> None:
    apply_pub_style()
    arr = np.load(DATA / "sim_arrays.npz", allow_pickle=True)
    mods_all = ("KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "Ortho-NMF", "MU-NMF", "RandInit-KKT")
    noise_curves = _load_curves("sim_noise_metrics.csv", "noise", [0.10, 0.25, 0.45, 0.70, 1.00], mods_all)
    ov_curves = _load_curves("sim_overlap_metrics.csv", "overlap", [0.00, 0.25, 0.50, 1.00, 1.50], mods_all)

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    fig.subplots_adjust(left=0.095, right=0.965, top=0.935, bottom=0.10, wspace=0.28, hspace=0.40)

    # (a) Held-out OOS Cell Loading Identity Scatter (overlap=1.0, noise=0.45): KKT-MU vs scPNMF
    ax = axes[0, 0]
    c_star = arr["sim_c_star"].ravel()
    c_kkt = arr["sim_KKT_MU_c"].ravel()
    c_scp = arr["sim_scPNMF_c"].ravel()
    rng = np.random.default_rng(42)
    idx = rng.choice(len(c_star), size=min(2500, len(c_star)), replace=False)

    r_kk = float(np.corrcoef(c_star, c_kkt)[0, 1])
    r_sc = float(np.corrcoef(c_star, c_scp)[0, 1])
    ec_kk = float(np.linalg.norm(c_kkt - c_star) / np.linalg.norm(c_star))
    ec_sc = float(np.linalg.norm(c_scp - c_star) / np.linalg.norm(c_star))

    ax.scatter(c_star[idx], c_scp[idx], s=7, alpha=0.28, color=COLORS["scPNMF"], edgecolors="none")
    ax.scatter(c_star[idx], c_kkt[idx], s=7, alpha=0.32, color=COLORS["KKT-MU"], edgecolors="none")
    lim = float(np.quantile(c_star, 0.998)) * 1.12
    bins = np.linspace(45.0, lim * 0.90, 8)
    mids, med_kk, med_sc = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        msk = (c_star >= lo) & (c_star < hi)
        if msk.sum() >= 20:
            mids.append(0.5 * (lo + hi))
            med_kk.append(float(np.median(c_kkt[msk])))
            med_sc.append(float(np.median(c_scp[msk])))
    ax.plot(mids, med_kk, "-o", color="#004C78", linewidth=1.5, markersize=3.2, zorder=4)
    ax.plot(mids, med_sc, "-D", color="#9A3B00", linewidth=1.4, markersize=3.0, zorder=3)
    ax.plot([0, lim], [0, lim], "--", color="#111827", linewidth=0.9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(0.05, 0.89, f"KKT-MU: r={r_kk:.3f}, eC={ec_kk:.3f}", transform=ax.transAxes, fontsize=8.3, color=COLORS["KKT-MU"], fontweight="bold")
    ax.text(0.05, 0.80, f"scPNMF: r={r_sc:.3f}, eC={ec_sc:.3f}", transform=ax.transAxes, fontsize=8.3, color=COLORS["scPNMF"])
    ax.set_xlabel(r"Held-out ground-truth $C^*$")
    ax.set_ylabel(r"OOS estimated $\widehat{C}$")
    ax.set_title("(a) OOS Loading Identity (ov=1.0)", loc="left", fontweight="bold")

    # (b) Overlap Phase-Transition Curve: Dictionary Error e_H vs Overlap Stress (median + IQR, 10 seeds)
    ax = axes[0, 1]
    for mod in ("KKT-MU", "NoKKT-MU", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "Ortho-NMF"):
        xs, _, _, _, ehm, eh25, eh75 = ov_curves[mod]
        ls = "--" if mod in ("NoKKT-MU", "sklearn-CD") else "-"
        ax.plot(xs, ehm, marker=MARKERS[mod], linestyle=ls, color=COLORS[mod],
                linewidth=1.4 if mod == "KKT-MU" else 1.0, markersize=4.3, label=mod,
                zorder=4 if mod == "KKT-MU" else 3)
        ax.fill_between(xs, eh25, eh75, color=COLORS[mod], alpha=0.10)
    ax.set_xlabel("Overlap & co-activation stress (n=0.45)")
    ax.set_ylabel(r"Dictionary error $e_H$ (med/IQR)")
    ax.set_xticks([0.00, 0.25, 0.50, 1.00, 1.50])
    ax.set_ylim(-0.02, 0.96)
    ax.legend(loc="upper left", ncol=2, fontsize=6.7, handlelength=1.1, columnspacing=0.4, labelspacing=0.16)
    ax.set_title("(b) Overlap Phase Transition (10 seeds)", loc="left", fontweight="bold")

    # (c) Dictionary Error e_H vs Noise (overlap=1.0, median + IQR, 10 seeds)
    ax = axes[1, 0]
    for mod in ("KKT-MU", "NNDSVD-Ortho", "sklearn-CD", "scPNMF", "Ortho-NMF", "MU-NMF"):
        xs, _, _, _, ehm, eh25, eh75 = noise_curves[mod]
        ls = "--" if mod == "sklearn-CD" else "-"
        ax.plot(xs, ehm, marker=MARKERS[mod], linestyle=ls, color=COLORS[mod],
                linewidth=1.35 if mod == "KKT-MU" else 1.0, markersize=4.3, label=mod,
                zorder=4 if mod == "KKT-MU" else 3)
        ax.fill_between(xs, eh25, eh75, color=COLORS[mod], alpha=0.10)
    ax.set_xlabel("Noise level (overlap=1.0, 10 seeds)")
    ax.set_ylabel(r"Dictionary error $e_H$ (med)")
    ax.set_xticks([0.10, 0.25, 0.45, 0.70, 1.00])
    ax.set_ylim(-0.02, 1.25)
    ax.legend(loc="upper left", ncol=2, fontsize=7.0, handlelength=1.2, columnspacing=0.45, labelspacing=0.18)
    ax.set_title("(c) Program Error vs Noise", loc="left", fontweight="bold")

    # (d) OOS Cell Loading Error e_C_oos vs Noise (overlap=1.0, median + IQR, 10 seeds)
    ax = axes[1, 1]
    for mod in ("KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "scPNMF", "RandInit-KKT"):
        xs, ecm, ec25, ec75, _, _, _ = noise_curves[mod]
        ls = "--" if mod in ("RandInit-KKT", "NoKKT-MU", "Tied-KKT") else "-"
        ax.plot(xs, ecm, marker=MARKERS[mod], linestyle=ls, color=COLORS[mod],
                linewidth=1.35 if mod == "KKT-MU" else 1.0, markersize=4.5, label=mod,
                zorder=4 if mod == "KKT-MU" else 3)
        ax.fill_between(xs, ec25, ec75, color=COLORS[mod], alpha=0.10)
    ax.set_xlabel("Noise level (overlap=1.0, 10 seeds)")
    ax.set_ylabel(r"OOS loading error $e_C$ (med)")
    ax.set_xticks([0.10, 0.25, 0.45, 0.70, 1.00])
    ax.set_ylim(0.0, 0.65)
    ax.legend(loc="upper left", ncol=2, fontsize=7.1, handlelength=1.1,
              handletextpad=0.3, columnspacing=0.45, labelspacing=0.20)
    ax.set_title("(d) OOS Loading Error vs Noise", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Fig2_sim_recovery.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig2_sim_recovery.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig2_sim_recovery.{pdf,png}")


if __name__ == "__main__":
    main()
