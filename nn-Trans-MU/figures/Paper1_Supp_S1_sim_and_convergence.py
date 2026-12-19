"""Supp Fig S1: Overlap Loading Transition, Program Matrix & Monotone Convergence (150 x 114 mm)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, MODEL_COLORS as COLORS, MODEL_MARKERS as MARKERS, WIDTH_IN, apply_pub_style, read_dict_table

HEIGHT_IN = 11.4 / 2.54


def _load_traj(path: Path, model: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == model:
                rnd = int(r["round"])
                xs.extend([rnd - 0.35, rnd, rnd + 0.35])
                ys.extend([float(r["loss_start"]), float(r["loss_after_enc"]), float(r["loss_after_h"])])
    return np.array(xs), np.array(ys)


def main() -> None:
    apply_pub_style()
    arr = np.load(DATA / "sim_arrays.npz", allow_pickle=True)
    kg = read_dict_table(DATA / "kang2018_summary.csv", ("model",))
    hc = read_dict_table(DATA / "hca_summary.csv", ("model",))
    pb = read_dict_table(DATA / "pbmc68k_summary.csv", ("model",))

    ov_bucket: dict[tuple[str, float], list[float]] = {}
    with (DATA / "sim_overlap_metrics.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ec_k = "e_c_oos" if "e_c_oos" in r and r["e_c_oos"] != "" else "e_c"
            ov_bucket.setdefault((r["model"], float(r["overlap"])), []).append(float(r[ec_k]))

    ovs = np.array([0.00, 0.25, 0.50, 1.00, 1.50])
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    fig.subplots_adjust(left=0.095, right=0.910, top=0.935, bottom=0.105, wspace=0.30, hspace=0.40)

    ax = axes[0, 0]
    for mod in ("KKT-MU", "NoKKT-MU", "Tied-KKT", "sklearn-CD", "NNDSVD-Ortho", "scPNMF", "RandInit-KKT"):
        meds = [float(np.median(ov_bucket[(mod, float(ov))])) for ov in ovs]
        q25 = [float(np.quantile(ov_bucket[(mod, float(ov))], 0.25)) for ov in ovs]
        q75 = [float(np.quantile(ov_bucket[(mod, float(ov))], 0.75)) for ov in ovs]
        ls = "--" if mod in ("NoKKT-MU", "Tied-KKT", "RandInit-KKT", "sklearn-CD") else "-"
        ax.plot(ovs, meds, marker=MARKERS[mod], linestyle=ls, color=COLORS[mod],
                linewidth=1.35 if mod == "KKT-MU" else 1.0, markersize=4.3, label=mod,
                zorder=4 if mod == "KKT-MU" else 3)
        ax.fill_between(ovs, q25, q75, color=COLORS[mod], alpha=0.09)
    ax.set_xlabel("Overlap & co-activation stress (n=0.45)")
    ax.set_ylabel(r"OOS loading error $e_C$ (med)")
    ax.set_xticks([0.00, 0.25, 0.50, 1.00, 1.50])
    ax.set_ylim(0.14, 0.68)
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, handlelength=1.1, columnspacing=0.40, labelspacing=0.16)
    ax.set_title("(a) OOS Error vs Overlap (10 seeds)", loc="left", fontweight="bold")

    ax = axes[0, 1]
    sim_mat = arr["sim_KKT_MU_sim"]
    im = ax.imshow(sim_mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8.0, direction="in", width=0.6)
    cb.set_label("Cosine sim.", fontsize=8.0)
    k_p = sim_mat.shape[0]
    ax.set_xticks(range(0, k_p, 2))
    ax.set_yticks(range(0, k_p, 2))
    ax.set_xlabel("Matched learned program index")
    ax.set_ylabel("True program index")
    diag_mean = float(np.diag(sim_mat).mean())
    ax.text(0.04, 0.08, f"Mean diag = {diag_mean:.4f}", transform=ax.transAxes, fontsize=8.2,
            color="#FFFFFF", fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="#0072B2", edgecolor="none", alpha=0.85))
    ax.set_title("(b) Overlap Program Match Matrix", loc="left", fontweight="bold")

    ax = axes[1, 0]
    p_kg = DATA / "kang2018_s2_traj.csv"
    for mod, col, ls in [("KKT-MU", "#0072B2", "-"), ("PGD-KKT", "#B45309", "--")]:
        xs, ys = _load_traj(p_kg, mod)
        ax.plot(xs, ys, linestyle=ls, color=col, linewidth=1.3 if mod == "KKT-MU" else 1.05, label=mod)
    ax.set_xlabel("Joint iteration round (start / enc / H)")
    ax.set_ylabel("Kang2018 objective value")
    kkt_wlin = kg[("KKT-MU",)]["w_lin_inc_frac"] * 100.0
    pgd_bt = kg[("PGD-KKT",)]["total_backtracks"]
    kkt_li = (
        f"Subproblem W/H inc: {kkt_wlin:.1f}%\n"
        f"Backtracks: KKT=0 vs PGD={pgd_bt:.0f}"
    )
    ax.text(0.96, 0.56, kkt_li, transform=ax.transAxes,
            ha="right", va="center", fontsize=7.5, color="#111827",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#0072B2", alpha=0.92))
    ax.legend(loc="upper right", handlelength=1.4)
    ax.set_title("(c) Alternating Convergence", loc="left", fontweight="bold")

    ax = axes[1, 1]
    mods = ["KKT-MU", "NoKKT-MU", "RandInit-KKT", "KKT-H0", "PGD-KKT"]
    y_kg = [kg[(m,)]["h_norm_max"] for m in mods]
    y_hc = [hc[(m,)]["h_norm_max"] for m in mods]
    y_pb = [pb[(m,)]["h_norm_max"] for m in mods]
    xp = np.arange(len(mods))
    ax.bar(xp - 0.24, y_kg, width=0.24, color="#0072B2", edgecolor="#111827", linewidth=0.5, label="Kang2018")
    ax.bar(xp, y_hc, width=0.24, color="#009E73", edgecolor="#111827", linewidth=0.5, label="HCA")
    ax.bar(xp + 0.24, y_pb, width=0.24, color="#E69F00", edgecolor="#111827", linewidth=0.5, label="PBMC68k")
    ax.set_yscale("log")
    ax.axhline(1.0, linestyle="--", color="#6B7280", linewidth=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(mods, rotation=16, ha="right", fontsize=8.0)
    ax.set_ylabel(r"Max row norm $\max_k \|H_{k:}\|_2$ (log)")
    ax.set_xlim(-0.55, len(mods) - 0.25)
    ax.set_ylim(0.5, 450.0)
    ax.legend(loc="upper left", fontsize=7.4)
    ax.set_title(r"(d) Scale Conditioning ($\beta=0.35$ vs 0)", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Supp_S1_sim_and_convergence.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Supp_S1_sim_and_convergence.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Supp_S1_sim_and_convergence.{pdf,png}")


if __name__ == "__main__":
    main()
