"""Fig 3: Multi-Seed Replicability, Matching, Permutation Null & Crosstalk on Kang2018 (150 x 124 mm)."""
from __future__ import annotations

import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, MODEL_COLORS as COLORS, MODEL_MARKERS as MARKERS, WIDTH_IN, apply_pub_style

HEIGHT_IN = 12.4 / 2.54


def _load_per_program_kang() -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    with (DATA / "kang2018_per_program_cos.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["model"] == "KKT-MU":
                out.setdefault(int(row["program"]), []).append(float(row["cos_to_ref"]))
    return out


def _load_jacc_kang() -> tuple[list[int], dict[str, list[float]], list[float]]:
    rows, nulls, ls_set = {}, {}, set()
    with (DATA / "kang2018_jacc_curve.csv").open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mod = row["model"]
            lv = int(row["top_l"])
            ls_set.add(lv)
            rows.setdefault(mod, {})[lv] = float(row["jacc_mean"])
            if mod == "KKT-MU":
                nulls[lv] = float(row["null_jacc_median"])
    ls = sorted(ls_set)
    return ls, {m: [rows[m][l] for l in ls] for m in rows}, [nulls[l] for l in ls]


def main() -> None:
    apply_pub_style()
    mats = np.load(DATA / "kang2018_stability_mats.npz")
    per_prog = _load_per_program_kang()
    ls, jacc_by_m, null_jacc = _load_jacc_kang()

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    gs_top = fig.add_gridspec(1, 3, left=0.075, right=0.915, top=0.94, bottom=0.58, wspace=0.40)
    gs_bot = fig.add_gridspec(1, 2, left=0.075, right=0.975, top=0.44, bottom=0.09, wspace=0.30)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])

    for ax, key, title, xlab, ylab in [
        (ax_a, "KKT_MU_raw_sim", "(a) Unmatched Cos", "Run B program", "Run A program"),
        (ax_b, "KKT_MU_aligned_sim", "(b) Hungarian Cos", "Matched Run B", "Run A program"),
        (ax_c, "KKT_MU_self_gram", "(c) Program Gram (H)", "Program index k'", "Program index k"),
    ]:
        mat = mats[key]
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ticks = [0, 3, 6, 9, mat.shape[0] - 1]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold")
        if key.endswith("self_gram"):
            off = float(np.abs(mat[~np.eye(mat.shape[0], dtype=bool)]).mean())
            ax.text(0.05, 0.08, f"OffCos={off:.3f}", transform=ax.transAxes, fontsize=8.4,
                    color="#111827", bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#0072B2", alpha=0.9))
            cax = fig.add_axes([0.927, 0.58, 0.015, 0.36])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=8.5, direction="in", width=0.6)

    ax_d = fig.add_subplot(gs_bot[0, 0])
    order_p = sorted(per_prog.keys(), key=lambda k: float(np.median(per_prog[k])), reverse=True)
    data_box = [per_prog[p] for p in order_p]
    ax_d.boxplot(
        data_box, positions=np.arange(len(order_p)), widths=0.55, patch_artist=True,
        showfliers=False, medianprops=dict(color="#D55E00", linewidth=1.1),
        boxprops=dict(facecolor="#D6EAF8", edgecolor="#0072B2", linewidth=0.75),
        whiskerprops=dict(color="#0072B2", linewidth=0.75),
        capprops=dict(color="#0072B2", linewidth=0.75),
    )
    for xi, p in enumerate(order_p):
        vals = per_prog[p]
        ax_d.scatter([xi] * len(vals), vals, s=13, color="#0072B2", alpha=0.88, zorder=3)
    ax_d.axhline(0.90, linestyle="--", color="#6B7280", linewidth=0.8)
    ax_d.set_xticks(range(len(order_p)))
    ax_d.set_xticklabels([f"{p}" for p in order_p], fontsize=8.4)
    ax_d.set_xlabel("Kang2018 KKT-MU programs (P01=IFN)")
    ax_d.set_ylabel("Cross-seed cosine to ref")
    ax_d.set_ylim(0.50, 1.05)
    ax_d.set_title("(d) Per-Program Stability (3 Seeds)", loc="left", fontweight="bold")

    ax_e = fig.add_subplot(gs_bot[0, 1])
    x_idx = np.arange(len(ls))
    for mod in ("KKT-MU", "sklearn-CD", "NNDSVD-Ortho", "NoKKT-MU", "scPNMF", "Ortho-NMF", "RandInit-KKT"):
        ls_sty = "--" if mod in ("sklearn-CD", "NoKKT-MU") else "-"
        ax_e.plot(x_idx, jacc_by_m[mod], marker=MARKERS[mod], linestyle=ls_sty, color=COLORS[mod],
                  linewidth=1.35 if mod == "KKT-MU" else 1.0, markersize=4.3, label=mod,
                  zorder=4 if mod == "KKT-MU" else 3)
    ax_e.plot(x_idx, null_jacc, linestyle=":", color="#111827", linewidth=1.1, label="Perm. null")
    ax_e.set_xticks(x_idx)
    ax_e.set_xticklabels([str(l) for l in ls])
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_xlabel("Top-L genes per program")
    ax_e.set_ylabel("Mean pairwise Jaccard index")
    ax_e.set_ylim(0.0, 1.66)
    ax_e.legend(loc="upper center", ncol=2, fontsize=7.6, handlelength=1.2, columnspacing=0.55, labelspacing=0.18)
    ax_e.set_title("(e) Multi-L Replicability vs Null", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Fig3_stability.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig3_stability.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig3_stability.{pdf,png}")


if __name__ == "__main__":
    main()
