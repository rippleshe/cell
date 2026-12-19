"""Fig 4: Kang2018 Co-Activation Biology - Identity UMAP, IFN-beta P01, Markers, & ORA (150 x 124 mm)."""
from __future__ import annotations

import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _fig_common import DATA_DIR as DATA, FIG_DIR as OUT, WIDTH_IN, apply_pub_style, read_dict_table

HEIGHT_IN = 12.4 / 2.54

CT_COLORS = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#7F8C8D", "#332288",
]


def _load_kang_ora_selected() -> tuple[list[dict], int]:
    wanted = [
        (1, "IFN P01", "INTERFERON_ALPHA_RESPONSE", "Hallmark"),
        (1, "IFN P01", "Defense Response To Virus", "GO_BP"),
        (1, "IFN P01", "IRF7", "CollecTRI_TF"),
        (2, "Chemok P02", "INTERFERON_GAMMA_RESPONSE", "Hallmark"),
        (4, "B-cell P04", "MHC Class II Antigen", "Reactome"),
        (3, "NK P03", "ALLOGRAFT_REJECTION", "Hallmark"),
        (6, "CD4-TNF P06", "TNFA_SIGNALING_VIA_NFKB", "Hallmark"),
        (0, "Mono P00", "Neutrophil Degranulation", "Reactome"),
        (5, "Stress P05", "Cellular Response To Heat", "Reactome"),
    ]
    rows = []
    with (DATA / "kang2018_ora_hits.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == "KKT-MU":
                rows.append(r)
    total_hits, unique_terms = 0, 0
    with (DATA / "kang2018_ora_summary.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["model"] == "KKT-MU":
                total_hits = int(float(r["total_hits"]))
                unique_terms = int(float(r.get("unique_terms", total_hits)))
                break

    picked = []
    for prog, plab, match_sub, db in wanted:
        cand = next((r for r in rows if int(r["program"]) == prog and r["database"] == db and match_sub.lower() in r["term"].lower()), None)
        if cand is None:
            cand = next((r for r in rows if int(r["program"]) == prog), None)
        if cand is not None:
            raw_t = cand["term"].split(" (GO:")[0].split(" R-HSA-")[0].replace("_", " ").title()
            for pat, rep in [
                ("Interferon Alpha", "IFN-a Response"),
                ("Interferon Gamma", "IFN-g Chemokine"),
                ("Defense Response To Virus", "Antiviral Defense"),
                ("Mhc Class Ii", "MHC-II Antigen"),
                ("Allograft Rejection", "NK Cytotoxicity"),
                ("Tnfa Signaling", "TNFa via NFkB"),
                ("Neutrophil Degranulation", "Innate Neutr. Deg."),
                ("Cellular Response To Heat", "Heat Stress Resp."),
                ("Irf7", "IRF7 Regulon"),
            ]:
                if raw_t.startswith(pat):
                    raw_t = rep
                    break
            db_tag = cand["database"].replace("CollecTRI_TF", "TF").replace("Reactome", "Reac").replace("Hallmark", "Hall").replace("GO_BP", "GO")
            picked.append({
                "label": f"{plab.split()[0]}: {raw_t} ({db_tag})".replace("Chemok:", "Chem:").replace("CD4-TNF:", "CD4:"),
                "overlap": int(float(cand["overlap_a"])),
                "nlogq": min(28.0, float(cand["neg_log10_q"])),
            })
    return picked, total_hits, unique_terms


def main() -> None:
    apply_pub_style()
    b = np.load(DATA / "fig4_bio_bundle.npz", allow_pickle=True)
    umap_xy = b["kang2018_umap"]
    y_all = b["kang2018_y"].astype(str)
    stim = b["kang2018_stim"].astype(str)
    c_mat = b["kang2018_c"]
    h_mat = b["kang2018_h"]
    genes = b["kang2018_genes"].astype(str)

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), dpi=300)
    ax_a = fig.add_axes([0.085, 0.56, 0.365, 0.38])
    ax_b = fig.add_axes([0.555, 0.56, 0.355, 0.38])
    cax_b = fig.add_axes([0.922, 0.56, 0.015, 0.38])

    cts = sorted(np.unique(y_all))
    for i, ct in enumerate(cts):
        m = y_all == ct
        short = ct.replace(" Monocytes", " Mono").replace("Dendritic cells", "DC").replace("Megakaryocytes", "MK").replace(" cells", "")
        ax_a.scatter(umap_xy[m, 0], umap_xy[m, 1], s=2.2, alpha=0.65, color=CT_COLORS[i % len(CT_COLORS)],
                     edgecolors="none", label=short, rasterized=True)
    ylo, yhi = np.quantile(umap_xy[:, 1], [0.002, 0.998])
    ax_a.set_ylim(ylo - 6.8, yhi + 1.5)
    ax_a.set_xlabel("UMAP 1")
    ax_a.set_ylabel("UMAP 2")
    ax_a.legend(loc="lower center", ncol=3, markerscale=2.5, handletextpad=0.08, columnspacing=0.32,
                labelspacing=0.16, borderaxespad=0.16, fontsize=7.3)
    ax_a.set_title("(a) Kang2018 Test Cell Types", loc="left", fontweight="bold")

    usage = c_mat[:, 1].astype(float)
    q_hi = float(np.quantile(usage, 0.99))
    u_plot = np.clip(usage / max(q_hi, 1e-8), 0.0, 1.0)
    order = np.argsort(u_plot)
    sc_plot = ax_b.scatter(umap_xy[order, 0], umap_xy[order, 1], c=u_plot[order], cmap="viridis",
                           s=2.4, alpha=0.82, edgecolors="none", vmin=0.0, vmax=1.0, rasterized=True)
    cb = fig.colorbar(sc_plot, cax=cax_b)
    cb.ax.tick_params(labelsize=8.5, direction="in", width=0.6)
    cb.set_label("Norm. P01 usage", fontsize=8.5)
    ax_b.set_ylim(ylo - 6.8, yhi + 1.5)
    ax_b.set_xlabel("UMAP 1")
    ax_b.set_ylabel("UMAP 2")
    fold = float(usage[stim == "stim"].mean() / max(usage[stim == "ctrl"].mean(), 1e-8))
    kg_sum = read_dict_table(DATA / "kang2018_summary.csv", ("model",))
    ifn_auc = kg_sum[("KKT-MU",)]["ifn_auc"]
    ax_b.text(0.04, 0.06, f"Stim/Ctrl={fold:.1f}x\nAUC={ifn_auc:.3f}", transform=ax_b.transAxes,
              fontsize=7.6, color="#111827", bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#0072B2", alpha=0.92))
    ax_b.set_title(r"(b) P01 Usage (IFN-$\beta$ Switch)", loc="left", fontweight="bold")

    ax_c = fig.add_axes([0.155, 0.09, 0.215, 0.36])
    ax_d = fig.add_axes([0.700, 0.09, 0.212, 0.36])
    cax_d = fig.add_axes([0.924, 0.09, 0.015, 0.36])

    prog_specs = [(1, "P01 IFN", "#0072B2"), (2, "P02 Chem", "#E69F00"), (4, "P04 B-MHCII", "#009E73"), (3, "P03 NK", "#D55E00")]
    labels_g, vals_g, bar_cols = [], [], []
    for pid, plab, col in prog_specs:
        top_idx = np.argsort(-h_mat[pid])[:4][::-1]
        for gi in top_idx:
            labels_g.append(f"{genes[gi]} ({plab.split()[0]})")
            vals_g.append(float(h_mat[pid, gi]))
            bar_cols.append(col)
    y_pos = np.arange(len(labels_g))
    ax_c.barh(y_pos, vals_g, color=bar_cols, height=0.72, edgecolor="#1F2937", linewidth=0.35)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels_g, fontsize=7.8)
    ax_c.set_xlabel(r"Program weight $\bar{H}_{kg}$")
    ax_c.set_xlim(0, max(vals_g) * 1.15)
    ax_c.set_title("(c) Kang2018 Marker Genes", loc="left", fontweight="bold")

    bubbles, total_hits, unique_terms = _load_kang_ora_selected()
    bubbles = bubbles[::-1]
    yb = np.arange(len(bubbles))
    x_nlogq = np.array([it["nlogq"] for it in bubbles])
    areas = np.array([it["overlap"] * 9.0 for it in bubbles])
    sc_b = ax_d.scatter(x_nlogq, yb, s=areas, c=x_nlogq, cmap="plasma", vmin=1.3, vmax=28.0,
                        edgecolors="#1F2937", linewidth=0.6, alpha=0.9)
    ax_d.axvline(-np.log10(0.05), linestyle="--", color="#6B7280", linewidth=0.8)
    ax_d.set_yticks(yb)
    ax_d.set_yticklabels([it["label"] for it in bubbles], fontsize=7.3)
    ax_d.set_xlabel(rf"$-\log_{{10}}(\mathrm{{BH}}\ q)$ ({unique_terms} uniq / {total_hits})")
    ax_d.set_xlim(0.5, 31.0)
    cb2 = fig.colorbar(sc_b, cax=cax_d)
    cb2.ax.tick_params(labelsize=8.5, direction="in", width=0.6)
    cb2.set_label(r"$-\log_{10} q$", fontsize=8.5)
    ax_d.set_title("(d) Pathway & TF ORA", loc="left", fontweight="bold")

    fig.savefig(OUT / "Paper1_Fig4_bio_annotation.pdf", dpi=300)
    fig.savefig(OUT / "Paper1_Fig4_bio_annotation.png", dpi=300)
    plt.close(fig)
    print("Saved Paper1_Fig4_bio_annotation.{pdf,png}")


if __name__ == "__main__":
    main()
