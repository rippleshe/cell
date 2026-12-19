"""Shared publication styling, 9-model Okabe-Ito palette/markers, and CSV helpers for Paper-1 figures."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = FIG_DIR.parent / "results" / "pub_plot_data"
WIDTH_IN = 15.0 / 2.54

MODEL_COLORS = {
    "KKT-MU": "#0072B2",
    "NoKKT-MU": "#56B4E9",
    "NNDSVD-Ortho": "#E69F00",
    "sklearn-CD": "#7C3AED",
    "Ortho-NMF": "#009E73",
    "MU-NMF": "#94A3B8",
    "scPNMF": "#D55E00",
    "Tied-KKT": "#0F766E",
    "RandInit-KKT": "#4B5563",
    "KKT-H0": "#CC79A7",
    "PGD-KKT": "#B45309",
}

MODEL_MARKERS = {
    "KKT-MU": "P",
    "NoKKT-MU": "h",
    "NNDSVD-Ortho": "s",
    "sklearn-CD": "^",
    "Ortho-NMF": "o",
    "MU-NMF": "v",
    "scPNMF": "D",
    "Tied-KKT": "d",
    "RandInit-KKT": "X",
    "KKT-H0": "*",
    "PGD-KKT": "<",
}


def apply_pub_style(with_ticks: bool = True) -> None:
    """Apply consistent 150 mm two-column Times New Roman 8.5pt publication typography."""
    cfg = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.linewidth": 0.75,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if with_ticks:
        cfg.update({
            "axes.labelsize": 9.0,
            "axes.labelweight": "bold",
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
        })
    mpl.rcParams.update(cfg)


def read_dict_table(path: Path, key_cols: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, float]]:
    """Load a UTF-8 CSV into a keyed dictionary of float metrics."""
    out: dict[tuple[str, ...], dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = tuple(r[c] for c in key_cols)
            parsed: dict[str, float] = {}
            for col, val in r.items():
                if col not in key_cols and val not in ("", "nan", "NaN"):
                    try:
                        parsed[col] = float(val)
                    except ValueError:
                        pass
            out[k] = parsed
    return out
