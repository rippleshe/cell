"""Prepare clean numpy/csv plot bundles in results/pub_plot_data/ for all Paper-1 & Supplementary figures."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from paper1_data import load_real_dataset

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "paper1"
OUT_DIR = ROOT / "results" / "pub_plot_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _compute_heldout_umap(dataset_name: str) -> np.ndarray:
    """Compute UMAP strictly on held-out test cells for leak-free qualitative plots."""
    ds = load_real_dataset(dataset_name)
    x_te = ds["x_log1p"][ds["split"] == "test"]
    a_tmp = ad.AnnData(X=x_te.copy())
    sc.pp.pca(a_tmp, n_comps=30, random_state=42)
    sc.pp.neighbors(a_tmp, n_neighbors=15, random_state=42)
    sc.tl.umap(a_tmp, min_dist=0.3, random_state=42)
    return np.asarray(a_tmp.obsm["X_umap"], dtype=np.float32)


def prepare_bundles() -> None:
    # Clean legacy plot bundles so no stale files remain
    for old in OUT_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    # Copy all authoritative paper1 result CSVs + sim arrays
    for fn in (
        "sim_noise_metrics.csv", "sim_noise_summary.csv",
        "sim_overlap_metrics.csv", "sim_overlap_summary.csv",
        "kang2018_by_seed.csv", "kang2018_summary.csv",
        "kang2018_stability.csv", "kang2018_jacc_curve.csv", "kang2018_per_program_cos.csv",
        "kang2018_s2_traj.csv", "kang2018_ora_hits.csv", "kang2018_ora_summary.csv",
        "kang2018_confounds.csv", "kang2018_k_sensitivity.csv", "kang2018_k_sensitivity_by_seed.csv",
        "hca_by_seed.csv", "hca_summary.csv",
        "hca_stability.csv", "hca_jacc_curve.csv", "hca_per_program_cos.csv",
        "hca_s2_traj.csv", "hca_ora_hits.csv", "hca_ora_summary.csv", "hca_confounds.csv",
        "pbmc68k_by_seed.csv", "pbmc68k_summary.csv",
        "pbmc68k_stability.csv", "pbmc68k_jacc_curve.csv", "pbmc68k_per_program_cos.csv",
        "pbmc68k_s2_traj.csv", "pbmc68k_ora_hits.csv", "pbmc68k_ora_summary.csv", "pbmc68k_confounds.csv",
        "query_scaling_metrics.csv", "query_scaling_summary.csv",
    ):
        src = RES_DIR / fn
        if src.exists():
            pd.read_csv(src).to_csv(OUT_DIR / fn, index=False, encoding="utf-8-sig")

    for npz_name in ("sim_arrays.npz", "kang2018_stability_mats.npz", "hca_stability_mats.npz", "pbmc68k_stability_mats.npz"):
        src = RES_DIR / npz_name
        if src.exists():
            z = np.load(src, allow_pickle=True)
            np.savez_compressed(OUT_DIR / npz_name, **{k: z[k] for k in z.files})

    # Held-out biology bundles for Kang2018 (test singlets + doublets) and HCA (test subjects)
    bundle: dict[str, np.ndarray] = {}
    for ds in ("kang2018", "hca"):
        umap_xy = _compute_heldout_umap(ds)
        z = np.load(RES_DIR / f"{ds}_repr.npz", allow_pickle=True)
        bundle[f"{ds}_umap"] = umap_xy
        bundle[f"{ds}_c"] = z["KKT_MU_c_test"]
        bundle[f"{ds}_h"] = z["KKT_MU_h"]
        bundle[f"{ds}_y"] = z["y_test"]
        bundle[f"{ds}_genes"] = z["gene_names"]
        if "stim_test" in z.files:
            bundle[f"{ds}_stim"] = z["stim_test"]
        if "KKT_MU_c_dbl" in z.files:
            bundle[f"{ds}_c_dbl"] = z["KKT_MU_c_dbl"]
            bundle[f"{ds}_stim_dbl"] = z["stim_dbl"]

    np.savez_compressed(OUT_DIR / "fig4_bio_bundle.npz", **bundle)
    print("Prepared all pub_plot_data/ bundles cleanly.", flush=True)


if __name__ == "__main__":
    prepare_bundles()
