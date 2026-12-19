"""Reproducible leak-free dataset builder for Kang2018, HCA Heart, and PBMC68k."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
RAW_DIR = ROOT / "data" / "_raw"
DATA_DIR = ROOT / "data"


def _load_kang_raw_anndata() -> tuple[ad.AnnData, pd.DataFrame]:
    meta = pd.read_csv(RAW_DIR / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t", index_col=0)
    gene_lines = gzip.decompress((RAW_DIR / "GSE96583_batch2.genes.tsv.gz").read_bytes()).decode().splitlines()
    gene_names = [ln.split("\t")[1] for ln in gene_lines]
    with tarfile.open(RAW_DIR / "GSE96583_RAW.tar", "r") as tf:
        m1 = sio.mmread(io.BytesIO(gzip.decompress(tf.extractfile("GSM2560248_2.1.mtx.gz").read()))).T.tocsr().astype(np.float32)
        bc1 = gzip.decompress(tf.extractfile("GSM2560248_barcodes.tsv.gz").read()).decode().splitlines()
        m2 = sio.mmread(io.BytesIO(gzip.decompress(tf.extractfile("GSM2560249_2.2.mtx.gz").read()))).T.tocsr().astype(np.float32)
        bc2_raw = gzip.decompress(tf.extractfile("GSM2560249_barcodes.tsv.gz").read()).decode().splitlines()
        b1_set = set(bc1)
        bc2 = [f"{b}1" if b in b1_set else b for b in bc2_raw]
    adata = ad.AnnData(X=sparse.vstack([m1, m2], format="csr"))
    adata.obs_names = pd.Index(bc1 + bc2).astype(str)
    adata.var_names = pd.Index(gene_names).astype(str)
    adata.var_names_make_unique()
    meta = meta.loc[adata.obs_names]
    adata.obs["cell_type"] = meta["cell"].astype(object)
    adata.obs["stim"] = meta["stim"].astype(str).values
    adata.obs["donor"] = meta["ind"].astype(str).values
    adata.obs["multiplets"] = meta["multiplets"].astype(str).values
    return adata, meta


def _build_kang2018() -> None:
    out_dir = DATA_DIR / "kang2018"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        print("[Kang2018] Already built, skipping.")
        return

    adata, meta = _load_kang_raw_anndata()

    # Keep strictly singlets with valid curated cell_type labels (no NaN / doublets / ambs)
    keep = (adata.obs["multiplets"] == "singlet") & meta["cell"].notna().values
    adata = adata[keep].copy()
    adata.obs["cell_type"] = adata.obs["cell_type"].astype(str)
    sc.pp.filter_genes(adata, min_cells=3)

    # Deterministic stratified 70/10/20 split across (cell_type, stim) prior to HVG selection
    rng = np.random.default_rng(2026)
    splits = np.empty(adata.n_obs, dtype=object)
    strata = (adata.obs["cell_type"].astype(str) + "|" + adata.obs["stim"].astype(str)).values
    for s_val in np.unique(strata):
        idx = np.where(strata == s_val)[0].copy()
        rng.shuffle(idx)
        n_tr = int(0.70 * len(idx))
        n_va = int(0.10 * len(idx))
        splits[idx[:n_tr]] = "train"
        splits[idx[n_tr : n_tr + n_va]] = "validation"
        splits[idx[n_tr + n_va :]] = "test"

    ad_tr = adata[splits == "train"].copy()
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat_v3", subset=False)
    adata = adata[:, ad_tr.var["highly_variable"].values].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    adata.write_h5ad(out_dir / "model_input.h5ad")
    pd.DataFrame({
        "cell_id": adata.obs_names.astype(str),
        "cell_type": adata.obs["cell_type"].astype(str).values,
        "stim": adata.obs["stim"].astype(str).values,
        "donor": adata.obs["donor"].astype(str).values,
    }).to_csv(out_dir / "labels_for_evaluation.csv", index=False)
    pd.DataFrame({"cell_id": adata.obs_names.astype(str), "split": splits}).to_csv(out_dir / "split_manifest.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset": "Kang2018 GSE96583 batch2 singlets (Ctrl vs IFN-beta PBMC)",
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "stim_counts": adata.obs["stim"].value_counts().to_dict(),
        "cell_types": int(adata.obs["cell_type"].nunique()),
        "split_counts": pd.Series(splits).value_counts().to_dict(),
    }, indent=2), encoding="utf-8")
    print(f"[Kang2018] Built {adata.shape}, stim={adata.obs['stim'].value_counts().to_dict()}")


def _build_kang_doublets() -> None:
    """Save the 3,169 natural Demuxlet doublets aligned strictly to Kang2018 HVG universe."""
    ks_dir = DATA_DIR / "kang2018"
    out_h5 = ks_dir / "doublets.h5ad"
    if out_h5.exists():
        print("[Kang2018-Doublets] Already built, skipping.")
        return

    ad_ref = ad.read_h5ad(ks_dir / "model_input.h5ad")
    ad_all, meta = _load_kang_raw_anndata()
    dbl_mask = (meta["multiplets"] == "doublet").values
    ad_dbl = ad_all[dbl_mask, ad_ref.var_names].copy()
    ad_dbl.obs["cell_type"] = meta.loc[dbl_mask, "cell"].fillna("Doublet").astype(str).values
    ad_dbl.obs["stim"] = meta.loc[dbl_mask, "stim"].astype(str).values
    ad_dbl.obs["donor"] = meta.loc[dbl_mask, "ind"].astype(str).values
    ad_dbl.obs["multiplets"] = "doublet"
    ad_dbl.layers["counts"] = ad_dbl.X.copy()
    sc.pp.normalize_total(ad_dbl, target_sum=1e4)
    sc.pp.log1p(ad_dbl)
    ad_dbl.X = sparse.csr_matrix(ad_dbl.X, dtype=np.float32)
    ad_dbl.write_h5ad(out_h5)
    print(f"[Kang2018-Doublets] Built {ad_dbl.shape}, stim={ad_dbl.obs['stim'].value_counts().to_dict()}")


def _build_pbmc68k() -> None:
    out_dir = DATA_DIR / "pbmc68k"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        print("[PBMC68k] Already built, skipping.")
        return

    with tarfile.open(RAW_DIR / "pbmc68k.tar.gz", "r:gz") as tf:
        bcs = tf.extractfile("filtered_matrices_mex/hg19/barcodes.tsv").read().decode().splitlines()
        g_lines = tf.extractfile("filtered_matrices_mex/hg19/genes.tsv").read().decode().splitlines()
        genes = [ln.split("\t")[1] for ln in g_lines]
        m = sio.mmread(io.BytesIO(tf.extractfile("filtered_matrices_mex/hg19/matrix.mtx").read())).T.tocsr().astype(np.float32)

    adata = ad.AnnData(X=m)
    adata.obs_names = pd.Index(bcs).astype(str)
    adata.var_names = pd.Index(genes).astype(str)
    adata.var_names_make_unique()
    sc.pp.filter_genes(adata, min_cells=3)

    # Leak-free split: 15,000 train | 3,579 val | 50,000 real independent held-out query cells
    rng = np.random.default_rng(2026)
    perm = rng.permutation(adata.n_obs)
    splits = np.empty(adata.n_obs, dtype=object)
    splits[perm[:15000]] = "train"
    splits[perm[15000:18579]] = "validation"
    splits[perm[18579:]] = "test"

    # HVG selection fitted strictly on train split (zero test leakage)
    ad_tr = adata[splits == "train"].copy()
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat_v3", subset=False)
    hvg_mask = ad_tr.var["highly_variable"].values
    adata = adata[:, hvg_mask].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    adata.write_h5ad(out_dir / "model_input.h5ad")
    ann_path = RAW_DIR / "68k_pbmc_barcodes_annotation.tsv"
    if not ann_path.exists():
        import urllib.request
        url = "https://raw.githubusercontent.com/10XGenomics/single-cell-3prime-paper/master/pbmc68k_analysis/68k_pbmc_barcodes_annotation.tsv"
        ann_path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    ann = pd.read_csv(ann_path, sep="\t").set_index("barcodes")
    ct_vals = ann.loc[adata.obs_names.astype(str), "celltype"].astype(str).values
    pd.DataFrame({"cell_id": adata.obs_names.astype(str), "cell_type": ct_vals}).to_csv(out_dir / "labels_for_evaluation.csv", index=False)
    pd.DataFrame({"cell_id": adata.obs_names.astype(str), "split": splits}).to_csv(out_dir / "split_manifest.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset": "10x Genomics Fresh 68k PBMC (Donor A, Zheng et al. 2017)",
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "cell_types": int(pd.Series(ct_vals).nunique()),
        "split_counts": pd.Series(splits).value_counts().to_dict(),
    }, indent=2), encoding="utf-8")
    print(f"[PBMC68k] Built {adata.shape}, splits={pd.Series(splits).value_counts().to_dict()}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _build_hca() -> None:
    """Reproduce leak-free donor-inductive HCA Heart dataset (9 train / 2 val / 3 test donors)."""
    out_dir = DATA_DIR / "hca"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        print("[HCA] Already built, skipping.")
        return

    cand_paths = [
        RAW_DIR / "hca_subsampled_20k.h5ad",
        REPO_ROOT / ".archive" / "data" / "hca_subsampled_20k.h5ad",
    ]
    src = next((p for p in cand_paths if p.exists()), None)
    if src is None:
        raise FileNotFoundError(f"Missing HCA raw file in: {cand_paths}")

    raw = ad.read_h5ad(src)
    raw = raw[raw.obs["Used"].astype(str).eq("Yes").to_numpy()].copy()
    if raw.obs_names.has_duplicates or raw.var_names.has_duplicates:
        raise RuntimeError("HCA cell IDs and gene IDs must be unique.")

    donors = sorted(raw.obs["donor"].astype(str).unique().tolist())
    rng = np.random.default_rng(2026)
    rng.shuffle(donors)
    train_donors, val_donors, test_donors = donors[:9], donors[9:11], donors[11:]

    donor = raw.obs["donor"].astype(str).to_numpy()
    split = np.full(raw.n_obs, "test", dtype=object)
    split[np.isin(donor, train_donors)] = "train"
    split[np.isin(donor, val_donors)] = "validation"
    train_idx = np.flatnonzero(split == "train")

    hvg_train = ad.AnnData(
        X=raw.X[train_idx].copy(),
        obs=pd.DataFrame(index=raw.obs_names[train_idx]),
        var=raw.var.copy(),
    )
    hvg_train.layers["counts"] = hvg_train.X.copy()
    sc.pp.highly_variable_genes(hvg_train, layer="counts", flavor="seurat_v3", n_top_genes=2000, subset=False)
    hvg_mask = hvg_train.var["highly_variable"].to_numpy(dtype=bool)

    normalized = ad.AnnData(X=raw.X.copy(), obs=raw.obs[["donor"]].copy(), var=raw.var.copy())
    sc.pp.normalize_total(normalized, target_sum=1e4)
    sc.pp.log1p(normalized)

    model = ad.AnnData(
        X=sparse.csr_matrix(normalized.X[:, hvg_mask], dtype=np.float32),
        obs=raw.obs[["donor", "cell_source", "region", "sample", "source", "version"]].copy(),
        var=raw.var.iloc[np.flatnonzero(hvg_mask)].copy(),
    )
    model.layers["counts"] = raw.X[:, hvg_mask].copy()
    model.write_h5ad(out_dir / "model_input.h5ad", compression="gzip")

    pd.DataFrame({
        "cell_id": raw.obs_names.astype(str),
        "cell_type": raw.obs["cell_type"].astype(str).to_numpy(),
        "donor": donor,
        "cell_source": raw.obs["cell_source"].astype(str).to_numpy(),
        "region": raw.obs["region"].astype(str).to_numpy(),
        "sample": raw.obs["sample"].astype(str).to_numpy(),
    }).to_csv(out_dir / "labels_for_evaluation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"cell_id": raw.obs_names.astype(str), "split": split, "donor": donor}).to_csv(
        out_dir / "split_manifest.csv", index=False, encoding="utf-8-sig"
    )
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset": "scvi-tools HCA Heart subsampled 20k",
        "source_file": str(src),
        "source_sha256": _sha256(src),
        "author_qc_filter": "Used == Yes",
        "cells_after_qc": int(model.n_obs),
        "genes_raw": int(raw.n_vars),
        "n_hvg": 2000,
        "normalization": "normalize_total(target_sum=10000) then log1p; same nonnegative matrix used by Encoder and Frobenius NMF",
        "hvg": "seurat_v3, fitted on training donors only; donor not used in feature selection",
        "split_rule": "donor-level inductive split from RNG(seed=2026): 9 train donors, 2 validation donors, 3 test donors; no cell-type labels used",
        "donors": {"train": train_donors, "validation": val_donors, "test": test_donors},
        "split_counts": {
            "train": int((split == "train").sum()),
            "validation": int((split == "validation").sum()),
            "test": int((split == "test").sum()),
        },
        "model_shape": [int(model.n_obs), int(model.n_vars)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[HCA] Built {model.shape}")


if __name__ == "__main__":
    _build_kang2018()
    _build_kang_doublets()
    _build_hca()
    _build_pbmc68k()
