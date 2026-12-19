"""Build two leak-free NON-IMMUNE real single-cell benchmarks:
1. Baron2016 Human Pancreas (GSE84133): 4 human donors, endocrine/exocrine pancreas, donor-inductive split.
2. Norman2019 Perturb-seq (GSE133344): K562 single + combinatorial dual-gene CRISPRa co-activation screen.
"""
from __future__ import annotations

import gzip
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
RAW_DIR = ROOT / "data" / "_raw"
DATA_DIR = ROOT / "data"


def _canonical_norman_pert(guide_id: str) -> tuple[str, str]:
    """Convert 'NegCtrl0_KLF1__NegCtrl0_KLF1' or 'DUSP9_ETS2__DUSP9_ETS2' into (label, kind)."""
    pair = guide_id.split("__")[0]
    parts = [p for p in pair.split("_") if not p.startswith("NegCtrl")]
    parts = sorted(set(parts))
    if len(parts) == 0:
        return "ctrl", "ctrl"
    if len(parts) == 1:
        return parts[0], "single"
    return "+".join(parts), "combo"


def build_baron2016() -> None:
    out_dir = DATA_DIR / "baron2016"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        print("[Baron2016] Already built, skipping.")
        return

    tar_path = RAW_DIR / "GSE84133_RAW.tar"
    dfs_meta, mats, all_genes = [], [], None
    with tarfile.open(tar_path, "r") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if "human" not in member.name:
                continue
            donor = member.name.split("_")[1]  # human1..human4
            raw_bytes = gzip.decompress(tf.extractfile(member).read())
            df = pd.read_csv(io.BytesIO(raw_bytes))
            meta_cols = ["Unnamed: 0", "barcode", "assigned_cluster"]
            gene_cols = [c for c in df.columns if c not in meta_cols]
            if all_genes is None:
                all_genes = gene_cols
            elif gene_cols != all_genes:
                df = df.reindex(columns=meta_cols + all_genes, fill_value=0)
            m = sparse.csr_matrix(df[all_genes].to_numpy(dtype=np.float32))
            mats.append(m)
            dfs_meta.append(pd.DataFrame({
                "cell_id": [f"{donor}_{x}" for x in df["Unnamed: 0"].astype(str)],
                "donor": donor,
                "cell_type": df["assigned_cluster"].astype(str).values,
            }))

    meta = pd.concat(dfs_meta, ignore_index=True)
    x_cnt = sparse.vstack(mats, format="csr")
    adata = ad.AnnData(X=x_cnt)
    adata.obs_names = pd.Index(meta["cell_id"].values)
    adata.var_names = pd.Index(all_genes).astype(str)
    adata.var_names_make_unique()
    adata.obs["donor"] = meta["donor"].values
    adata.obs["cell_type"] = meta["cell_type"].values

    sc.pp.filter_genes(adata, min_cells=3)
    # Strict donor-inductive split: human1 + human3 train, human2 val, human4 held-out test donor
    donor_arr = adata.obs["donor"].astype(str).values
    splits = np.full(adata.n_obs, "train", dtype=object)
    splits[donor_arr == "human2"] = "validation"
    splits[donor_arr == "human4"] = "test"

    ad_tr = adata[splits == "train"].copy()
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat_v3", subset=False)
    hvg_mask = ad_tr.var["highly_variable"].values
    adata = adata[:, hvg_mask].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    adata.write_h5ad(out_dir / "model_input.h5ad", compression="gzip")
    pd.DataFrame({
        "cell_id": adata.obs_names.astype(str),
        "cell_type": adata.obs["cell_type"].astype(str).values,
        "donor": donor_arr,
    }).to_csv(out_dir / "labels_for_evaluation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "cell_id": adata.obs_names.astype(str),
        "split": splits,
        "donor": donor_arr,
    }).to_csv(out_dir / "split_manifest.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "dataset": "Baron2016 Human Pancreas (GSE84133)",
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "cell_types": int(adata.obs["cell_type"].nunique()),
        "donor_counts": pd.Series(donor_arr).value_counts().to_dict(),
        "split_counts": pd.Series(splits).value_counts().to_dict(),
        "split_rule": "donor-inductive: train=(human1, human3), val=human2, test=human4",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Baron2016] Built {adata.shape}, donors={manifest['donor_counts']}, splits={manifest['split_counts']}, types={manifest['cell_types']}")


def build_norman2019() -> None:
    """Build Norman2019 K562 CRISPRa Perturb-seq (single + dual combinatorial perturbations)."""
    out_dir = DATA_DIR / "norman2019"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model_input.h5ad").exists():
        print("[Norman2019] Already built, skipping.")
        return

    print("[Norman2019] Reading matrix.mtx.gz (this takes ~20-40 s)...", flush=True)
    bcs = gzip.decompress((RAW_DIR / "GSE133344_filtered_barcodes.tsv.gz").read_bytes()).decode().splitlines()
    g_lines = gzip.decompress((RAW_DIR / "GSE133344_filtered_genes.tsv.gz").read_bytes()).decode().splitlines()
    genes = [ln.split("\t")[1] for ln in g_lines]
    meta = pd.read_csv(RAW_DIR / "GSE133344_filtered_cell_identities.csv.gz").set_index("cell_barcode")
    with gzip.open(RAW_DIR / "GSE133344_filtered_matrix.mtx.gz", "rb") as f:
        m = sio.mmread(f).T.tocsr().astype(np.float32)

    # Filter strictly high-confidence singlets with valid guide coverage
    meta = meta.reindex(bcs)
    keep = (meta["good_coverage"] == True) & (meta["number_of_cells"] == 1) & meta["guide_identity"].notna()
    keep_idx = np.flatnonzero(keep.to_numpy())
    m = m[keep_idx]
    bcs_k = [bcs[i] for i in keep_idx]
    mk = meta.iloc[keep_idx].copy()

    parsed = [_canonical_norman_pert(str(g)) for g in mk["guide_identity"].values]
    pert_lbl = np.array([p[0] for p in parsed], dtype=object)
    pert_kind = np.array([p[1] for p in parsed], dtype=object)

    # Keep ctrl + well-powered single perturbations (n >= 150) + dual combos whose BOTH singles are kept (n >= 150)
    vc = pd.Series(pert_lbl).value_counts()
    valid_singles = {p for p, c in vc.items() if ("+" not in p) and p != "ctrl" and c >= 150}
    valid_combos = set()
    for p, c in vc.items():
        if "+" in p and c >= 150:
            a, b = p.split("+")
            if a in valid_singles and b in valid_singles:
                valid_combos.add(p)
    # Cap ctrl at 4000 randomly (deterministic) so ctrl doesn't overwhelm latent variance
    rng = np.random.default_rng(2026)
    keep_p = np.isin(pert_lbl, list(valid_singles | valid_combos))
    ctrl_idx = np.flatnonzero(pert_lbl == "ctrl")
    if len(ctrl_idx) > 4000:
        ctrl_keep = rng.choice(ctrl_idx, size=4000, replace=False)
    else:
        ctrl_keep = ctrl_idx
    sel_idx = np.sort(np.concatenate([np.flatnonzero(keep_p), ctrl_keep]))

    m_sel = m[sel_idx]
    bcs_sel = [bcs_k[i] for i in sel_idx]
    pert_sel = pert_lbl[sel_idx]
    kind_sel = pert_kind[sel_idx]
    gem_sel = mk["gemgroup"].astype(str).values[sel_idx]

    # Cap total cells at 32k only if needed? Check how many cells survive first!
    adata = ad.AnnData(X=m_sel)
    adata.obs_names = pd.Index(bcs_sel).astype(str)
    adata.var_names = pd.Index(genes).astype(str)
    adata.var_names_make_unique()
    adata.obs["cell_type"] = pert_sel.astype(str)
    adata.obs["pert_kind"] = kind_sel.astype(str)
    adata.obs["donor"] = gem_sel  # gemgroup batch!

    sc.pp.filter_genes(adata, min_cells=10)
    # Stratified 70/10/20 split by perturbation identity (zero leakage)
    splits = np.empty(adata.n_obs, dtype=object)
    for p_val in np.unique(adata.obs["cell_type"].values):
        idx = np.flatnonzero(adata.obs["cell_type"].values == p_val).copy()
        rng.shuffle(idx)
        n_tr = int(0.70 * len(idx))
        n_va = int(0.10 * len(idx))
        splits[idx[:n_tr]] = "train"
        splits[idx[n_tr : n_tr + n_va]] = "validation"
        splits[idx[n_tr + n_va :]] = "test"

    ad_tr = adata[splits == "train"].copy()
    sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat_v3", subset=False)
    hvg_mask = ad_tr.var["highly_variable"].values
    adata = adata[:, hvg_mask].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)

    adata.write_h5ad(out_dir / "model_input.h5ad", compression="gzip")
    pd.DataFrame({
        "cell_id": adata.obs_names.astype(str),
        "cell_type": adata.obs["cell_type"].astype(str).values,
        "pert_kind": adata.obs["pert_kind"].astype(str).values,
        "donor": adata.obs["donor"].astype(str).values,
    }).to_csv(out_dir / "labels_for_evaluation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "cell_id": adata.obs_names.astype(str),
        "split": splits,
        "donor": adata.obs["donor"].astype(str).values,
    }).to_csv(out_dir / "split_manifest.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "dataset": "Norman2019 K562 CRISPRa Perturb-seq (GSE133344)",
        "n_cells": int(adata.n_obs),
        "n_hvg": int(adata.n_vars),
        "n_singles": len(valid_singles),
        "n_combos": len(valid_combos),
        "single_perts": sorted(valid_singles),
        "combo_perts": sorted(valid_combos),
        "kind_counts": pd.Series(kind_sel).value_counts().to_dict(),
        "split_counts": pd.Series(splits).value_counts().to_dict(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Norman2019] Built {adata.shape}, kinds={manifest['kind_counts']}, "
          f"singles={len(valid_singles)}, combos={len(valid_combos)}, splits={manifest['split_counts']}")


if __name__ == "__main__":
    build_baron2016()
    build_norman2019()
