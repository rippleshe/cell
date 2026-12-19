"""Paper-1 dataset loaders and Sim-Overlap overlapping co-activation simulator."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROUND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROUND_DIR / "data"
PRIORS_DIR = DATA_DIR / "priors"


def _to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32, copy=False)
    return np.asarray(mat, dtype=np.float32)


def l1_normalize_ch(c: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Scale each program row of H to unit L1 norm and absorb row scale into C."""
    h = np.asarray(h, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)
    scales = np.abs(h).sum(axis=1)
    active = scales > 1e-12
    dead = int((~active).sum())
    safe_s = np.where(active, scales, 1.0)
    h_bar = h / safe_s[:, None]
    c_bar = c * safe_s[None, :]
    return c_bar.astype(np.float32), h_bar.astype(np.float32), dead


def load_real_dataset(name: str, load_counts: bool = False) -> dict:
    """Load real single-cell dataset ('kang2018', 'hca', 'pbmc68k', etc.) with split and metadata."""
    ds_dir = DATA_DIR / name
    adata = ad.read_h5ad(ds_dir / "model_input.h5ad")
    labels_df = pd.read_csv(ds_dir / "labels_for_evaluation.csv")
    if len(labels_df) != adata.n_obs:
        raise RuntimeError(f"{name}: label rows {len(labels_df)} != n_obs {adata.n_obs}")

    x_log1p = _to_dense_f32(adata.X)
    y_all = np.asarray(labels_df["cell_type"].astype(str).tolist(), dtype=np.str_)
    gene_names = np.asarray(adata.var_names.astype(str).tolist(), dtype=np.str_)
    cell_ids = np.asarray(adata.obs_names.astype(str).tolist(), dtype=np.str_)

    counts_out = None
    if "counts" in adata.layers:
        counts_sp = adata.layers["counts"]
        lib_size = np.asarray(counts_sp.sum(axis=1)).ravel().astype(np.float32)
        if load_counts:
            counts_out = _to_dense_f32(counts_sp)
    else:
        lib_size = np.expm1(x_log1p).sum(axis=1).astype(np.float32)

    split = None
    sm = None
    split_path = ds_dir / "split_manifest.csv"
    if split_path.exists():
        sm = pd.read_csv(split_path)
        if sm["cell_id"].astype(str).tolist() != cell_ids.tolist():
            sm = sm.set_index("cell_id").loc[cell_ids].reset_index()
        split = np.asarray(sm["split"].astype(str).tolist(), dtype=np.str_)

    batch_key = None
    if name == "pbmc12k":
        batch_key = np.asarray(["pbmc8k" if "8k" in cid or i < 8030 else "pbmc4k" for i, cid in enumerate(cell_ids)], dtype=np.str_)
        if "batch" in adata.obs:
            batch_key = np.asarray(adata.obs["batch"].astype(str).tolist(), dtype=np.str_)
    elif "donor" in labels_df:
        batch_key = np.asarray(labels_df["donor"].astype(str).tolist(), dtype=np.str_)
    elif sm is not None:
        for cand in ("donor", "experiment"):
            if cand in sm:
                batch_key = np.asarray(sm[cand].astype(str).tolist(), dtype=np.str_)
                break

    stim = np.asarray(labels_df["stim"].astype(str).tolist(), dtype=np.str_) if "stim" in labels_df else None

    out = {
        "name": name,
        "x_log1p": x_log1p,
        "y_all": y_all,
        "gene_names": gene_names,
        "cell_ids": cell_ids,
        "lib_size": lib_size,
        "split": split,
        "batch_key": batch_key,
        "stim": stim,
    }
    if counts_out is not None:
        out["counts"] = counts_out
    return out


def load_kang_doublets() -> dict:
    """Load natural Demuxlet doublets from GSE96583 aligned to Kang2018 HVGs."""
    ad_dbl = ad.read_h5ad(DATA_DIR / "kang2018" / "doublets.h5ad")
    return {
        "x_log1p": _to_dense_f32(ad_dbl.X),
        "cell_type": np.asarray(ad_dbl.obs["cell_type"].astype(str).tolist(), dtype=np.str_),
        "stim": np.asarray(ad_dbl.obs["stim"].astype(str).tolist(), dtype=np.str_),
        "donor": np.asarray(ad_dbl.obs["donor"].astype(str).tolist(), dtype=np.str_),
    }


def generate_simulation(
    regime: str = "sim_overlap",
    noise_level: float = 0.45,
    overlap_level: float = 1.0,
    sim_seed: int = 100,
    n_cells: int = 3200,
    n_genes: int = 1000,
    n_programs: int = 12,
) -> dict:
    """Generate controlled gene-program overlap & co-activation benchmark (X0 = C* H*, noisy X, C*, H*).

    overlap_level=0.0 yields strictly disjoint block programs with single primary activation;
    overlap_level=1.0 recovers the standard biological overlap + 16 bridge genes + 2-4 co-activations.
    """
    if regime != "sim_overlap":
        raise ValueError(f"Only regime 'sim_overlap' is active (got {regime})")
    ov = max(0.0, float(overlap_level))
    rng = np.random.default_rng(sim_seed)

    h_star = rng.uniform(0.0, 0.002, size=(n_programs, n_genes)).astype(np.float32)
    genes_per_mod = n_genes // n_programs
    stride = max(1, (n_genes - genes_per_mod) // max(n_programs - 1, 1))
    span_len = max(genes_per_mod, int(round((1.0 + 0.30 * ov) * genes_per_mod)))
    n_bridge = 0 if ov <= 0.0 else max(1, int(round(max(10, genes_per_mod // 5) * ov)))
    bridge_amp = 0.25 * ov

    for k in range(n_programs):
        s = k * stride
        e = min(n_genes, s + span_len)
        h_star[k, s:e] = rng.lognormal(mean=0.0, sigma=0.50, size=e - s).astype(np.float32)
        if n_bridge > 0:
            bridge = rng.choice(n_genes, size=n_bridge, replace=False)
            h_star[k, bridge] += bridge_amp * rng.uniform(0.2, 1.0, size=len(bridge)).astype(np.float32)

    c_star = np.zeros((n_cells, n_programs), dtype=np.float32)
    y_true = np.empty(n_cells, dtype=object)
    n_id = max(1, n_programs // 2)
    minor_prob = max(0.0, 1.0 - min(1.0, ov / 0.65))
    p_raw = np.array([1.0 if k < n_id else minor_prob for k in range(n_programs)], dtype=np.float64)
    clusters = rng.choice(n_programs, size=n_cells, p=p_raw / p_raw.sum())
    for i in range(n_cells):
        cid = int(clusters[i])
        y_true[i] = f"State_{cid:02d}"
        c_star[i, cid] = float(rng.uniform(10.0, 20.0))
        sec_pool = [k for k in range(n_programs) if k != cid]
        if ov <= 0.0:
            n_sec, s_lo, s_hi = 0, 0.0, 0.0
        elif ov < 0.4:
            n_sec, s_lo, s_hi = 1, 2.0, 8.0
        elif ov < 0.8:
            n_sec, s_lo, s_hi = int(rng.integers(1, 3)), 3.0, 11.0
        elif ov <= 1.1:
            n_sec, s_lo, s_hi = int(rng.integers(2, 5)), 4.0, 14.0
        else:
            n_sec, s_lo, s_hi = int(rng.integers(3, 6)), 5.0, 16.0
        if n_sec > 0:
            chosen = rng.choice(sec_pool, size=n_sec, replace=False)
            c_star[i, chosen] = rng.uniform(s_lo, s_hi, size=n_sec).astype(np.float32)

    floor_hi = 0.02 if ov <= 0.0 else (0.10 if ov < 0.4 else (0.15 if ov < 0.8 else (0.20 if ov <= 1.1 else 0.25)))
    c_star += rng.uniform(0.0, floor_hi, size=c_star.shape).astype(np.float32)

    x0_pre = c_star @ h_star
    q99 = float(np.quantile(x0_pre[x0_pre > 0], 0.99)) if (x0_pre > 0).any() else 1.0
    c_star = (c_star * (3.2 / max(q99, 1e-6))).astype(np.float32)

    c_star_bar, h_star_bar, _ = l1_normalize_ch(c_star, h_star)
    x0 = (c_star_bar @ h_star_bar).astype(np.float32)

    mean_sig = float(x0.mean())
    cell_scale = rng.lognormal(mean=0.0, sigma=0.18 * noise_level, size=(n_cells, 1)).astype(np.float32)
    std_eps = noise_level * np.sqrt(np.maximum(x0, 1e-4) * mean_sig) * 1.6
    noise = rng.normal(0.0, 1.0, size=x0.shape).astype(np.float32) * std_eps
    x_obs = np.maximum(0.0, x0 * cell_scale + noise)
    p_drop = min(0.55, 0.40 * noise_level)
    if p_drop > 0:
        keep = rng.random(x0.shape) >= p_drop
        x_obs = x_obs * keep.astype(np.float32)

    return {
        "regime": regime,
        "noise_level": float(noise_level),
        "overlap_level": ov,
        "sim_seed": int(sim_seed),
        "x0": x0,
        "x_obs": x_obs.astype(np.float32),
        "c_star": c_star_bar,
        "h_star": h_star_bar,
        "y_true": np.asarray(y_true.tolist(), dtype=np.str_),
        "gene_names": np.asarray([f"Gene_{g:04d}" for g in range(n_genes)], dtype=np.str_),
        "cell_ids": np.asarray([f"Cell_{i:04d}" for i in range(n_cells)], dtype=np.str_),
    }
