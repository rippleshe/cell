"""Three realistic Negative-Binomial UMI simulation benchmarks answering reviewer/teammate rigor:
1. NB-scsim (cNMF/Splatter-style): 13 identity + 1 cross-type continuous activity (U(0.1,0.7))
   + 25% overlapping genes + ~2% nonzero background + 6% count-sum doublets + K misspecification sweep.
2. Trajectory-Corr: Smooth pseudotime waves (no discrete clusters!) + correlated co-activation (rho~0.72)
   + sinusoidal cell cycle + overlapping H* + NB UMI counts.
3. MSigDB-SemiSynth: 12 real human Hallmark pathways (authentic overlaps: IFN-a/g J=0.33, E2F/G2M J=0.22,
   Hypoxia/Glycolysis J=0.19) + 439 real decoy Hallmark genes (G=2000) + ~2.2% background + NB UMI counts
   + exact 50-Hallmark BH-FDR ORA ground-truth recovery & cross-seed stability.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
from sklearn.utils.extmath import randomized_svd

from paper1_data import PRIORS_DIR, l1_normalize_ch
from paper1_kkt_and_baselines import (
    _compute_train_scalar,
    fit_nn_ae_baseline,
    fit_nn_ae_ortho_baseline,
    fit_ridge_clip_from_nmf,
    infer_kkt_fixed_steps_zerosync,
    infer_linear_clip_oos,
)
from paper1_metrics import cosine_matrix, run_traceable_ora
from paper1_models import (
    fit_kkt_anchored_ch,
    fit_nmf_family,
    fit_scpnmf_baseline,
    fit_sklearn_nmf_baseline,
)

ROUND_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROUND_DIR / "results" / "paper1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ORTHO_BETA = 0.35

HALLMARK_12 = [
    "TNFA_SIGNALING_VIA_NFKB",
    "INFLAMMATORY_RESPONSE",
    "INTERFERON_ALPHA_RESPONSE",
    "INTERFERON_GAMMA_RESPONSE",
    "IL6_JAK_STAT3_SIGNALING",
    "HYPOXIA",
    "GLYCOLYSIS",
    "OXIDATIVE_PHOSPHORYLATION",
    "E2F_TARGETS",
    "G2M_CHECKPOINT",
    "MTORC1_SIGNALING",
    "APOPTOSIS",
]

MODELS_SIM = (
    "KKT-MU",
    "NoKKT-MU",
    "Tied-KKT",
    "NNDSVD-Ortho",
    "Ridge-Clip",
    "NN-AE",
    "NN-AE-Ortho",
    "scPNMF",
    "sklearn-CD",
    "PCA",
)


def _sample_nb_counts(mu: np.ndarray, bcv: float, rng: np.random.Generator) -> np.ndarray:
    """Sample exact Negative Binomial integer counts: Var = mu + (bcv^2) * mu^2 via Gamma-Poisson mixture."""
    mu_safe = np.maximum(mu, 1e-10).astype(np.float64)
    shape = 1.0 / (bcv * bcv)
    rate_scale = mu_safe / shape  # Gamma(shape, scale=mu/shape) has mean=mu, var=bcv^2 * mu^2
    lam = rng.gamma(shape=shape, scale=rate_scale)
    return rng.poisson(lam).astype(np.float32)


def _norm_log1p(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    lib = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(counts * (target_sum / lib)).astype(np.float32)


def _corr_matrix_rows(m: np.ndarray) -> np.ndarray:
    mc = m - m.mean(axis=1, keepdims=True)
    nrm = np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
    u = mc / nrm
    return u @ u.T


# =============================================================================
# 1. SUITE A: NB-scsim (cNMF/Splatter-style + overlap + 2% bg + 6% doublets)
# =============================================================================
def gen_nb_scsim(
    seed: int = 100,
    n_singlets: int = 3400,
    n_dbl: int = 204,
    n_genes: int = 1200,
    n_id: int = 13,
    bcv: float = 0.50,
    lib_log_mean: float = 6.9,
    lib_log_std: float = 0.55,
) -> dict:
    """Generate cNMF/Splatter-style NB counts: 13 identity + 1 cross-type continuous activity + 25% overlap + 6% doublets."""
    rng = np.random.default_rng(seed)
    k_tot = n_id + 1  # last program is shared activity program
    # Non-zero gene-specific baseline (lognormal -> ~1.5-3% of peak DE weight)
    h_star = rng.uniform(0.015, 0.045, size=(k_tot, n_genes)).astype(np.float32)
    h_de_mask = np.zeros((k_tot, n_genes), dtype=np.int32)

    stride = n_genes // k_tot
    span = int(round(1.32 * stride))  # ~25% adjacent overlap!
    for k in range(k_tot):
        s = (k * stride) % n_genes
        idx = np.arange(s, s + span) % n_genes
        h_star[k, idx] += rng.lognormal(mean=0.0, sigma=0.45, size=len(idx)).astype(np.float32)
        h_de_mask[k, idx] = 1
        # Add 14 random bridge genes shared across programs
        br = rng.choice(n_genes, size=14, replace=False)
        h_star[k, br] += (0.55 * rng.uniform(0.3, 1.0, size=len(br))).astype(np.float32)
        h_de_mask[k, br] = 1

    # Row-normalize H* so usage phi sums cleanly to 1.0 per cell
    h_prob = h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)

    # Cell usages: 13 discrete identities; 4 types host continuous activity phi ~ Uniform(0.1, 0.7) (35% active)
    active_types = {0, 1, 2, 3}
    id_assign = rng.integers(0, n_id, size=n_singlets)
    phi = np.zeros((n_singlets, k_tot), dtype=np.float32)
    act_bin = np.zeros(n_singlets, dtype=np.int32)
    for i in range(n_singlets):
        ct = int(id_assign[i])
        if ct in active_types and rng.random() < 0.35:
            p_act = float(rng.uniform(0.10, 0.70))
            phi[i, -1] = p_act
            phi[i, ct] = 1.0 - p_act
            act_bin[i] = 1
        else:
            phi[i, ct] = 1.0

    # Sample singlet NB counts
    lib = np.exp(rng.normal(lib_log_mean, lib_log_std, size=(n_singlets, 1))).astype(np.float32)
    mu_sng = lib * (phi @ h_prob)
    cnt_sng = _sample_nb_counts(mu_sng, bcv=bcv, rng=rng)

    # Synthesize 6% count-sum doublets from distinct identity pairs
    cnt_dbl = np.zeros((n_dbl, n_genes), dtype=np.float32)
    for i in range(n_dbl):
        ta, tb = rng.choice(n_id, size=2, replace=False)
        ia = int(rng.choice(np.flatnonzero(id_assign == ta)))
        ib = int(rng.choice(np.flatnonzero(id_assign == tb)))
        cnt_dbl[i] = cnt_sng[ia] + cnt_sng[ib]

    x_sng = _norm_log1p(cnt_sng)
    x_dbl = _norm_log1p(cnt_dbl)
    # Build expected target profile in same normalized scale for C* alignment
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_prob)
    return {
        "name": "nb_scsim",
        "x_sng": x_sng,
        "x_dbl": x_dbl,
        "c_star": c_star_bar,
        "h_star": h_star_bar,
        "h_de_mask": h_de_mask,
        "id_assign": id_assign,
        "act_bin": act_bin,
        "act_phi": phi[:, -1].copy(),
        "zero_frac": round(float((cnt_sng == 0).mean()), 4),
        "gene_names": np.asarray([f"G{g:04d}" for g in range(n_genes)]),
        "k_true": k_tot,
    }


# =============================================================================
# 2. SUITE B: Trajectory-Corr (smooth pseudotime + rho~0.72 correlated programs)
# =============================================================================
def gen_trajectory_corr(
    seed: int = 100,
    n_cells: int = 3600,
    n_genes: int = 1200,
    bcv: float = 0.50,
    lib_log_mean: float = 6.9,
    lib_log_std: float = 0.50,
) -> dict:
    """Smooth continuous trajectory (6 wave programs) + 2 correlated (rho~0.72) + 2 cyclic/stress programs + NB counts."""
    rng = np.random.default_rng(seed)
    k_tot = 10
    h_star = rng.uniform(0.015, 0.045, size=(k_tot, n_genes)).astype(np.float32)
    stride = n_genes // k_tot
    span = int(round(1.30 * stride))
    for k in range(k_tot):
        s = (k * stride) % n_genes
        idx = np.arange(s, s + span) % n_genes
        h_star[k, idx] += rng.lognormal(mean=0.0, sigma=0.45, size=len(idx)).astype(np.float32)
        br = rng.choice(n_genes, size=15, replace=False)
        h_star[k, br] += (0.50 * rng.uniform(0.3, 1.0, size=len(br))).astype(np.float32)
    h_prob = h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)

    # Continuous pseudotime t in [0, 1] -> zero discrete clusters!
    t = np.sort(rng.uniform(0.0, 1.0, size=n_cells)).astype(np.float32)
    c_raw = np.zeros((n_cells, k_tot), dtype=np.float32)
    centers = np.linspace(0.08, 0.92, 6)
    for k, ctr in enumerate(centers):
        c_raw[:, k] = np.exp(-0.5 * ((t - ctr) / 0.14) ** 2) + 0.05

    # Two explicitly correlated co-activated programs (Gaussian copula rho=0.75)
    z_pair = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.75], [0.75, 1.0]], size=n_cells)
    c_raw[:, 6] = np.exp(0.75 * z_pair[:, 0]) * 0.45
    c_raw[:, 7] = np.exp(0.75 * z_pair[:, 1]) * 0.45

    # Sinusoidal cell-cycle wave & sporadic stress wave
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_cells)
    c_raw[:, 8] = 0.55 * (0.5 + 0.5 * np.sin(theta)) + 0.04
    c_raw[:, 9] = rng.exponential(0.35, size=n_cells).astype(np.float32) + 0.03

    phi = c_raw / np.maximum(c_raw.sum(axis=1, keepdims=True), 1e-12)
    lib = np.exp(rng.normal(lib_log_mean, lib_log_std, size=(n_cells, 1))).astype(np.float32)
    cnt = _sample_nb_counts(lib * (phi @ h_prob), bcv=bcv, rng=rng)
    x_obs = _norm_log1p(cnt)
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_prob)
    return {
        "name": "trajectory_corr",
        "x_obs": x_obs,
        "c_star": c_star_bar,
        "h_star": h_star_bar,
        "t": t,
        "emp_pair_rho": round(float(np.corrcoef(phi[:, 6], phi[:, 7])[0, 1]), 3),
        "zero_frac": round(float((cnt == 0).mean()), 4),
        "gene_names": np.asarray([f"G{g:04d}" for g in range(n_genes)]),
        "k_true": k_tot,
    }


# =============================================================================
# 3. SUITE C: MSigDB-SemiSynth (12 real Hallmark pathways + 439 decoy genes)
# =============================================================================
def load_hallmark_libs_and_universe() -> tuple[dict[str, set[str]], list[str], dict[str, dict[str, set[int]]]]:
    df = pd.read_csv(PRIORS_DIR / "msigdb_hallmark_human.tsv", sep="\t")
    all_sets: dict[str, set[str]] = {
        str(src): set(grp["target"].astype(str).tolist())
        for src, grp in df.groupby("source")
    }
    union_12 = sorted(set().union(*(all_sets[p] for p in HALLMARK_12)))
    other_genes = sorted(set().union(*(s for p, s in all_sets.items() if p not in HALLMARK_12)) - set(union_12))
    rng = np.random.default_rng(2026)
    decoys = sorted(rng.choice(other_genes, size=2000 - len(union_12), replace=False).tolist())
    universe = union_12 + decoys
    g2i = {g: i for i, g in enumerate(universe)}
    hm_idx = {
        p: {g2i[g] for g in gs if g in g2i}
        for p, gs in all_sets.items()
    }
    hm_idx = {p: s for p, s in hm_idx.items() if len(s) >= 8}
    return all_sets, universe, {"Hallmark": hm_idx}


def gen_msigdb_semisynth(
    universe: list[str],
    hm_idx: dict[str, set[int]],
    seed: int = 100,
    n_cells: int = 3600,
    bcv: float = 0.48,
    lib_log_mean: float = 7.0,
    lib_log_std: float = 0.50,
) -> dict:
    """Real Hallmark pathway topology H* + 1-4% non-zero bg + multi-program continuous co-activation + NB UMI."""
    rng = np.random.default_rng(seed)
    k_tot = len(HALLMARK_12)
    n_genes = len(universe)
    # Realistic 0.01-0.04 non-zero background on every gene (matching teammate request!)
    h_star = rng.uniform(0.01, 0.04, size=(k_tot, n_genes)).astype(np.float32)
    for k, pname in enumerate(HALLMARK_12):
        idx = sorted(hm_idx[pname])
        h_star[k, idx] += rng.lognormal(mean=0.0, sigma=0.40, size=len(idx)).astype(np.float32)
    h_prob = h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)

    # Realistic continuous co-activation: 1 primary + 2-3 secondary Hallmark programs
    c_raw = rng.uniform(0.0, 0.15, size=(n_cells, k_tot)).astype(np.float32)
    for i in range(n_cells):
        prim = int(rng.integers(0, k_tot))
        c_raw[i, prim] = float(rng.uniform(10.0, 20.0))
        sec_pool = [k for k in range(k_tot) if k != prim]
        n_sec = int(rng.integers(2, 4))
        chosen = rng.choice(sec_pool, size=n_sec, replace=False)
        c_raw[i, chosen] = rng.uniform(4.0, 12.0, size=n_sec).astype(np.float32)

    phi = c_raw / np.maximum(c_raw.sum(axis=1, keepdims=True), 1e-12)
    lib = np.exp(rng.normal(lib_log_mean, lib_log_std, size=(n_cells, 1))).astype(np.float32)
    cnt = _sample_nb_counts(lib * (phi @ h_prob), bcv=bcv, rng=rng)
    x_obs = _norm_log1p(cnt)
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_prob)
    return {
        "name": "msigdb_semisynth",
        "x_obs": x_obs,
        "c_star": c_star_bar,
        "h_star": h_star_bar,
        "zero_frac": round(float((cnt == 0).mean()), 4),
        "gene_names": np.asarray(universe, dtype=np.str_),
        "k_true": k_tot,
    }


# =============================================================================
# SHARED FITTER & UPGRADED METRICS (Gram error, ROC-AUC, PCA, ORA recovery)
# =============================================================================
def _fit_and_infer_one(
    model_name: str,
    x_tr: np.ndarray,
    x_te: np.ndarray,
    k: int,
    seed: int,
    dev: torch.device,
    x_dbl: np.ndarray | None = None,
    base_nmf_cache: dict | None = None,
) -> dict:
    """Fit on x_tr and zero-refit infer x_te (and optional x_dbl)."""
    if model_name == "PCA":
        # Signed truncated SVD (fair linear baseline: allow sign-flip matching downstream!)
        u, s, vt = randomized_svd(x_tr, n_components=k, random_state=seed)
        # x_tr ≈ u @ diag(s) @ vt ; C_te = x_te @ v
        v = vt.T.astype(np.float32)
        c_te = (x_te @ v).astype(np.float32)
        c_dbl = (x_dbl @ v).astype(np.float32) if x_dbl is not None else None
        return {"h_signed": vt.astype(np.float32), "c_te_signed": c_te, "c_dbl_signed": c_dbl, "is_pca": True}

    if model_name == "KKT-MU":
        fr = fit_kkt_anchored_ch(x_tr, x_val=None, latent_dim=k, use_kkt=True, seed=seed)
        w = fr["encoder"].W.detach().cpu().numpy().astype(np.float32)
        inf_te = infer_kkt_fixed_steps_zerosync(x_te, fr["h_raw"], w, 1, dev)
        inf_dbl = infer_kkt_fixed_steps_zerosync(x_dbl, fr["h_raw"], w, 1, dev) if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}

    if model_name == "NoKKT-MU":
        fr = fit_kkt_anchored_ch(x_tr, x_val=None, latent_dim=k, use_kkt=False, seed=seed)
        w = fr["encoder"].W.detach().cpu().numpy().astype(np.float32)
        inf_te = infer_kkt_fixed_steps_zerosync(x_te, fr["h_raw"], w, 0, dev)
        inf_dbl = infer_kkt_fixed_steps_zerosync(x_dbl, fr["h_raw"], w, 0, dev) if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}

    if model_name in ("Tied-KKT", "NNDSVD-Ortho", "Ridge-Clip"):
        nmf = base_nmf_cache if base_nmf_cache is not None else fit_nmf_family(
            x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=seed
        )
        if model_name == "Ridge-Clip":
            fr = fit_ridge_clip_from_nmf(x_tr, None, nmf)
            inf_te = infer_linear_clip_oos(fr, x_te)
            inf_dbl = infer_linear_clip_oos(fr, x_dbl) if x_dbl is not None else None
            return {"h_bar": fr["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}
        w_t, s_t = _compute_train_scalar(x_tr, nmf["h_raw"], dev)
        steps = 1 if model_name == "Tied-KKT" else 50
        inf_te = infer_kkt_fixed_steps_zerosync(x_te, nmf["h_raw"], w_t, steps, dev, True, s_t)
        inf_dbl = infer_kkt_fixed_steps_zerosync(x_dbl, nmf["h_raw"], w_t, steps, dev, True, s_t) if x_dbl is not None else None
        return {"h_bar": nmf["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}

    if model_name == "NN-AE":
        fr = fit_nn_ae_baseline(x_tr, None, latent_dim=k, epochs=70, batch_size=256, lr=3e-3, seed=seed)
        inf_te = infer_linear_clip_oos(fr, x_te)
        inf_dbl = infer_linear_clip_oos(fr, x_dbl) if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}

    if model_name == "NN-AE-Ortho":
        fr = fit_nn_ae_ortho_baseline(x_tr, None, latent_dim=k, epochs=70, batch_size=256, lr=3e-3, seed=seed)
        inf_te = infer_linear_clip_oos(fr, x_te)
        inf_dbl = infer_linear_clip_oos(fr, x_dbl) if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": inf_te["c_bar"], "c_dbl": inf_dbl["c_bar"] if inf_dbl else None, "is_pca": False}

    if model_name == "scPNMF":
        fr = fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed)
        c_te, _, _ = l1_normalize_ch((x_te @ fr["w_proj"]).astype(np.float32), fr["h_raw"])
        c_dbl = l1_normalize_ch((x_dbl @ fr["w_proj"]).astype(np.float32), fr["h_raw"])[0] if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": c_te, "c_dbl": c_dbl, "is_pca": False}

    if model_name == "sklearn-CD":
        fr = fit_sklearn_nmf_baseline(x_tr, latent_dim=k, max_iter=500, seed=seed)
        c_te, _, _ = l1_normalize_ch(fr["nmf_obj"].transform(x_te).astype(np.float32), fr["h_raw"])
        c_dbl = l1_normalize_ch(fr["nmf_obj"].transform(x_dbl).astype(np.float32), fr["h_raw"])[0] if x_dbl is not None else None
        return {"h_bar": fr["h_bar"], "c_te": c_te, "c_dbl": c_dbl, "is_pca": False}

    raise ValueError(model_name)


def _score_common(out: dict, c_te_star: np.ndarray, h_star: np.ndarray) -> dict:
    """Unified scoring handling both nonnegative NMF models and signed PCA fairly."""
    k_ref = h_star.shape[0]
    if out["is_pca"]:
        h_s = out["h_signed"]
        c_s = out["c_te_signed"]
        sim_signed = cosine_matrix(h_star, h_s)
        sim_abs = np.abs(sim_signed)
        ri, ci = linear_sum_assignment(-sim_abs)
        order = ci[np.argsort(ri)]
        signs = np.sign(np.diag(sim_signed[:, order]))
        signs[signs == 0] = 1.0
        h_al = h_s[order] * signs[:, None]
        c_al = c_s[:, order] * signs[None, :]
        # Positive-clipped L1 copy for ORA/Gram comparison
        h_pos = np.maximum(h_al, 0.0)
        h_pos_bar = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-12)
        diag_c = np.diag(cosine_matrix(h_star, h_al))
        # Normalized H error on sign-aligned L2 rows vs L2-normalized H*
        h_ref_l2 = h_star / np.maximum(np.linalg.norm(h_star, axis=1, keepdims=True), 1e-12)
        h_al_l2 = h_al / np.maximum(np.linalg.norm(h_al, axis=1, keepdims=True), 1e-12)
        e_h = float(np.linalg.norm(h_al_l2 - h_ref_l2) / max(np.linalg.norm(h_ref_l2), 1e-12))
        c_ref_l2 = c_te_star / np.maximum(np.linalg.norm(c_te_star, axis=0, keepdims=True), 1e-12)
        c_al_l2 = c_al / np.maximum(np.linalg.norm(c_al, axis=0, keepdims=True), 1e-12)
        e_c = float(np.linalg.norm(c_al_l2 - c_ref_l2) / max(np.linalg.norm(c_ref_l2), 1e-12))
        g_star = _corr_matrix_rows(h_star)
        g_est = _corr_matrix_rows(h_al)
        gram_err = float(np.linalg.norm(g_est - g_star) / max(np.linalg.norm(g_star), 1e-12))
        c_corr_s = np.corrcoef(c_te_star.T)
        c_corr_e = np.corrcoef(c_al.T)
        c_corr_err = float(np.linalg.norm(np.nan_to_num(c_corr_e) - np.nan_to_num(c_corr_s)) / max(np.linalg.norm(np.nan_to_num(c_corr_s)), 1e-12))
        act_r = [float(np.corrcoef(c_te_star[:, j], c_al[:, j])[0, 1]) for j in range(k_ref)]
        h_self = cosine_matrix(h_al, h_al)
        off_cos = float(np.abs(h_self[~np.eye(k_ref, dtype=bool)]).mean())
        return {
            "h_aligned": h_pos_bar, "h_score": h_al, "c_aligned": c_al,
            "e_h": round(e_h, 4), "e_c_oos": round(e_c, 4),
            "cos_mean": round(float(diag_c.mean()), 4), "cos_min": round(float(diag_c.min()), 4),
            "gram_err": round(gram_err, 4), "c_corr_err": round(c_corr_err, 4),
            "c_pearson_mean": round(float(np.nanmean(act_r)), 4),
            "offdiag_cos": round(off_cos, 4),
        }

    h_bar = out["h_bar"]
    c_te = out["c_te"]
    sim = cosine_matrix(h_star, h_bar)
    ri, ci = linear_sum_assignment(-sim)
    order = ci[np.argsort(ri)]
    h_al = h_bar[order]
    c_al = c_te[:, order]
    diag_c = np.diag(cosine_matrix(h_star, h_al))

    # Row-L2 normalized error so PCA and NMF share exact comparable scale for e_H / e_C_oos
    h_ref_l2 = h_star / np.maximum(np.linalg.norm(h_star, axis=1, keepdims=True), 1e-12)
    h_al_l2 = h_al / np.maximum(np.linalg.norm(h_al, axis=1, keepdims=True), 1e-12)
    e_h = float(np.linalg.norm(h_al_l2 - h_ref_l2) / max(np.linalg.norm(h_ref_l2), 1e-12))
    c_ref_l2 = c_te_star / np.maximum(np.linalg.norm(c_te_star, axis=0, keepdims=True), 1e-12)
    c_al_l2 = c_al / np.maximum(np.linalg.norm(c_al, axis=0, keepdims=True), 1e-12)
    e_c = float(np.linalg.norm(c_al_l2 - c_ref_l2) / max(np.linalg.norm(c_ref_l2), 1e-12))

    g_star = _corr_matrix_rows(h_star)
    g_est = _corr_matrix_rows(h_al)
    gram_err = float(np.linalg.norm(g_est - g_star) / max(np.linalg.norm(g_star), 1e-12))
    c_corr_s = np.corrcoef(c_te_star.T)
    c_corr_e = np.corrcoef(c_al.T)
    c_corr_err = float(np.linalg.norm(np.nan_to_num(c_corr_e) - np.nan_to_num(c_corr_s)) / max(np.linalg.norm(np.nan_to_num(c_corr_s)), 1e-12))
    act_r = [float(np.corrcoef(c_te_star[:, j], c_al[:, j])[0, 1]) for j in range(k_ref)]
    h_self = cosine_matrix(h_al, h_al)
    off_cos = float(np.abs(h_self[~np.eye(k_ref, dtype=bool)]).mean())
    return {
        "h_aligned": h_al, "h_score": h_al, "c_aligned": c_al,
        "e_h": round(e_h, 4), "e_c_oos": round(e_c, 4),
        "cos_mean": round(float(diag_c.mean()), 4), "cos_min": round(float(diag_c.min()), 4),
        "gram_err": round(gram_err, 4), "c_corr_err": round(c_corr_err, 4),
        "c_pearson_mean": round(float(np.nanmean(act_r)), 4),
        "offdiag_cos": round(off_cos, 4),
    }


def _run_suite_nb_scsim(dev: torch.device, seeds=(100, 101, 102, 103, 104)) -> None:
    print("\n=== SUITE 1: NB-SCSIM (13 id + 1 act + 25% overlap + 2% bg + 6% doublets) ===", flush=True)
    rows = []
    for sd in seeds:
        sim = gen_nb_scsim(seed=sd)
        perm = np.random.default_rng(sd + 500).permutation(len(sim["x_sng"]))
        n_tr = int(0.70 * len(sim["x_sng"]))
        tr_i, te_i = perm[:n_tr], perm[n_tr:]
        x_tr, x_te = sim["x_sng"][tr_i], sim["x_sng"][te_i]
        c_te_st = sim["c_star"][te_i]
        act_bin_te = sim["act_bin"][te_i]
        act_phi_te = sim["act_phi"][te_i]
        k = sim["k_true"]

        nmf_cache = fit_nmf_family(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
        for m in MODELS_SIM:
            out = _fit_and_infer_one(m, x_tr, x_te, k, 42, dev, x_dbl=sim["x_dbl"], base_nmf_cache=nmf_cache)
            sc = _score_common(out, c_te_st, sim["h_star"])
            # Activity program (last true index k-1) AUROC & Pearson r (matches cNMF Fig 2f!)
            act_auc = float(roc_auc_score(act_bin_te, sc["c_aligned"][:, -1]))
            act_r = float(np.corrcoef(act_phi_te, sc["c_aligned"][:, -1])[0, 1])
            # Gene assignment ROC-AUC (matches cNMF Fig 2e: DE genes vs background genes)
            gene_aucs = [float(roc_auc_score(sim["h_de_mask"][j], sc["h_score"][j])) for j in range(k)]
            # Doublet detection AUROC via inverse Simpson k_eff (for PCA use squared loadings)
            def _eff_k(mat):
                mp = np.abs(mat) if out["is_pca"] else np.maximum(mat, 0.0)
                p = mp / np.maximum(mp.sum(axis=1, keepdims=True), 1e-8)
                return 1.0 / np.maximum(np.sum(p * p, axis=1), 1e-8)
            c_te_raw = out["c_te_signed"] if out["is_pca"] else out["c_te"]
            c_dbl_raw = out["c_dbl_signed"] if out["is_pca"] else out["c_dbl"]
            dbl_auc = float(roc_auc_score(
                np.concatenate([np.zeros(len(c_te_raw)), np.ones(len(c_dbl_raw))]),
                np.concatenate([_eff_k(c_te_raw), _eff_k(c_dbl_raw)]),
            ))
            rows.append({
                "suite": "nb_scsim", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"], "c_pearson_mean": sc["c_pearson_mean"],
                "offdiag_cos": sc["offdiag_cos"], "gene_de_auc": round(float(np.mean(gene_aucs)), 4),
                "act_auc": round(act_auc, 4), "act_r": round(act_r, 4), "dbl_auc": round(dbl_auc, 4),
            })
        print(f"  [NB-scsim s={sd}, zero={sim['zero_frac']:.2%}] KKT-MU cos_min={rows[-10]['cos_min']:.3f} "
              f"gram={rows[-10]['gram_err']:.3f} actAUC={rows[-10]['act_auc']:.3f} dblAUC={rows[-10]['dbl_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sim_nb_scsim_metrics.csv", index=False, encoding="utf-8-sig")
    grp = df.groupby("model", sort=False)
    summ = grp.mean(numeric_only=True).round(4)
    summ["cos_min_med"] = grp["cos_min"].median().round(4)
    summ["collapse_rate"] = grp["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    summ.to_csv(OUT_DIR / "sim_nb_scsim_summary.csv", encoding="utf-8-sig")

    # K-misspecification sweep (true K*=14, sweep K in {10, 12, 14, 16, 18}, 3 seeds)
    print("  Running K-misspecification sweep on NB-scsim (K=10..18, 3 seeds)...", flush=True)
    k_rows = []
    for k_try in (10, 12, 14, 16, 18):
        for sd in seeds[:3]:
            sim = gen_nb_scsim(seed=sd)
            perm = np.random.default_rng(sd + 500).permutation(len(sim["x_sng"]))
            n_tr = int(0.70 * len(sim["x_sng"]))
            x_tr, x_te = sim["x_sng"][perm[:n_tr]], sim["x_sng"][perm[n_tr:]]
            act_bin_te = sim["act_bin"][perm[n_tr:]]
            nmf_c = fit_nmf_family(x_tr, latent_dim=k_try, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=400, min_rounds=200, seed=42)
            for m in ("KKT-MU", "NoKKT-MU", "NNDSVD-Ortho", "scPNMF", "sklearn-CD"):
                out = _fit_and_infer_one(m, x_tr, x_te, k_try, 42, dev, base_nmf_cache=nmf_c)
                sim_mat = cosine_matrix(sim["h_star"], out["h_bar"])
                best_per_true = sim_mat.max(axis=1)
                # Activity recovery = best matched column AUC on test
                act_auc_best = max(float(roc_auc_score(act_bin_te, out["c_te"][:, j])) for j in range(k_try))
                k_rows.append({
                    "K_fit": k_try, "K_true": 14, "seed": sd, "model": m,
                    "true_prog_cos_mean": round(float(best_per_true.mean()), 4),
                    "true_prog_cos_min": round(float(best_per_true.min()), 4),
                    "frac_true_gt_08": round(float((best_per_true >= 0.80).mean()), 4),
                    "act_auc_best": round(act_auc_best, 4),
                })
    df_k = pd.DataFrame(k_rows)
    df_k.to_csv(OUT_DIR / "sim_nb_ksweep_metrics.csv", index=False, encoding="utf-8-sig")
    df_k.groupby(["K_fit", "model"], sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / "sim_nb_ksweep_summary.csv", encoding="utf-8-sig")


def _run_suite_trajectory(dev: torch.device, seeds=(100, 101, 102, 103, 104)) -> None:
    print("\n=== SUITE 2: TRAJECTORY-CORR (continuous waves + rho~0.75 + NB counts) ===", flush=True)
    rows = []
    for sd in seeds:
        sim = gen_trajectory_corr(seed=sd)
        perm = np.random.default_rng(sd + 700).permutation(len(sim["x_obs"]))
        n_tr = int(0.70 * len(sim["x_obs"]))
        tr_i, te_i = perm[:n_tr], perm[n_tr:]
        x_tr, x_te = sim["x_obs"][tr_i], sim["x_obs"][te_i]
        c_te_st = sim["c_star"][te_i]
        t_te = sim["t"][te_i]
        k = sim["k_true"]

        nmf_cache = fit_nmf_family(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
        for m in MODELS_SIM:
            out = _fit_and_infer_one(m, x_tr, x_te, k, 42, dev, base_nmf_cache=nmf_cache)
            sc = _score_common(out, c_te_st, sim["h_star"])
            # Correlation of the 2 correlated programs (indices 6,7)
            est_rho = float(np.corrcoef(sc["c_aligned"][:, 6], sc["c_aligned"][:, 7])[0, 1])
            true_rho = float(np.corrcoef(c_te_st[:, 6], c_te_st[:, 7])[0, 1])
            # Mean absolute pseudotime correlation across the 6 wave programs (max-abs alignment)
            wave_r = [float(np.corrcoef(c_te_st[:, j], sc["c_aligned"][:, j])[0, 1]) for j in range(6)]
            # Global pseudotime linear/rank predictability from all 6 wave loadings (via correlation with t)
            t_r_max = max(abs(float(np.corrcoef(t_te, sc["c_aligned"][:, j])[0, 1])) for j in range(6))
            rows.append({
                "suite": "trajectory_corr", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"],
                "wave_r_mean": round(float(np.mean(wave_r)), 4),
                "c_pearson_mean": sc["c_pearson_mean"],
                "rho_true": round(true_rho, 4), "rho_est": round(est_rho, 4),
                "rho_abs_err": round(abs(est_rho - true_rho), 4),
                "t_r_max": round(t_r_max, 4), "offdiag_cos": sc["offdiag_cos"],
            })
        print(f"  [Traj s={sd}, zero={sim['zero_frac']:.2%}, rho_true={rows[-10]['rho_true']:.2f}] "
              f"KKT-MU eH={rows[-10]['e_h']:.3f} waveR={rows[-10]['wave_r_mean']:.3f} rho_err={rows[-10]['rho_abs_err']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sim_trajectory_metrics.csv", index=False, encoding="utf-8-sig")
    grp = df.groupby("model", sort=False)
    summ = grp.mean(numeric_only=True).round(4)
    summ["cos_min_med"] = grp["cos_min"].median().round(4)
    summ["collapse_rate"] = grp["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    summ.to_csv(OUT_DIR / "sim_trajectory_summary.csv", encoding="utf-8-sig")


def _run_suite_msigdb(dev: torch.device, seeds=(100, 101, 102, 103, 104)) -> None:
    print("\n=== SUITE 3: MSIGDB-SEMISYNTH (12 real Hallmark + 439 decoy + 1-4% bg + NB) ===", flush=True)
    _, universe, libs = load_hallmark_libs_and_universe()
    hm_idx = libs["Hallmark"]
    planted_set = set(HALLMARK_12)

    rows = []
    ora_sets_by_model: dict[str, list[set[str]]] = {}
    for sd in seeds:
        sim = gen_msigdb_semisynth(universe, hm_idx, seed=sd)
        perm = np.random.default_rng(sd + 900).permutation(len(sim["x_obs"]))
        n_tr = int(0.70 * len(sim["x_obs"]))
        tr_i, te_i = perm[:n_tr], perm[n_tr:]
        x_tr, x_te = sim["x_obs"][tr_i], sim["x_obs"][te_i]
        c_te_st = sim["c_star"][te_i]
        k = sim["k_true"]

        nmf_cache = fit_nmf_family(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
        for m in MODELS_SIM:
            out = _fit_and_infer_one(m, x_tr, x_te, k, 42, dev, base_nmf_cache=nmf_cache)
            sc = _score_common(out, c_te_st, sim["h_star"])
            # Exact BH-FDR ORA across ALL 50 Hallmark pathways (12 planted + 38 decoys!)
            df_ora = run_traceable_ora(sc["h_aligned"], sim["gene_names"], libs, top_l=60, q_thresh=0.05)
            top1_exact = 0
            sig_terms: set[str] = set()
            if len(df_ora):
                sig_terms = set(df_ora["term"].astype(str).tolist())
                for j in range(k):
                    sub = df_ora[df_ora["program"] == j].sort_values("q_value")
                    if len(sub) and str(sub.iloc[0]["term"]) == HALLMARK_12[j]:
                        top1_exact += 1
            tp = len(sig_terms & planted_set)
            fp = len(sig_terms - planted_set)
            prec = tp / max(tp + fp, 1)
            rec = tp / float(k)
            ora_f1 = 2 * prec * rec / max(prec + rec, 1e-12)
            ora_sets_by_model.setdefault(m, []).append(sig_terms)

            rows.append({
                "suite": "msigdb_semisynth", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"], "c_pearson_mean": sc["c_pearson_mean"],
                "offdiag_cos": sc["offdiag_cos"],
                "top1_exact_rate": round(top1_exact / float(k), 4),
                "planted_recall": round(rec, 4), "ora_fp_terms": fp,
                "ora_f1": round(ora_f1, 4), "ora_total_uniq": len(sig_terms),
            })
        print(f"  [MSigDB s={sd}, zero={sim['zero_frac']:.2%}] KKT-MU top1={rows[-10]['top1_exact_rate']:.2%} "
              f"ORA_F1={rows[-10]['ora_f1']:.3f} eH={rows[-10]['e_h']:.3f} cos_min={rows[-10]['cos_min']:.3f}", flush=True)

    # Pairwise cross-seed Jaccard stability of recovered Hallmark term sets
    jacc_map = {}
    for m, s_list in ora_sets_by_model.items():
        js = []
        for i in range(len(s_list)):
            for j in range(i + 1, len(s_list)):
                u = len(s_list[i] | s_list[j])
                js.append(len(s_list[i] & s_list[j]) / max(u, 1))
        jacc_map[m] = round(float(np.mean(js)), 4) if js else 0.0

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sim_msigdb_metrics.csv", index=False, encoding="utf-8-sig")
    grp = df.groupby("model", sort=False)
    summ = grp.mean(numeric_only=True).round(4)
    summ["cos_min_med"] = grp["cos_min"].median().round(4)
    summ["collapse_rate"] = grp["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    summ["ora_seed_jacc"] = [jacc_map[m] for m in summ.index]
    summ.to_csv(OUT_DIR / "sim_msigdb_summary.csv", encoding="utf-8-sig")


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _run_suite_nb_scsim(dev)
    _run_suite_trajectory(dev)
    _run_suite_msigdb(dev)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("\nALL 3 REALISTIC NB SIMULATION SUITES COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
