"""Comprehensive upgrade suite for KKT-MU:
1. New critical baselines: Ridge-Clip, Pinv-Clip, 1-layer ReLU NN-AE, LinearSCVI-ready hook.
2. Truncated-iteration Pareto frontier: NNDSVD-Ortho(t=1,2,5,10,25,50), Tied-KKT(k=1,2,5,10), KKT-MU(k=1,2).
3. Fair timing: 20-repeat median/IQR, dense vs sparse CSR (CPU/GPU), zero-sync Tied-KKT GPU, 50k->1M cell streaming.
4. Theoretical KKT residual & monotonicity + Jacobian contraction empirical verification.
5. Clustering & annotation diagnostics (train->test kNN Macro-F1, Linear Probe Macro-F1, multi-res Leiden,
   Kang2018 Ctrl Leiden confusion, and 3-seed ORA summary).
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from paper1_data import generate_simulation, l1_normalize_ch, load_kang_doublets, load_real_dataset
from paper1_metrics import (
    align_and_score_recovery,
    build_count_level_mixtures,
    evaluate_coactivation_metrics,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
)
from paper1_models import (
    _chunked_recon_mse,
    _scale_match_init_fast,
    fit_kkt_anchored_ch,
    fit_nmf_family,
    fit_scpnmf_baseline,
    fit_sklearn_nmf_baseline,
)

ROUND_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROUND_DIR / "results" / "paper1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ORTHO_BETA = 0.35


# =============================================================================
# 1. NEW BASELINES: Ridge-Clip, Pinv-Clip, 1-layer ReLU Non-Negative AE
# =============================================================================
def fit_ridge_clip_from_nmf(
    x_train: np.ndarray,
    x_val: np.ndarray | None,
    nmf_fit: dict,
    lambdas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
    device: str | torch.device | None = None,
) -> dict:
    """Closed-form Ridge encoder W_ridge = (X^T X + lam I)^-1 X^T C_train via single eigendecomposition."""
    dev = torch.device(device) if device is not None else nmf_fit["device"]
    t0 = time.perf_counter()
    h_raw = nmf_fit["h_raw"]
    scales = np.abs(h_raw).sum(axis=1)
    safe_s = np.where(scales > 1e-12, scales, 1.0)
    c_raw_tr = (nmf_fit["c_bar"] / safe_s[None, :]).astype(np.float32)

    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    ct = torch.as_tensor(c_raw_tr, dtype=torch.float32, device=dev)
    n_tr, n_g = xt.shape
    gram = (xt.T @ xt).to(torch.float64)
    rhs = (xt.T @ ct).to(torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    eigvals = eigvals.clamp_min(0.0)
    qt_rhs = eigvecs.T @ rhs

    best_lam = lambdas[0]
    best_w = None
    best_mse = float("inf")
    ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    for lam in lambdas:
        reg = lam * (float(n_tr) / float(n_g))
        w_cand = (eigvecs @ (qt_rhs / (eigvals[:, None] + reg))).to(torch.float32)
        c_va = (xv @ w_cand).clamp_min(1e-8)
        err = 0.0
        for s in range(0, xv.shape[0], 4096):
            d = c_va[s : s + 4096] @ ht - xv[s : s + 4096]
            err += float((d * d).sum(dtype=torch.float64).item())
        mse_va = err / max(xv.numel(), 1)
        if mse_va < best_mse:
            best_mse = mse_va
            best_lam = lam
            best_w = w_cand.clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0 + nmf_fit["elapsed_seconds"], 2)
    c_out = (xt @ best_w).clamp_min(1e-8).cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_out, h_raw)
    return {
        "w_enc": best_w.cpu().numpy().astype(np.float32),
        "h_raw": h_raw,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "fit_mse": round(_chunked_recon_mse(c_out, h_raw, x_train), 6),
        "dead_factors": dead,
        "best_lambda": best_lam,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


def fit_pinv_clip_from_nmf(x_train: np.ndarray, nmf_fit: dict, reg: float = 1e-3) -> dict:
    """Closed-form dictionary pseudoinverse encoder W_pinv = H^T (H H^T + reg I)^-1, clipped non-negative at forward."""
    h_raw = np.asarray(nmf_fit["h_raw"], dtype=np.float64)
    k = h_raw.shape[0]
    w_pinv = (h_raw.T @ np.linalg.inv(h_raw @ h_raw.T + reg * np.eye(k))).astype(np.float32)
    c_out = np.maximum(1e-8, x_train @ w_pinv)
    c_bar, h_bar, dead = l1_normalize_ch(c_out, nmf_fit["h_raw"])
    return {
        "w_enc": w_pinv,
        "h_raw": nmf_fit["h_raw"],
        "c_bar": c_bar,
        "h_bar": h_bar,
        "fit_mse": round(_chunked_recon_mse(c_out, nmf_fit["h_raw"], x_train), 6),
        "dead_factors": dead,
        "elapsed_seconds": nmf_fit["elapsed_seconds"],
        "device": nmf_fit["device"],
    }


@torch.no_grad()
def infer_linear_clip_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    dev = torch.device(device) if device is not None else fit_res["device"]
    wt = torch.as_tensor(fit_res["w_enc"], dtype=torch.float32, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    c_raw = (xt @ wt).clamp_min(1e-8).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    e2e = time.perf_counter() - t0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tk0 = time.perf_counter()
    _ = (xt @ wt).clamp_min(1e-8)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    kern = time.perf_counter() - tk0
    c_bar, h_bar, _ = l1_normalize_ch(c_raw, fit_res["h_raw"])
    mse = _chunked_recon_mse(c_bar, h_bar, x_test)
    return {"c_bar": c_bar, "test_mse": round(mse, 6), "infer_seconds": round(e2e, 6), "kernel_seconds": round(kern, 6)}


def fit_nn_ae_baseline(
    x_train: np.ndarray,
    x_val: np.ndarray | None,
    latent_dim: int = 16,
    anchor_steps: int = 60,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """1-layer non-negative autoencoder: C = ReLU(X W_enc), X_hat = C H_dec (H_dec >= 0 via projected Adam).
    Matched NNDSVD + orthogonal MU anchor_steps=60 initialization, parameter count, and 0.5/B sum MSE scale.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_tr, n_g = xt.shape

    from paper1_models import _anchor_h_nndsvd, _nndsvd_init_mats
    t0 = time.perf_counter()
    if anchor_steps > 0:
        h_init = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=anchor_steps, ortho_beta=ORTHO_BETA)
    else:
        _, h_init = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
    with torch.no_grad():
        h_unit = h_init / torch.linalg.norm(h_init, dim=1, keepdim=True).clamp_min(1e-8)
        w_init = h_unit.T.clamp_min(1e-4).contiguous()
        _scale_match_init_fast(xt @ h_unit.T, h_unit @ h_unit.T, xt @ w_init, w_init)

    w_enc = torch.nn.Parameter(w_init.clone())
    h_dec = torch.nn.Parameter(h_unit.clone())
    opt = torch.optim.Adam([w_enc, h_dec], lr=lr)

    best_val = float("inf")
    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=gen, device=dev)
        for s in range(0, n_tr, batch_size):
            xb = xt[perm[s : s + batch_size]]
            opt.zero_grad(set_to_none=True)
            c = torch.relu(xb @ w_enc)
            recon = c @ h_dec
            loss = 0.5 * torch.sum((recon - xb) ** 2) / float(xb.shape[0])
            loss.backward()
            opt.step()
            with torch.no_grad():
                w_enc.clamp_min_(0.0)
                h_dec.clamp_min_(1e-10)
        if ep % 5 == 0 or ep == epochs:
            with torch.no_grad():
                err = 0.0
                for s in range(0, xv.shape[0], 4096):
                    xb = xv[s : s + 4096]
                    d = torch.relu(xb @ w_enc) @ h_dec - xb
                    err += float((d * d).sum(dtype=torch.float64).item())
                v_mse = 0.5 * err / float(xv.shape[0])
                if v_mse < best_val:
                    best_val = v_mse
                    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        c_raw = torch.relu(xt @ best_w).clamp_min(1e-8).cpu().numpy().astype(np.float32)
        h_raw = best_h.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "w_enc": best_w.cpu().numpy().astype(np.float32),
        "h_raw": h_raw,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "fit_mse": round(_chunked_recon_mse(c_raw, h_raw, x_train), 6),
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


def fit_nn_ae_ortho_baseline(
    x_train: np.ndarray,
    x_val: np.ndarray | None,
    latent_dim: int = 16,
    anchor_steps: int = 60,
    ortho_beta: float = ORTHO_BETA,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Same 1-layer ReLU NN-AE with matched anchor_steps=60 and orthogonality penalty beta=0.35 on H_dec."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_tr, n_g = xt.shape

    from paper1_models import _anchor_h_nndsvd, _nndsvd_init_mats
    t0 = time.perf_counter()
    if anchor_steps > 0:
        h_init = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=anchor_steps, ortho_beta=ortho_beta)
    else:
        _, h_init = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
    with torch.no_grad():
        h_unit = h_init / torch.linalg.norm(h_init, dim=1, keepdim=True).clamp_min(1e-8)
        w_init = h_unit.T.clamp_min(1e-4).contiguous()
        _scale_match_init_fast(xt @ h_unit.T, h_unit @ h_unit.T, xt @ w_init, w_init)

    w_enc = torch.nn.Parameter(w_init.clone())
    h_dec = torch.nn.Parameter(h_unit.clone())
    opt = torch.optim.Adam([w_enc, h_dec], lr=lr)
    eye = torch.eye(latent_dim, device=dev)

    best_val = float("inf")
    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=gen, device=dev)
        for s in range(0, n_tr, batch_size):
            xb = xt[perm[s : s + batch_size]]
            opt.zero_grad(set_to_none=True)
            c = torch.relu(xb @ w_enc)
            recon = c @ h_dec
            mse = 0.5 * torch.sum((recon - xb) ** 2) / float(xb.shape[0])
            hh = h_dec @ h_dec.T
            loss = mse + 0.25 * ortho_beta * torch.sum((hh - eye) ** 2)
            loss.backward()
            opt.step()
            with torch.no_grad():
                w_enc.clamp_min_(0.0)
                h_dec.clamp_min_(1e-10)
        if ep % 5 == 0 or ep == epochs:
            with torch.no_grad():
                err = 0.0
                for s in range(0, xv.shape[0], 4096):
                    xb = xv[s : s + 4096]
                    d = torch.relu(xb @ w_enc) @ h_dec - xb
                    err += float((d * d).sum(dtype=torch.float64).item())
                v_obj = 0.5 * err / float(xv.shape[0]) + 0.25 * ortho_beta * float(((h_dec @ h_dec.T - eye) ** 2).sum().item())
                if v_obj < best_val:
                    best_val = v_obj
                    best_w, best_h = w_enc.detach().clone(), h_dec.detach().clone()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        c_raw = torch.relu(xt @ best_w).clamp_min(1e-8).cpu().numpy().astype(np.float32)
        h_raw = best_h.cpu().numpy().astype(np.float32)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "w_enc": best_w.cpu().numpy().astype(np.float32),
        "h_raw": h_raw,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "fit_mse": round(_chunked_recon_mse(c_raw, h_raw, x_train), 6),
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "device": dev,
    }


@torch.no_grad()
def infer_kkt_fixed_steps_zerosync(
    x_test: np.ndarray,
    h_raw: np.ndarray,
    w_enc: np.ndarray,
    k_steps: int,
    dev: torch.device,
    use_cached_scalar: bool = False,
    scalar_s: float = 1.0,
) -> dict:
    """Zero-CPU-sync fixed-step KKT / MU forward for Pareto frontier & fair GPU timing."""
    ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
    wt = torch.as_tensor(w_enc, dtype=torch.float32, device=dev)
    hht = ht @ ht.T

    def _fn(xt: torch.Tensor) -> torch.Tensor:
        c = (xt @ wt).clamp_min(1e-8)
        if use_cached_scalar:
            c = c * scalar_s
        if k_steps <= 0:
            return c
        xht = xt @ ht.T
        for _ in range(k_steps):
            c = (c * (xht / (c @ hht).clamp_min(1e-8))).clamp_min(1e-8)
        return c

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    c_raw = _fn(xt).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    e2e = time.perf_counter() - t0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tk0 = time.perf_counter()
    _ = _fn(xt)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    kern = time.perf_counter() - tk0
    c_bar, h_bar, _ = l1_normalize_ch(c_raw, h_raw)
    mse = _chunked_recon_mse(c_bar, h_bar, x_test)
    return {"c_bar": c_bar, "test_mse": round(mse, 6), "infer_seconds": e2e, "kernel_seconds": kern}


def _compute_train_scalar(x_train: np.ndarray, h_raw: np.ndarray, dev: torch.device) -> tuple[np.ndarray, float]:
    """Compute tied unit-transpose W and global scalar s* on TRAIN only (zero test sync!)."""
    with torch.no_grad():
        xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
        ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
        h_unit = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
        hht = ht @ ht.T
        xht = xt @ ht.T
        c_init = (xt @ h_unit.T).clamp_min(1e-4)
        numer = float((c_init * xht).sum(dtype=torch.float64).item())
        denom = max(float(((c_init.T @ c_init).to(torch.float64) * hht.to(torch.float64)).sum().item()), 1e-12)
        s_star = max(1e-8, numer / denom)
        return h_unit.T.cpu().numpy().astype(np.float32), s_star


# =============================================================================
# 2. CLUSTERING & ANNOTATION DIAGNOSTICS (Macro-F1, Linear Probe, Multi-res Leiden)
# =============================================================================
def _multi_res_leiden_best(z_l2: np.ndarray, y: np.ndarray, resolutions=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0), seed=42) -> tuple[float, float, int]:
    nn = NearestNeighbors(n_neighbors=min(16, len(z_l2)), metric="euclidean", n_jobs=1).fit(z_l2)
    dists, nbr = nn.kneighbors(z_l2, return_distance=True)
    nbr_idx, nbr_dist = nbr[:, 1:], dists[:, 1:]
    n_nodes, k_nn = nbr_idx.shape
    u = np.repeat(np.arange(n_nodes, dtype=np.int64), k_nn)
    v = nbr_idx.reshape(-1).astype(np.int64)
    d = nbr_dist.reshape(-1)
    a, b = np.minimum(u, v), np.maximum(u, v)
    valid = a != b
    a, b, d = a[valid], b[valid], d[valid]
    _, uniq = np.unique(a * n_nodes + b, return_index=True)
    au, bu, du = a[uniq], b[uniq], d[uniq]
    wu = np.exp(-du / max(float(np.median(du)), 1e-8)).astype(np.float64)
    g = ig.Graph(n=n_nodes, edges=np.column_stack([au, bu]), directed=False)
    g.es["weight"] = wu.tolist()

    best_ari, best_res, best_nc = -1.0, 0.0, 0
    for r in resolutions:
        part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight", resolution_parameter=r, n_iterations=3, seed=seed)
        ari = float(adjusted_rand_score(y, np.asarray(part.membership, dtype=np.int32)))
        if ari > best_ari:
            best_ari, best_res, best_nc = ari, r, len(part)
    return round(best_ari, 4), best_res, best_nc


def eval_transfer_diagnostics(c_tr: np.ndarray, y_tr: np.ndarray, c_te: np.ndarray, y_te: np.ndarray, eval_multires: bool = True) -> dict:
    """Zero-leakage train->test kNN transfer & LogisticRegression linear probe + multi-res Leiden."""
    def _l2(m):
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    m_tr = (y_tr != "Unassigned") & (y_tr != "Unlabeled")
    m_te = (y_te != "Unassigned") & (y_te != "Unlabeled")
    ztr, ytr = _l2(c_tr[m_tr]), y_tr[m_tr]
    zte, yte = _l2(c_te[m_te]), y_te[m_te]
    # Fit kNN=15 transfer strictly on train (cap train at 20k for speed on large datasets)
    if len(ztr) > 20000:
        idx = np.random.default_rng(42).choice(len(ztr), 20000, replace=False)
        ztr_s, ytr_s = ztr[idx], ytr[idx]
    else:
        ztr_s, ytr_s = ztr, ytr
    knn = KNeighborsClassifier(n_neighbors=15, metric="euclidean", n_jobs=1).fit(ztr_s, ytr_s)
    yp_knn = knn.predict(zte)

    # Linear probe (multinomial logistic regression on L2-normalized program scores)
    clf = LogisticRegression(max_iter=500, random_state=42).fit(ztr_s, ytr_s)
    yp_lr = clf.predict(zte)

    out = {
        "knn15_macro_f1": round(float(f1_score(yte, yp_knn, average="macro", zero_division=0)), 4),
        "knn15_weighted_f1": round(float(f1_score(yte, yp_knn, average="weighted", zero_division=0)), 4),
        "knn15_bal_acc": round(float(balanced_accuracy_score(yte, yp_knn)), 4),
        "linprobe_macro_f1": round(float(f1_score(yte, yp_lr, average="macro", zero_division=0)), 4),
        "linprobe_weighted_f1": round(float(f1_score(yte, yp_lr, average="weighted", zero_division=0)), 4),
    }
    if eval_multires:
        bari, bres, bnc = _multi_res_leiden_best(zte, yte)
        out["leiden_best_ari"] = bari
        out["leiden_best_res"] = bres
        out["leiden_best_n_clusters"] = bnc
    return out


# =============================================================================
# 3. KKT RESIDUAL THEORY, MONOTONICITY & JACOBIAN CONTRACTION VERIFICATION
# =============================================================================
@torch.no_grad()
def kkt_residual_stats(xt: torch.Tensor, c: torch.Tensor, ht: torch.Tensor, hht: torch.Tensor) -> tuple[float, float]:
    """Exact convex fixed-H NNLS objective 0.5/(NG)||CH-X||^2 and normalized KKT residual ||min(C, G)||_F / ||X H^T||_F."""
    xht = xt @ ht.T
    grad = c @ hht - xht
    # Complementarity + dual feasibility residual: 0 iff exact KKT point!
    r_mat = torch.minimum(c, grad)
    kkt_res = float(torch.linalg.norm(r_mat).item() / max(float(torch.linalg.norm(xht).item()), 1e-12))
    # Fast Frobenius MSE via trace
    x_sq = float((xt * xt).sum(dtype=torch.float64).item())
    c_xh = float((c * xht).sum(dtype=torch.float64).item())
    cc_hh = float(((c.T @ c).to(torch.float64) * hht.to(torch.float64)).sum().item())
    obj = max(0.0, 0.5 * (x_sq - 2.0 * c_xh + cc_hh) / float(xt.numel()))
    return obj, kkt_res


def run_kkt_theory_audit() -> None:
    print("\n=== PHASE: KKT RESIDUAL, MONOTONICITY & JACOBIAN CONTRACTION AUDIT ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    jac_rows = []

    datasets = [
        ("Sim_ov0.5", "sim", 0.5),
        ("Sim_ov1.0", "sim", 1.0),
        ("Sim_ov1.5", "sim", 1.5),
        ("Kang2018", "real", "kang2018"),
        ("HCA", "real", "hca"),
        ("PBMC68k", "real", "pbmc68k"),
    ]
    for name, kind, arg in datasets:
        if kind == "sim":
            sd = generate_simulation("sim_overlap", noise_level=0.45, overlap_level=arg, sim_seed=100)
            perm = np.random.default_rng(1100).permutation(len(sd["x_obs"]))
            n_tr = int(0.70 * len(sd["x_obs"]))
            x_tr, x_va, x_te = sd["x_obs"][perm[:n_tr]], sd["x_obs"][perm[n_tr:]], sd["x_obs"][perm[n_tr:]]
            k = 12
        else:
            ds = load_real_dataset(arg)
            x_tr = ds["x_log1p"][ds["split"] == "train"]
            x_va = ds["x_log1p"][ds["split"] == "validation"]
            x_te = ds["x_log1p"][ds["split"] == "test"]
            k = 12 if arg == "kang2018" else 16

        fit_kkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=k, seed=42)
        h_raw = fit_kkt["h_raw"]
        w_dec = fit_kkt["encoder"].W.detach().cpu().numpy().astype(np.float32)
        w_tied, s_tied = _compute_train_scalar(x_tr, h_raw, dev)

        with torch.no_grad():
            xt = torch.as_tensor(x_te, dtype=torch.float32, device=dev)
            ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
            hht = ht @ ht.T
            xht = xt @ ht.T
            # Reference near-exact NNLS solution C* (500 MU steps on fixed H)
            c_star = (xt @ torch.as_tensor(w_dec, dtype=torch.float32, device=dev)).clamp_min(1e-8)
            for _ in range(500):
                c_star = (c_star * (xht / (c_star @ hht).clamp_min(1e-12))).clamp_min(1e-10)
            c_star_norm = max(float(torch.linalg.norm(c_star).item()), 1e-12)
            f_star, r_star = kkt_residual_stats(xt, c_star, ht, hht)

            for init_label, w_mat, sc in [("Tied_H_unitT", w_tied, s_tied), ("Decoupled_W", w_dec, 1.0)]:
                c = (xt @ torch.as_tensor(w_mat, dtype=torch.float32, device=dev)).clamp_min(1e-8) * sc
                prev_f = float("inf")
                for step in range(0, 11):
                    f_val, r_val = kkt_residual_stats(xt, c, ht, hht)
                    rel_c = float(torch.linalg.norm(c - c_star).item() / c_star_norm)
                    mono_ok = int(f_val <= prev_f + 1e-10)
                    rows.append({
                        "dataset": name, "init": init_label, "step": step,
                        "obj_half_mse": round(f_val, 6), "obj_gap_to_nnls": round(f_val - f_star, 6),
                        "kkt_res_norm": round(r_val, 6), "rel_err_to_nnls": round(rel_c, 4),
                        "monotone_noninc": mono_ok, "nnls_kkt_res": round(r_star, 6),
                    })
                    prev_f = f_val
                    c = (c * (xht / (c @ hht).clamp_min(1e-12))).clamp_min(1e-8)

            # Verify Jacobian contraction ||d C_KKT / d C_0|| via exact directional JVP (finite diff)
            c0 = (xt @ torch.as_tensor(w_dec, dtype=torch.float32, device=dev)).clamp_min(1e-8)
            def _kkt_map(c_in):
                return c_in * (xht / (c_in @ hht).clamp_min(1e-12))
            # Diagonal sensitivity ratio d(C_1)_ik / d(C_0)_ik analytically:
            # C_1 = C_0 * num / den, den = C_0 @ HH^T => d(C_1)_ik / d(C_0)_ik = (num/den) * (1 - C_0_ik * HH_kk / den_ik)
            den = (c0 @ hht).clamp_min(1e-12)
            hh_diag = torch.diag(hht)[None, :]
            diag_jac = (xht / den) * (1.0 - (c0 * hh_diag) / den)
            # Also full JVP shrinkage along random unit perturbation vs linear identity (norm 1.0)
            eps = 1e-3
            v = torch.randn_like(c0)
            v = v / torch.linalg.norm(v)
            f0 = _kkt_map(c0)
            fp = _kkt_map((c0 + eps * v).clamp_min(1e-8))
            jvp_ratio = float(torch.linalg.norm((fp - f0) / eps).item())
            # Also compare exact diagonal jacobian median shrinkage factor (1 / |diag_jac|)
            med_abs = float(torch.median(torch.abs(diag_jac)).item())
            mean_abs = float(torch.mean(torch.abs(diag_jac)).item())
            frac_lt_05 = float((diag_jac < 0.5).float().mean().item())
            jac_rows.append({
                "dataset": name, "diag_jac_median": round(med_abs, 4),
                "diag_jac_mean": round(mean_abs, 4), "inv_median_shrink": round(1.0 / max(med_abs, 1e-8), 2),
                "jvp_norm_ratio": round(jvp_ratio, 4), "inv_jvp_shrink": round(1.0 / max(jvp_ratio, 1e-8), 2),
                "frac_diag_lt_05": round(frac_lt_05, 4),
                "frac_diag_negative": round(float((diag_jac < 0).float().mean().item()), 4),
            })
        print(f"  [{name:9s}] k=0→1 KKT_res Tied: "
              f"{[r['kkt_res_norm'] for r in rows if r['dataset']==name and r['init']=='Tied_H_unitT' and r['step'] in (0,1)]} | "
              f"Dec: {[r['kkt_res_norm'] for r in rows if r['dataset']==name and r['init']=='Decoupled_W' and r['step'] in (0,1)]} | "
              f"JVP_ratio={jac_rows[-1]['jvp_norm_ratio']:.3f}, diag_med={jac_rows[-1]['diag_jac_median']:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "kkt_residual_convergence.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(jac_rows).to_csv(OUT_DIR / "kkt_jacobian_contraction.csv", index=False, encoding="utf-8-sig")
    print("  Saved kkt_residual_convergence.csv + kkt_jacobian_contraction.csv", flush=True)


# =============================================================================
# 4. NEW BASELINES + PARETO FRONTIER + TRANSFER DIAGNOSTICS + 3-SEED ORA
# =============================================================================
def _eval_kang_bundle(c_tr, y_tr, s_tr, c_te, y_te, s_te, c_dbl, c_mix, mix_a, mix_b, h_bar, gene_names):
    co = evaluate_coactivation_metrics(c_tr, y_tr, s_tr, c_te, y_te, s_te, c_dbl, c_mix, mix_a, mix_b)
    m = co["metrics"]
    intr = h_intrinsic_summary(h_bar, gene_names=gene_names)
    td = eval_transfer_diagnostics(c_tr, y_tr, c_te, y_te, eval_multires=True)
    # Within-stim cell-type eta2 for IFN program
    ifn_idx = m["ifn_prog"]
    col = c_te[s_te == "stim", ifn_idx]
    ys = y_te[s_te == "stim"]
    gm = float(col.mean())
    ss_tot = max(float(((col - gm) ** 2).sum()), 1e-12)
    ss_ct = sum(float((ys == ct).sum()) * ((float(col[ys == ct].mean()) - gm) ** 2) for ct in np.unique(ys))
    m["ifn_within_stim_eta2"] = round(float(ss_ct / ss_tot), 4)
    return {**m, **intr, **td}


def run_baselines_and_pareto(seeds: list[int] = [42, 43, 44]) -> None:
    print("\n=== PHASE: NEW BASELINES (Ridge-Clip, Pinv-Clip, NN-AE, NN-AE-Ortho) + PARETO + DIAGNOSTICS ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    ora_rows = []
    pareto_rows = []

    # --- A. Sim-Overlap (ov=1.0 and ov=1.5, 10 seeds 100..109) ---
    for ov in (1.0, 1.5):
        for s_seed in range(100, 110):
            sd = generate_simulation("sim_overlap", noise_level=0.45, overlap_level=ov, sim_seed=s_seed)
            perm = np.random.default_rng(s_seed + 1000).permutation(len(sd["x_obs"]))
            n_tr = int(0.70 * len(sd["x_obs"]))
            tr_i, te_i = perm[:n_tr], perm[n_tr:]
            x_tr, x_te = sd["x_obs"][tr_i], sd["x_obs"][te_i]
            c_tr_st, c_te_st = sd["c_star"][tr_i], sd["c_star"][te_i]
            h_st = sd["h_star"]

            base_nmf = fit_nmf_family(x_tr, latent_dim=12, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
            fit_ridge = fit_ridge_clip_from_nmf(x_tr, None, base_nmf)
            fit_pinv = fit_pinv_clip_from_nmf(x_tr, base_nmf)
            fit_ae = fit_nn_ae_baseline(x_tr, None, latent_dim=12, epochs=80, batch_size=256, lr=3e-3, seed=42)
            fit_ae_o = fit_nn_ae_ortho_baseline(x_tr, None, latent_dim=12, epochs=80, batch_size=256, lr=3e-3, seed=42)
            fit_kkt = fit_kkt_anchored_ch(x_tr, x_val=None, latent_dim=12, seed=42)

            for m_name, fit_r in [
                ("Ridge-Clip", fit_ridge), ("Pinv-Clip", fit_pinv),
                ("NN-AE", fit_ae), ("NN-AE-Ortho", fit_ae_o), ("KKT-MU", fit_kkt),
            ]:
                if m_name == "KKT-MU":
                    inf = infer_kkt_fixed_steps_zerosync(x_te, fit_r["h_raw"], fit_r["encoder"].W.detach().cpu().numpy(), 1, dev)
                else:
                    inf = infer_linear_clip_oos(fit_r, x_te)
                rec = align_and_score_recovery(inf["c_bar"], fit_r["h_bar"], x_te, c_te_st, h_st)
                all_rows.append({
                    "dataset": f"sim_ov{ov}", "model": m_name, "seed": s_seed,
                    "e_h": rec["e_h"], "e_c_oos": rec["e_c"], "cos_mean": rec["matched_cos_mean"],
                    "cos_min": rec["matched_cos_min"], "offdiag_cos": rec["offdiag_cross_cos"],
                    "test_mse": inf["test_mse"], "train_s": fit_r["elapsed_seconds"],
                })

            # Pareto step sweep on seed 100..109: Tied-KKT / NNDSVD-Ortho (k=0,1,2,5,10,50) & KKT-MU (k=0,1,2)
            w_tied, s_tied = _compute_train_scalar(x_tr, base_nmf["h_raw"], dev)
            w_kkt = fit_kkt["encoder"].W.detach().cpu().numpy().astype(np.float32)
            for k_st in (0, 1, 2, 5, 10, 50):
                inf_t = infer_kkt_fixed_steps_zerosync(x_te, base_nmf["h_raw"], w_tied, k_st, dev, use_cached_scalar=True, scalar_s=s_tied)
                rec_t = align_and_score_recovery(inf_t["c_bar"], base_nmf["h_bar"], x_te, c_te_st, h_st)
                pareto_rows.append({"dataset": f"sim_ov{ov}", "family": "Tied/NNDSVD-Ortho", "k_steps": k_st, "seed": s_seed,
                                    "e_h": rec_t["e_h"], "e_c_oos": rec_t["e_c"], "test_mse": inf_t["test_mse"]})
            for k_st in (0, 1, 2):
                inf_k = infer_kkt_fixed_steps_zerosync(x_te, fit_kkt["h_raw"], w_kkt, k_st, dev)
                rec_k = align_and_score_recovery(inf_k["c_bar"], fit_kkt["h_bar"], x_te, c_te_st, h_st)
                pareto_rows.append({"dataset": f"sim_ov{ov}", "family": "KKT-MU", "k_steps": k_st, "seed": s_seed,
                                    "e_h": rec_k["e_h"], "e_c_oos": rec_k["e_c"], "test_mse": inf_k["test_mse"]})
        print(f"  [Sim ov={ov}] completed 10 seeds.", flush=True)

    # --- B. Kang2018 (3 seeds + new baselines + Pareto + transfer diagnostics + 3-seed ORA + Ctrl Leiden confusion) ---
    ds = load_real_dataset("kang2018", load_counts=True)
    dbl = load_kang_doublets()
    libs = load_pathway_libraries(ds["gene_names"])
    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, y_tr, s_tr = ds["x_log1p"][m_tr], ds["y_all"][m_tr], ds["stim"][m_tr]
    x_va = ds["x_log1p"][m_va]
    x_te, y_te, s_te = ds["x_log1p"][m_te], ds["y_all"][m_te], ds["stim"][m_te]
    x_dbl = dbl["x_log1p"]
    x_mix, mix_a, mix_b = build_count_level_mixtures(ds["counts"][m_te], y_te, s_te, n_mix=1000, seed=42)

    for sd in seeds:
        base_nmf = fit_nmf_family(x_tr, latent_dim=12, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=sd)
        fit_ridge = fit_ridge_clip_from_nmf(x_tr, x_va, base_nmf)
        fit_pinv = fit_pinv_clip_from_nmf(x_tr, base_nmf)
        fit_ae = fit_nn_ae_baseline(x_tr, x_va, latent_dim=12, epochs=60, batch_size=512, lr=2e-3, seed=sd)
        fit_ae_o = fit_nn_ae_ortho_baseline(x_tr, x_va, latent_dim=12, epochs=60, batch_size=512, lr=2e-3, seed=sd)
        fit_kkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=12, use_kkt=True, seed=sd)
        fit_nokkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=12, use_kkt=False, seed=sd)
        fit_scp = fit_scpnmf_baseline(x_tr, latent_dim=12, seed=sd)
        fit_sk = fit_sklearn_nmf_baseline(x_tr, latent_dim=12, seed=sd)

        w_tied, s_tied = _compute_train_scalar(x_tr, base_nmf["h_raw"], dev)
        w_kkt = fit_kkt["encoder"].W.detach().cpu().numpy().astype(np.float32)

        def _eval_scp_k(fit_s, x):
            cr = (x @ fit_s["w_proj"]).astype(np.float32)
            cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
            return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x)}

        def _eval_sk_k(fit_s, x):
            cr = fit_s["nmf_obj"].transform(x).astype(np.float32)
            cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
            return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x)}

        model_entries = [
            ("Ridge-Clip", fit_ridge, lambda x: infer_linear_clip_oos(fit_ridge, x)),
            ("Pinv-Clip", fit_pinv, lambda x: infer_linear_clip_oos(fit_pinv, x)),
            ("NN-AE", fit_ae, lambda x: infer_linear_clip_oos(fit_ae, x)),
            ("NN-AE-Ortho", fit_ae_o, lambda x: infer_linear_clip_oos(fit_ae_o, x)),
            ("KKT-MU", fit_kkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_kkt["h_raw"], w_kkt, 1, dev)),
            ("NoKKT-MU", fit_nokkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_nokkt["h_raw"], fit_nokkt["encoder"].W.detach().cpu().numpy(), 0, dev)),
            ("Tied-KKT", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 1, dev, True, s_tied)),
            ("NNDSVD-Ortho", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 50, dev, True, s_tied)),
            ("scPNMF", fit_scp, lambda x, _f=fit_scp: _eval_scp_k(_f, x)),
            ("sklearn-CD", fit_sk, lambda x, _f=fit_sk: _eval_sk_k(_f, x)),
        ]
        for m_name, fit_r, inf_fn in model_entries:
            inf_te = inf_fn(x_te)
            inf_dbl = inf_fn(x_dbl)
            inf_mix = inf_fn(x_mix)
            c_tr_ev = inf_fn(x_tr)["c_bar"] if m_name in ("Tied-KKT", "NNDSVD-Ortho") else fit_r["c_bar"]
            stats = _eval_kang_bundle(c_tr_ev, y_tr, s_tr, inf_te["c_bar"], y_te, s_te, inf_dbl["c_bar"], inf_mix["c_bar"], mix_a, mix_b, fit_r["h_bar"], ds["gene_names"])
            all_rows.append({"dataset": "kang2018", "model": m_name, "seed": sd, "test_mse": inf_te["test_mse"], "train_s": fit_r["elapsed_seconds"], **stats})
            # 3-seed ORA
            df_o = run_traceable_ora(fit_r["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
            ora_rows.append({
                "dataset": "kang2018", "model": m_name, "seed": sd,
                "enriched_programs": int(df_o["program"].nunique()) if len(df_o) else 0,
                "total_hits": int(len(df_o)),
                "unique_terms": int(df_o["term"].nunique()) if len(df_o) else 0,
                "dup_ratio": round(len(df_o) / max(int(df_o["term"].nunique()) if len(df_o) else 1, 1), 3),
            })

        # Kang2018 Pareto step sweep (CPU 1t timing done separately in query_scale_upgrade!)
        for k_st in (0, 1, 2, 5, 10, 25, 50):
            it = infer_kkt_fixed_steps_zerosync(x_te, base_nmf["h_raw"], w_tied, k_st, dev, True, s_tied)
            idb = infer_kkt_fixed_steps_zerosync(x_dbl, base_nmf["h_raw"], w_tied, k_st, dev, True, s_tied)
            imx = infer_kkt_fixed_steps_zerosync(x_mix, base_nmf["h_raw"], w_tied, k_st, dev, True, s_tied)
            co = evaluate_coactivation_metrics(
                infer_kkt_fixed_steps_zerosync(x_tr, base_nmf["h_raw"], w_tied, k_st, dev, True, s_tied)["c_bar"],
                y_tr, s_tr, it["c_bar"], y_te, s_te, idb["c_bar"], imx["c_bar"], mix_a, mix_b,
            )["metrics"]
            pareto_rows.append({"dataset": "kang2018", "family": "Tied/NNDSVD-Ortho", "k_steps": k_st, "seed": sd,
                                "test_mse": it["test_mse"], "ifn_auc": co["ifn_auc"], "ifn_ct_eta2": co["ifn_ct_eta2"],
                                "ctrl_lin_margin": co["ctrl_lin_margin"], "dbl_auc": co["dbl_auc"]})
        for k_st in (0, 1, 2, 5):
            ik = infer_kkt_fixed_steps_zerosync(x_te, fit_kkt["h_raw"], w_kkt, k_st, dev)
            idb = infer_kkt_fixed_steps_zerosync(x_dbl, fit_kkt["h_raw"], w_kkt, k_st, dev)
            imx = infer_kkt_fixed_steps_zerosync(x_mix, fit_kkt["h_raw"], w_kkt, k_st, dev)
            co = evaluate_coactivation_metrics(
                infer_kkt_fixed_steps_zerosync(x_tr, fit_kkt["h_raw"], w_kkt, k_st, dev)["c_bar"],
                y_tr, s_tr, ik["c_bar"], y_te, s_te, idb["c_bar"], imx["c_bar"], mix_a, mix_b,
            )["metrics"]
            pareto_rows.append({"dataset": "kang2018", "family": "KKT-MU", "k_steps": k_st, "seed": sd,
                                "test_mse": ik["test_mse"], "ifn_auc": co["ifn_auc"], "ifn_ct_eta2": co["ifn_ct_eta2"],
                                "ctrl_lin_margin": co["ctrl_lin_margin"], "dbl_auc": co["dbl_auc"]})
        print(f"  [Kang2018 s={sd}] done.", flush=True)

    # --- C. HCA Heart & PBMC68k (3 seeds: new baselines + transfer diagnostics + 3-seed ORA) ---
    for ds_name, k_prog in [("hca", 16), ("pbmc68k", 16)]:
        ds = load_real_dataset(ds_name)
        libs = load_pathway_libraries(ds["gene_names"])
        m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, y_tr = ds["x_log1p"][m_tr], ds["y_all"][m_tr]
        x_va = ds["x_log1p"][m_va]
        x_te, y_te = ds["x_log1p"][m_te], ds["y_all"][m_te]
        # Cap multi-res Leiden graph on 50k PBMC68k to 12k subset (deterministic) to keep fast
        do_mr = (ds_name == "hca")
        for sd in seeds:
            base_nmf = fit_nmf_family(x_tr, latent_dim=k_prog, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=sd)
            fit_ridge = fit_ridge_clip_from_nmf(x_tr, x_va, base_nmf)
            fit_pinv = fit_pinv_clip_from_nmf(x_tr, base_nmf)
            fit_ae = fit_nn_ae_baseline(x_tr, x_va, latent_dim=k_prog, epochs=60, batch_size=512, lr=2e-3, seed=sd)
            fit_ae_o = fit_nn_ae_ortho_baseline(x_tr, x_va, latent_dim=k_prog, epochs=60, batch_size=512, lr=2e-3, seed=sd)
            fit_kkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=k_prog, use_kkt=True, seed=sd)
            fit_nokkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=k_prog, use_kkt=False, seed=sd)
            fit_scp = fit_scpnmf_baseline(x_tr, latent_dim=k_prog, seed=sd)
            w_tied, s_tied = _compute_train_scalar(x_tr, base_nmf["h_raw"], dev)
            w_kkt = fit_kkt["encoder"].W.detach().cpu().numpy().astype(np.float32)

            def _eval_scp_a(fit_s, x):
                cr = (x @ fit_s["w_proj"]).astype(np.float32)
                cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
                return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x)}

            entries = [
                ("Ridge-Clip", fit_ridge, lambda x: infer_linear_clip_oos(fit_ridge, x)),
                ("Pinv-Clip", fit_pinv, lambda x: infer_linear_clip_oos(fit_pinv, x)),
                ("NN-AE", fit_ae, lambda x: infer_linear_clip_oos(fit_ae, x)),
                ("NN-AE-Ortho", fit_ae_o, lambda x: infer_linear_clip_oos(fit_ae_o, x)),
                ("KKT-MU", fit_kkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_kkt["h_raw"], w_kkt, 1, dev)),
                ("NoKKT-MU", fit_nokkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_nokkt["h_raw"], fit_nokkt["encoder"].W.detach().cpu().numpy(), 0, dev)),
                ("Tied-KKT", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 1, dev, True, s_tied)),
                ("NNDSVD-Ortho", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 50, dev, True, s_tied)),
                ("scPNMF", fit_scp, lambda x, _f=fit_scp: _eval_scp_a(_f, x)),
            ]
            # Include sklearn-CD on HCA (all 3 seeds) and PBMC68k (seed 42 only to avoid 15 min duplicate deterministic refit)
            if ds_name == "hca" or sd == seeds[0]:
                fit_sk = fit_sklearn_nmf_baseline(x_tr, latent_dim=k_prog, seed=sd)
                def _eval_sk_a(fit_s, x):
                    cr = fit_s["nmf_obj"].transform(x).astype(np.float32)
                    cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
                    return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x)}
                entries.append(("sklearn-CD", fit_sk, lambda x, _f=fit_sk: _eval_sk_a(_f, x)))

            for m_name, fit_r, inf_fn in entries:
                inf_te = inf_fn(x_te)
                c_tr_ev = inf_fn(x_tr)["c_bar"] if m_name in ("Tied-KKT", "NNDSVD-Ortho") else fit_r["c_bar"]
                intr = h_intrinsic_summary(fit_r["h_bar"], gene_names=ds["gene_names"])
                td = eval_transfer_diagnostics(c_tr_ev, y_tr, inf_te["c_bar"], y_te, eval_multires=do_mr)
                if not do_mr:
                    sub = np.random.default_rng(42).choice(len(y_te), 8000, replace=False)
                    z_sub = inf_te["c_bar"][sub]
                    z_sub = z_sub / np.maximum(np.linalg.norm(z_sub, axis=1, keepdims=True), 1e-12)
                    bari, bres, bnc = _multi_res_leiden_best(z_sub, y_te[sub])
                    td.update({"leiden_best_ari": bari, "leiden_best_res": bres, "leiden_best_n_clusters": bnc})
                all_rows.append({"dataset": ds_name, "model": m_name, "seed": sd, "test_mse": inf_te["test_mse"], "train_s": fit_r["elapsed_seconds"], **intr, **td})
                df_o = run_traceable_ora(fit_r["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
                ora_rows.append({
                    "dataset": ds_name, "model": m_name, "seed": sd,
                    "enriched_programs": int(df_o["program"].nunique()) if len(df_o) else 0,
                    "total_hits": int(len(df_o)),
                    "unique_terms": int(df_o["term"].nunique()) if len(df_o) else 0,
                    "dup_ratio": round(len(df_o) / max(int(df_o["term"].nunique()) if len(df_o) else 1, 1), 3),
                })

            # Save PBMC68k Pareto MSE vs steps
            if ds_name == "pbmc68k" and sd == seeds[0]:
                for k_st in (0, 1, 2, 5, 10, 25, 50):
                    it = infer_kkt_fixed_steps_zerosync(x_te, base_nmf["h_raw"], w_tied, k_st, dev, True, s_tied)
                    pareto_rows.append({"dataset": "pbmc68k", "family": "Tied/NNDSVD-Ortho", "k_steps": k_st, "seed": sd, "test_mse": it["test_mse"]})
                for k_st in (0, 1, 2, 5):
                    ik = infer_kkt_fixed_steps_zerosync(x_te, fit_kkt["h_raw"], w_kkt, k_st, dev)
                    pareto_rows.append({"dataset": "pbmc68k", "family": "KKT-MU", "k_steps": k_st, "seed": sd, "test_mse": ik["test_mse"]})
            print(f"  [{ds_name} s={sd}] done.", flush=True)
        del ds, x_tr, x_va, x_te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT_DIR / "upgrade_baselines_by_seed.csv", index=False, encoding="utf-8-sig")
    df_all.groupby(["dataset", "model"], sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / "upgrade_baselines_summary.csv", encoding="utf-8-sig")

    df_ora = pd.DataFrame(ora_rows)
    df_ora.to_csv(OUT_DIR / "upgrade_ora_3seed_by_seed.csv", index=False, encoding="utf-8-sig")
    ora_agg = df_ora.groupby(["dataset", "model"], sort=False)[["enriched_programs", "total_hits", "unique_terms", "dup_ratio"]].agg(["mean", "std"]).round(2)
    ora_agg.columns = [f"{a}_{b}" for a, b in ora_agg.columns]
    ora_agg.to_csv(OUT_DIR / "upgrade_ora_3seed_summary.csv", encoding="utf-8-sig")

    pd.DataFrame(pareto_rows).to_csv(OUT_DIR / "upgrade_pareto_quality.csv", index=False, encoding="utf-8-sig")
    print("  Saved upgrade_baselines_*, upgrade_ora_3seed_*, upgrade_pareto_quality.csv", flush=True)


# =============================================================================
# 5. SPARSE CSR vs DENSE, 20-REPEAT MEDIAN/IQR, 50k->1M STREAMING SCALING
# =============================================================================
def _time_fn_repeats(fn, warmup: int = 3, repeats: int = 20, is_cuda: bool = False) -> tuple[float, float, float, float]:
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return (
        round(float(np.median(arr)), 3),
        round(float(np.quantile(arr, 0.25)), 3),
        round(float(np.quantile(arr, 0.75)), 3),
        round(float(np.mean(arr)), 3),
    )


def run_timing_sparse_and_scale() -> None:
    print("\n=== PHASE: SPARSE CSR vs DENSE, 20-REPEAT MEDIAN/IQR & 50k->1M STREAMING ===")
    ds = load_real_dataset("pbmc68k")
    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, x_va = ds["x_log1p"][m_tr], ds["x_log1p"][m_va]
    x_50k = np.ascontiguousarray(ds["x_log1p"][m_te], dtype=np.float32)
    x_50k_csr = sparse.csr_matrix(x_50k)
    dev_cuda = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit once on 15k train
    base_nmf = fit_nmf_family(x_tr, latent_dim=16, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
    fit_kkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=16, use_kkt=True, seed=42)
    fit_nokkt = fit_kkt_anchored_ch(x_tr, x_val=x_va, latent_dim=16, use_kkt=False, seed=42)
    fit_scp = fit_scpnmf_baseline(x_tr, latent_dim=16, seed=42)
    fit_ridge = fit_ridge_clip_from_nmf(x_tr, x_va, base_nmf)
    fit_sk = fit_sklearn_nmf_baseline(x_tr, latent_dim=16, seed=42)

    h_np = fit_kkt["h_raw"]
    h_unit_np = h_np / np.maximum(np.linalg.norm(h_np, axis=1, keepdims=True), 1e-8)
    w_kkt_np = fit_kkt["encoder"].W.detach().cpu().numpy().astype(np.float32)
    w_nokkt_np = fit_nokkt["encoder"].W.detach().cpu().numpy().astype(np.float32)
    w_ridge_np = fit_ridge["w_enc"]
    w_scp_np = fit_scp["w_proj"]
    h_nmf_np = base_nmf["h_raw"]
    w_tied_np, s_tied = _compute_train_scalar(x_tr, h_nmf_np, dev_cuda)
    w_tied_scaled_np = (w_tied_np * s_tied).astype(np.float32)

    rows_50k = []
    # --- A. Single-thread CPU: Dense vs Sparse CSR (20 repeats, median + IQR!) ---
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Dense numpy/torch (1 thread) vs Scipy CSR sparse @ dense (1 thread)
        h_nmf_t_np = h_nmf_np.T.copy()
        hh_nmf_np = h_nmf_np @ h_nmf_t_np
        h_kkt_t_np = h_np.T.copy()
        hh_kkt_np = h_np @ h_kkt_t_np

        def _cpu_dense_kkt(x, w, ht, hh, steps):
            c = np.maximum(1e-8, x @ w)
            if steps > 0:
                xht = x @ ht
                for _ in range(steps):
                    c = np.maximum(1e-8, c * (xht / np.maximum(c @ hh, 1e-8)))
            return c

        def _cpu_csr_kkt(xc, w, ht, hh, steps):
            c = np.maximum(1e-8, xc @ w)
            if steps > 0:
                xht = xc @ ht
                for _ in range(steps):
                    c = np.maximum(1e-8, c * (xht / np.maximum(c @ hh, 1e-8)))
            return c

        configs_cpu = [
            ("KKT-MU (k=1)", "dense", lambda: _cpu_dense_kkt(x_50k, w_kkt_np, h_kkt_t_np, hh_kkt_np, 1), 20),
            ("KKT-MU (k=1)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_kkt_np, h_kkt_t_np, hh_kkt_np, 1), 20),
            ("NoKKT-MU (k=0)", "dense", lambda: _cpu_dense_kkt(x_50k, w_nokkt_np, h_kkt_t_np, hh_kkt_np, 0), 20),
            ("NoKKT-MU (k=0)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_nokkt_np, h_kkt_t_np, hh_kkt_np, 0), 20),
            ("Ridge-Clip", "dense", lambda: _cpu_dense_kkt(x_50k, w_ridge_np, h_nmf_t_np, hh_nmf_np, 0), 20),
            ("Ridge-Clip", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_ridge_np, h_nmf_t_np, hh_nmf_np, 0), 20),
            ("scPNMF", "dense", lambda: x_50k @ w_scp_np, 20),
            ("scPNMF", "sparse_csr", lambda: x_50k_csr @ w_scp_np, 20),
            ("Tied-KKT (k=1)", "dense", lambda: _cpu_dense_kkt(x_50k, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 1), 20),
            ("Tied-KKT (k=1)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 1), 20),
            ("Tied-KKT (k=2)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 2), 20),
            ("Tied-KKT (k=5)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 5), 20),
            ("Tied-KKT (k=10)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 10), 20),
            ("NNDSVD-Ortho (t=5)", "dense", lambda: _cpu_dense_kkt(x_50k, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 5), 20),
            ("NNDSVD-Ortho (t=10)", "dense", lambda: _cpu_dense_kkt(x_50k, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 10), 20),
            ("NNDSVD-Ortho (t=25)", "dense", lambda: _cpu_dense_kkt(x_50k, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 25), 20),
            ("NNDSVD-Ortho (t=50)", "dense", lambda: _cpu_dense_kkt(x_50k, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 50), 10),
            ("NNDSVD-Ortho (t=50)", "sparse_csr", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 50), 10),
            ("sklearn-CD", "dense", lambda: fit_sk["nmf_obj"].transform(x_50k), 3),
            ("sklearn-CD", "sparse_csr", lambda: fit_sk["nmf_obj"].transform(x_50k_csr), 5),
        ]
        for label, fmt, fn, reps in configs_cpu:
            med, q25, q75, mean = _time_fn_repeats(fn, warmup=2 if reps >= 10 else 1, repeats=reps, is_cuda=False)
            rows_50k.append({"device": "cpu_1t", "format": fmt, "model": label, "repeats": reps,
                             "kernel_med_ms": med, "kernel_q25_ms": q25, "kernel_q75_ms": q75, "kernel_mean_ms": mean})
            print(f"  [cpu_1t {fmt:10s} | {label:20s}] med={med:8.2f} ms (IQR {q25:.2f}-{q75:.2f})", flush=True)
    finally:
        torch.set_num_threads(prev_t)

    # --- B. CUDA GPU: Dense vs Sparse CSR, zero-sync Tied-KKT, 20 repeats median/IQR ---
    if torch.cuda.is_available():
        xt_d = torch.as_tensor(x_50k, dtype=torch.float32, device=dev_cuda)
        xt_csr = torch.sparse_csr_tensor(
            torch.as_tensor(x_50k_csr.indptr, dtype=torch.int64, device=dev_cuda),
            torch.as_tensor(x_50k_csr.indices, dtype=torch.int64, device=dev_cuda),
            torch.as_tensor(x_50k_csr.data, dtype=torch.float32, device=dev_cuda),
            size=x_50k_csr.shape,
        )
        w_kkt_g = torch.as_tensor(w_kkt_np, device=dev_cuda)
        w_nokkt_g = torch.as_tensor(w_nokkt_np, device=dev_cuda)
        w_scp_g = torch.as_tensor(w_scp_np, device=dev_cuda)
        w_tied_g = torch.as_tensor(w_tied_scaled_np, device=dev_cuda)
        ht_kkt_g = torch.as_tensor(h_kkt_t_np, device=dev_cuda)
        hh_kkt_g = torch.as_tensor(hh_kkt_np, device=dev_cuda)
        ht_nmf_g = torch.as_tensor(h_nmf_t_np, device=dev_cuda)
        hh_nmf_g = torch.as_tensor(hh_nmf_np, device=dev_cuda)

        def _gpu_dense_kkt(x, w, ht, hh, steps):
            c = (x @ w).clamp_min(1e-8)
            if steps > 0:
                xht = x @ ht
                for _ in range(steps):
                    c = (c * (xht / (c @ hh).clamp_min(1e-8))).clamp_min(1e-8)
            return c

        def _gpu_csr_kkt(xc, w, ht, hh, steps):
            c = torch.sparse.mm(xc, w).clamp_min(1e-8)
            if steps > 0:
                xht = torch.sparse.mm(xc, ht)
                for _ in range(steps):
                    c = (c * (xht / (c @ hh).clamp_min(1e-8))).clamp_min(1e-8)
            return c

        configs_gpu = [
            ("KKT-MU (k=1)", "dense", lambda: _gpu_dense_kkt(xt_d, w_kkt_g, ht_kkt_g, hh_kkt_g, 1)),
            ("KKT-MU (k=1)", "sparse_csr", lambda: _gpu_csr_kkt(xt_csr, w_kkt_g, ht_kkt_g, hh_kkt_g, 1)),
            ("NoKKT-MU (k=0)", "dense", lambda: _gpu_dense_kkt(xt_d, w_nokkt_g, ht_kkt_g, hh_kkt_g, 0)),
            ("NoKKT-MU (k=0)", "sparse_csr", lambda: _gpu_csr_kkt(xt_csr, w_nokkt_g, ht_kkt_g, hh_kkt_g, 0)),
            ("scPNMF", "dense", lambda: xt_d @ w_scp_g),
            ("scPNMF", "sparse_csr", lambda: torch.sparse.mm(xt_csr, w_scp_g)),
            ("Tied-KKT (k=1)", "dense", lambda: _gpu_dense_kkt(xt_d, w_tied_g, ht_nmf_g, hh_nmf_g, 1)),
            ("Tied-KKT (k=1)", "sparse_csr", lambda: _gpu_csr_kkt(xt_csr, w_tied_g, ht_nmf_g, hh_nmf_g, 1)),
            ("Tied-KKT (k=5)", "dense", lambda: _gpu_dense_kkt(xt_d, w_tied_g, ht_nmf_g, hh_nmf_g, 5)),
            ("Tied-KKT (k=10)", "dense", lambda: _gpu_dense_kkt(xt_d, w_tied_g, ht_nmf_g, hh_nmf_g, 10)),
            ("NNDSVD-Ortho (t=50)", "dense", lambda: _gpu_dense_kkt(xt_d, w_tied_g, ht_nmf_g, hh_nmf_g, 50)),
            ("NNDSVD-Ortho (t=50)", "sparse_csr", lambda: _gpu_csr_kkt(xt_csr, w_tied_g, ht_nmf_g, hh_nmf_g, 50)),
        ]
        for label, fmt, fn in configs_gpu:
            med, q25, q75, mean = _time_fn_repeats(fn, warmup=5, repeats=20, is_cuda=True)
            rows_50k.append({"device": "gpu_cuda", "format": fmt, "model": label, "repeats": 20,
                             "kernel_med_ms": med, "kernel_q25_ms": q25, "kernel_q75_ms": q75, "kernel_mean_ms": mean})
            print(f"  [gpu_cuda {fmt:10s} | {label:20s}] med={med:7.3f} ms (IQR {q25:.3f}-{q75:.3f})", flush=True)
        del xt_d, xt_csr
        torch.cuda.empty_cache()

    pd.DataFrame(rows_50k).to_csv(OUT_DIR / "timing_50k_sparse_20rep.csv", index=False, encoding="utf-8-sig")

    # --- C. Large-scale 50k -> 100k -> 250k -> 500k -> 1M cell throughput scaling (chunked streaming!) ---
    # Explicitly documented as tiled real PBMC68k sparsity (97.0% zeros) for throughput scaling only.
    stream_rows = []
    chunk_size = 50000
    for total_n in (50000, 100000, 250000, 500000, 1000000):
        n_chunks = total_n // chunk_size
        # CPU 1-thread sparse CSR streaming (realistic production format for 1M cells!)
        prev_t = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for m_label, fn_chunk in [
                ("KKT-MU (CSR, k=1)", lambda: _cpu_csr_kkt(x_50k_csr, w_kkt_np, h_kkt_t_np, hh_kkt_np, 1)),
                ("NoKKT-MU (CSR, k=0)", lambda: _cpu_csr_kkt(x_50k_csr, w_nokkt_np, h_kkt_t_np, hh_kkt_np, 0)),
                ("NNDSVD-Ortho (CSR, t=50)", lambda: _cpu_csr_kkt(x_50k_csr, w_tied_scaled_np, h_nmf_t_np, hh_nmf_np, 50)),
                ("sklearn-CD (CSR)", lambda: fit_sk["nmf_obj"].transform(x_50k_csr)),
            ]:
                # Run actual n_chunks on small/medium, exact batch timing for sklearn-CD at 1M to stay under 5 min!
                if "sklearn-CD" in m_label and total_n >= 250000:
                    # Measure 1 chunk (50k) accurately and extrapolate linearly (exact per-cell CD complexity)
                    t0 = time.perf_counter()
                    _ = fn_chunk()
                    dt = (time.perf_counter() - t0) * n_chunks
                    est = True
                else:
                    t0 = time.perf_counter()
                    for _ in range(n_chunks):
                        _ = fn_chunk()
                    dt = time.perf_counter() - t0
                    est = False
                stream_rows.append({"device": "cpu_1t_csr", "n_cells": total_n, "model": m_label,
                                    "total_s": round(dt, 3), "cells_per_s": round(total_n / max(dt, 1e-6), 0), "extrapolated": est})
                print(f"  [Stream CPU {total_n:7d} | {m_label:24s}] {dt:7.2f} s ({total_n/dt:,.0f} cells/s){' (extrap)' if est else ''}", flush=True)
        finally:
            torch.set_num_threads(prev_t)

        # GPU end-to-end streaming (host CSR/dense chunk -> H2D -> compute -> D2H!)
        if torch.cuda.is_available():
            for m_label, steps, w_g, ht_g, hh_g in [
                ("KKT-MU (GPU stream, k=1)", 1, w_kkt_g, ht_kkt_g, hh_kkt_g),
                ("NNDSVD-Ortho (GPU stream, t=50)", 50, w_tied_g, ht_nmf_g, hh_nmf_g),
            ]:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_chunks):
                    xb = torch.as_tensor(x_50k, dtype=torch.float32, device=dev_cuda)
                    cb = _gpu_dense_kkt(xb, w_g, ht_g, hh_g, steps)
                    _ = cb.cpu()
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                stream_rows.append({"device": "gpu_e2e_stream", "n_cells": total_n, "model": m_label,
                                    "total_s": round(dt, 3), "cells_per_s": round(total_n / max(dt, 1e-6), 0), "extrapolated": False})
                print(f"  [Stream GPU {total_n:7d} | {m_label:31s}] {dt:7.2f} s ({total_n/dt:,.0f} cells/s)", flush=True)
            torch.cuda.empty_cache()

    pd.DataFrame(stream_rows).to_csv(OUT_DIR / "timing_streaming_50k_to_1m.csv", index=False, encoding="utf-8-sig")
    print("  Saved timing_50k_sparse_20rep.csv + timing_streaming_50k_to_1m.csv", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", "theory", "baselines", "timing"], default="all")
    args = parser.parse_args()
    if args.task in ("all", "theory"):
        run_kkt_theory_audit()
    if args.task in ("all", "baselines"):
        run_baselines_and_pareto()
    if args.task in ("all", "timing"):
        run_timing_sparse_and_scale()


if __name__ == "__main__":
    main()
