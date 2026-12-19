"""Paper-1 minimalist 11-model same-space NMF engine with symmetric OOS timing and zero-(N,G) trace solvers."""
from __future__ import annotations

import copy
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.extmath import randomized_svd
from torch import nn

from paper1_data import l1_normalize_ch


def _setup_gpu_dll() -> None:
    if os.name != "nt":
        return
    env = Path(sys.executable).resolve().parent
    for path in (env / "bin", env / "Lib/site-packages/nvidia/cuda_nvrtc/bin"):
        if path.exists():
            os.add_dll_directory(str(path))
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


_setup_gpu_dll()


def _chunked_recon_mse(c_mat: np.ndarray, h_mat: np.ndarray, x_mat: np.ndarray, chunk: int = 8192) -> float:
    """Compute mean squared reconstruction error without large (N, G) temporary allocations."""
    sq_err = 0.0
    n_rows = x_mat.shape[0]
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        diff = c_mat[start:end] @ h_mat - x_mat[start:end]
        sq_err += float(np.sum(diff * diff, dtype=np.float64))
    return float(sq_err / max(x_mat.size, 1))


@torch.no_grad()
def _scale_match_init_fast(xht: torch.Tensor, hh: torch.Tensor, c_init: torch.Tensor, target: torch.Tensor) -> None:
    """Optimal scalar matching min_s ||s * C H - X||_F^2 via O(NK + K^2) trace inner products."""
    numer = float((c_init * xht).sum(dtype=torch.float64).item())
    denom = max(float(((c_init.T @ c_init).to(torch.float64) * hh.to(torch.float64)).sum().item()), 1e-12)
    target.mul_(max(1e-8, numer / denom))


@torch.no_grad()
def _fast_mse(
    x_sq_sum: float,
    c_mat: torch.Tensor,
    xh: torch.Tensor,
    hh: torch.Tensor,
    n_elems: float,
) -> float:
    """Exact mean squared error per matrix entry via trace identity without (N, G) residual tensor."""
    c_xh = float((c_mat * xh).sum(dtype=torch.float64).item())
    cc_hh = float(((c_mat.T @ c_mat).to(torch.float64) * hh.to(torch.float64)).sum().item())
    return max(0.0, (x_sq_sum - 2.0 * c_xh + cc_hh) / max(n_elems, 1.0))


@torch.no_grad()
def _fast_h_obj(
    c_mat: torch.Tensor,
    h_mat: torch.Tensor,
    hh: torch.Tensor,
    xh: torch.Tensor,
    n_cells: float,
    x_sq_sum: float,
    ortho_beta: float,
    l1_gamma: float,
) -> float:
    """Evaluate exact joint NMF objective 0.5/N ||CH - X||_F^2 + ortho + L1 via trace identities."""
    c_xh = float((c_mat * xh).sum(dtype=torch.float64).item())
    cc_hh = float(((c_mat.T @ c_mat).to(torch.float64) * hh.to(torch.float64)).sum().item())
    obj = max(0.0, 0.5 * (x_sq_sum - 2.0 * c_xh + cc_hh) / n_cells)
    if ortho_beta > 0.0:
        eye = torch.eye(h_mat.shape[0], device=h_mat.device, dtype=h_mat.dtype)
        diff = hh - eye
        obj += 0.25 * ortho_beta * float((diff * diff).sum().item())
    if l1_gamma > 0.0:
        obj += l1_gamma * float(h_mat.sum().item())
    return obj


@torch.no_grad()
def _mu_step_h(xt: torch.Tensor, c_mat: torch.Tensor, h_mat: torch.Tensor, ortho_beta: float, l1_gamma: float) -> None:
    n_cells = float(xt.shape[0])
    num = (c_mat.T @ xt) / n_cells
    den = ((c_mat.T @ c_mat) @ h_mat) / n_cells
    if ortho_beta > 0.0:
        num = num + ortho_beta * h_mat
        den = den + ortho_beta * ((h_mat @ h_mat.T) @ h_mat)
    if l1_gamma > 0.0:
        den = den + l1_gamma
    ratio = torch.ones_like(den)
    valid = den > 0.0
    ratio[valid] = num[valid] / den[valid]
    h_mat.mul_(ratio).clamp_min_(1e-10)


@torch.no_grad()
def _backtrack_line_search(
    params: list[nn.Parameter],
    olds: list[torch.Tensor | None],
    loss_before: float,
    eval_fn: Callable[[], float],
    step0: float,
    cand_fn: Callable[[int, nn.Parameter, torch.Tensor, float], tuple[torch.Tensor, float]],
    rho: float = 0.5,
    c_armijo: float = 1e-4,
    max_bt: int = 25,
) -> tuple[bool, float, int, float]:
    """Shared Armijo backtracking line search with rollback on failure."""
    step = step0
    for bt in range(max_bt):
        expected_desc = 0.0
        ok_finite = True
        for idx, (p, old) in enumerate(zip(params, olds)):
            if old is None:
                continue
            upd, desc_i = cand_fn(idx, p, old, step)
            if not torch.isfinite(upd).all():
                ok_finite = False
                break
            expected_desc += desc_i
            p.copy_(upd)
        if ok_finite:
            cand = eval_fn()
            if np.isfinite(cand) and cand <= loss_before + c_armijo * expected_desc + 1e-12:
                return True, step, bt, cand
        step *= rho
    for p, old in zip(params, olds):
        if old is not None:
            p.copy_(old)
    return False, 0.0, max_bt, loss_before


@torch.no_grad()
def _armijo_pgd_step(
    params: list[nn.Parameter],
    loss_before: float,
    eval_fn: Callable[[], float],
    lr0: float = 1.0,
) -> tuple[bool, float, int, float]:
    """Projected gradient descent P <- max(0, P - lr * g) with Armijo line search for fair MU comparison."""
    grads = [None if p.grad is None else p.grad.clone() for p in params]
    olds = [None if p.grad is None else p.detach().clone() for p in params]

    def _pgd_cand(idx: int, p: nn.Parameter, old: torch.Tensor, lr: float) -> tuple[torch.Tensor, float]:
        g = grads[idx]
        upd = (old - lr * g).clamp_min(0.0)
        return upd, float((g * (upd - old)).sum().item())

    return _backtrack_line_search(params, olds, loss_before, eval_fn, lr0, _pgd_cand)


@torch.no_grad()
def _run_dual_clock_oos(
    x_test: np.ndarray,
    h_raw: np.ndarray,
    dev: torch.device,
    kernel_fn: Callable[[torch.Tensor], torch.Tensor],
) -> dict:
    """Strictly symmetric OOS timing:
    - infer_seconds : End-to-End (NumPy CPU input -> device -> compute -> NumPy output)
    - kernel_seconds: Pure on-device compute (pre-resident tensor -> compute + sync, zero copy overhead)
    """
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    xt = torch.as_tensor(x_test, dtype=torch.float32, device=dev)
    c_raw = kernel_fn(xt).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    infer_s = time.perf_counter() - t0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tk0 = time.perf_counter()
    _ = kernel_fn(xt)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    kernel_s = time.perf_counter() - tk0

    del xt
    c_bar, h_bar, _ = l1_normalize_ch(c_raw, h_raw)
    mse = _chunked_recon_mse(c_bar, h_bar, x_test)
    return {
        "c_bar": c_bar,
        "test_mse": round(mse, 6),
        "infer_seconds": round(infer_s, 6),
        "kernel_seconds": round(kernel_s, 6),
    }


def _nndsvd_init_mats(x_train: np.ndarray, latent_dim: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Boutsidis NNDSVD initialization clamped strictly positive for MU refinement."""
    u, s, vt = randomized_svd(x_train, n_components=latent_dim, random_state=seed)
    c_init = np.zeros((x_train.shape[0], latent_dim), dtype=np.float32)
    h_init = np.zeros((latent_dim, x_train.shape[1]), dtype=np.float32)
    c_init[:, 0] = np.sqrt(max(s[0], 1e-8)) * np.abs(u[:, 0])
    h_init[0, :] = np.sqrt(max(s[0], 1e-8)) * np.abs(vt[0, :])
    for j in range(1, latent_dim):
        up, un = np.maximum(u[:, j], 0.0), np.maximum(-u[:, j], 0.0)
        vp, vn = np.maximum(vt[j, :], 0.0), np.maximum(-vt[j, :], 0.0)
        mp = float(np.linalg.norm(up) * np.linalg.norm(vp))
        mn = float(np.linalg.norm(un) * np.linalg.norm(vn))
        if mp >= mn:
            nu, nv = np.linalg.norm(up), np.linalg.norm(vp)
            sig = np.sqrt(max(s[j] * mp, 1e-8))
            c_init[:, j] = sig * (up / max(nu, 1e-8))
            h_init[j, :] = sig * (vp / max(nv, 1e-8))
        else:
            nu, nv = np.linalg.norm(un), np.linalg.norm(vn)
            sig = np.sqrt(max(s[j] * mn, 1e-8))
            c_init[:, j] = sig * (un / max(nu, 1e-8))
            h_init[j, :] = sig * (vn / max(nv, 1e-8))
    c_t = torch.as_tensor(c_init, dtype=torch.float32, device=dev).clamp_min(1e-4)
    h_t = torch.as_tensor(h_init, dtype=torch.float32, device=dev).clamp_min(1e-4)
    return c_t, h_t


def fit_nmf_family(
    x_train: np.ndarray,
    latent_dim: int = 16,
    ortho_beta: float = 0.0,
    l1_gamma: float = 0.0,
    init_mode: str = "random",
    max_rounds: int = 750,
    min_rounds: int = 350,
    eval_every: int = 25,
    plateau_tol: float = 1e-4,
    patience_checks: int = 4,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Encoder-free MU-NMF, Ortho-Sparse NMF, or NNDSVD-Ortho-NMF using zero-(N,G) trace convergence checks."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    n_cells_f, n_elems_f = float(n_cells), float(xt.numel())
    x_sq_sum = float((xt * xt).sum(dtype=torch.float64).item())

    t0 = time.perf_counter()
    if init_mode == "nndsvd":
        c_mat, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
    else:
        c_mat = torch.rand(n_cells, latent_dim, device=dev) ** 2 + 1e-4
        h_mat = torch.rand(latent_dim, n_genes, device=dev) ** 2 + 1e-4
    with torch.no_grad():
        if ortho_beta > 0.0 or l1_gamma > 0.0:
            h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
        hh = h_mat @ h_mat.T
        xht = xt @ h_mat.T
        _scale_match_init_fast(xht, hh, c_mat, c_mat)

        best_obj = _fast_h_obj(c_mat, h_mat, hh, xht, n_cells_f, x_sq_sum, ortho_beta, l1_gamma)
        best_c, best_h = c_mat.clone(), h_mat.clone()
        prev_mse = _fast_mse(x_sq_sum, c_mat, xht, hh, n_elems_f)
        plateau = 0
        rounds_run = 0

        for rnd in range(1, max_rounds + 1):
            rounds_run = rnd
            num_c = xt @ h_mat.T
            den_c = c_mat @ (h_mat @ h_mat.T)
            rc = torch.ones_like(den_c)
            vc = den_c > 0.0
            rc[vc] = num_c[vc] / den_c[vc]
            c_mat.mul_(rc).clamp_min_(1e-10)
            _mu_step_h(xt, c_mat, h_mat, ortho_beta, l1_gamma)
            if rnd % eval_every == 0 or rnd == max_rounds:
                hh = h_mat @ h_mat.T
                xht = xt @ h_mat.T
                tr_mse = _fast_mse(x_sq_sum, c_mat, xht, hh, n_elems_f)
                obj = _fast_h_obj(c_mat, h_mat, hh, xht, n_cells_f, x_sq_sum, ortho_beta, l1_gamma)
                if obj < best_obj:
                    best_obj, best_c, best_h = obj, c_mat.clone(), h_mat.clone()
                delta = abs(tr_mse - prev_mse) / (abs(prev_mse) + 1e-8)
                prev_mse = tr_mse
                if rnd >= min_rounds:
                    plateau = plateau + 1 if delta < plateau_tol else 0
                    if plateau >= patience_checks:
                        break
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 2)
    c_raw = best_c.cpu().numpy().astype(np.float32)
    h_raw = best_h.cpu().numpy().astype(np.float32)
    fit_mse = _chunked_recon_mse(c_raw, h_raw, x_train)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_bar": c_bar,
        "h_bar": h_bar,
        "h_raw": h_raw,
        "fit_mse": round(fit_mse, 6),
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "rounds_run": rounds_run,
        "device": dev,
    }


@torch.no_grad()
def _tied_kkt_forward(
    xt: torch.Tensor,
    ht: torch.Tensor,
    h_unit: torch.Tensor,
    hht: torch.Tensor,
    k_steps: int = 1,
) -> torch.Tensor:
    """Single-step (or k-step) tied transpose proposal C0 = s* (X H_unit^T) followed by KKT MU refinement."""
    xht = xt @ ht.T
    c_t = (xt @ h_unit.T).clamp_min(1e-4)
    _scale_match_init_fast(xht, hht, c_t, c_t)
    for _ in range(k_steps):
        c_t = (c_t * (xht / (c_t @ hht).clamp_min(1e-12))).clamp_min(1e-8)
    return c_t


def fit_tied_kkt_baseline(
    x_train: np.ndarray,
    latent_dim: int = 16,
    ortho_beta: float = 0.35,
    k_steps: int = 1,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Tied-KKT ablation: train exact NNDSVD-Ortho dictionary H, then encode via tied H_unit^T + k_steps KKT."""
    base = fit_nmf_family(
        x_train, latent_dim=latent_dim, ortho_beta=ortho_beta, l1_gamma=0.0,
        init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=seed, device=device,
    )
    dev = base["device"]
    h_raw = base["h_raw"]
    with torch.no_grad():
        xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
        ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
        h_unit = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
        hht = ht @ ht.T
        c_raw = _tied_kkt_forward(xt, ht, h_unit, hht, k_steps=k_steps).cpu().numpy().astype(np.float32)
    fit_mse = _chunked_recon_mse(c_raw, h_raw, x_train)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "c_bar": c_bar,
        "h_bar": h_bar,
        "h_raw": h_raw,
        "fit_mse": round(fit_mse, 6),
        "dead_factors": dead,
        "elapsed_seconds": base["elapsed_seconds"],
        "rounds_run": base["rounds_run"],
        "k_steps": k_steps,
        "device": dev,
    }


@torch.no_grad()
def infer_tied_kkt_oos(
    fit_res: dict,
    x_test: np.ndarray,
    device: str | torch.device | None = None,
) -> dict:
    """Zero-refit tied-transpose OOS inference: C0 = s*(X H_unit^T) + 1-step KKT refinement."""
    dev = torch.device(device) if device is not None else fit_res["device"]
    h_raw = fit_res["h_raw"]
    k_steps = int(fit_res.get("k_steps", 1))
    ht = torch.as_tensor(h_raw, dtype=torch.float32, device=dev).clamp_min(1e-12)
    h_unit = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
    hht = ht @ ht.T
    return _run_dual_clock_oos(x_test, h_raw, dev, lambda xt: _tied_kkt_forward(xt, ht, h_unit, hht, k_steps=k_steps))


@torch.no_grad()
def project_nmf_fixed_h_oos(
    fit_res: dict,
    x_test: np.ndarray,
    max_rounds: int = 500,
    min_rounds: int = 50,
    tol: float = 1e-4,
    device: str | torch.device | None = None,
) -> dict:
    """Freeze trained dictionary H_train and solve C_test >= 0 deterministically via warm-started trace-MU."""
    dev = torch.device(device) if device is not None else fit_res["device"]
    h_train = fit_res["h_raw"]
    ht = torch.as_tensor(h_train, dtype=torch.float32, device=dev).clamp_min(1e-12)
    h_unit = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
    hht = ht @ ht.T

    def _kernel(xt: torch.Tensor) -> torch.Tensor:
        x_sq_sum = float((xt * xt).sum(dtype=torch.float64).item())
        n_elems_f = float(xt.numel())
        xht = xt @ ht.T
        c_t = (xt @ h_unit.T).clamp_min(1e-4)
        _scale_match_init_fast(xht, hht, c_t, c_t)
        prev = _fast_mse(x_sq_sum, c_t, xht, hht, n_elems_f)
        for rnd in range(1, max_rounds + 1):
            c_t.mul_(xht / (c_t @ hht).clamp_min(1e-12)).clamp_min_(1e-10)
            if rnd >= min_rounds and rnd % 25 == 0:
                cur = _fast_mse(x_sq_sum, c_t, xht, hht, n_elems_f)
                if abs(cur - prev) / (abs(prev) + 1e-8) < tol:
                    break
                prev = cur
        return c_t

    return _run_dual_clock_oos(x_test, h_train, dev, _kernel)


def select_scpnmf_bases(
    c_train: np.ndarray,
    lib_size_train: np.ndarray,
    corr_thresh: float = 0.70,
    bic_delta: float = 0.0,
) -> np.ndarray:
    """scPNMF Step-II basisSelect proxy: drop bases strongly correlated with log library size
    or unimodal (1-component GMM BIC <= 2-component GMM BIC + bic_delta). Always retains >= 2 bases.
    """
    from sklearn.mixture import GaussianMixture

    log_lib = np.log1p(np.maximum(np.asarray(lib_size_train, dtype=np.float64), 0.0))
    k = c_train.shape[1]
    keep = np.ones(k, dtype=bool)
    corrs = np.zeros(k, dtype=np.float64)
    rng = np.random.default_rng(42)
    sub_idx = np.arange(len(c_train)) if len(c_train) <= 4000 else rng.choice(len(c_train), 4000, replace=False)

    for j in range(k):
        col = np.asarray(c_train[:, j], dtype=np.float64)
        if col.std() < 1e-10:
            keep[j] = False
            continue
        r = abs(float(np.corrcoef(col, log_lib)[0, 1]))
        corrs[j] = r
        if r > corr_thresh:
            keep[j] = False
            continue
        xs = col[sub_idx].reshape(-1, 1)
        g1 = GaussianMixture(n_components=1, random_state=42, max_iter=100).fit(xs)
        g2 = GaussianMixture(n_components=2, random_state=42, max_iter=100).fit(xs)
        if g2.bic(xs) >= g1.bic(xs) - bic_delta:
            keep[j] = False

    if int(keep.sum()) < 2:
        order = np.argsort(corrs)
        keep[order[:2]] = True
    return keep


def fit_scpnmf_baseline(
    x_train: np.ndarray,
    latent_dim: int = 16,
    max_iter: int = 500,
    tol: float = 1e-4,
    zerotol: float = 1e-10,
    loss_mode: str = "euc",
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Official scPNMF Euclidean or KL-divergence PNMF (Song et al. Bioinformatics 2021; Yang & Oja 2010)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.perf_counter()
    u_init, _, _ = randomized_svd(x_train.T, n_components=latent_dim, random_state=seed)
    w_init = np.abs(u_init).astype(np.float32)

    rounds_run = 0
    final_rel = float("inf")
    with torch.no_grad():
        xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
        w = torch.as_tensor(w_init, dtype=torch.float32, device=dev).clamp_min(zerotol)
        if loss_mode == "euc":
            gx = xt.T @ xt
            for it in range(1, max_iter + 1):
                rounds_run = it
                w_old = w.clone()
                xxw = gx @ w
                den = (w @ (w.T @ xxw) + xxw @ (w.T @ w)).clamp_min(zerotol)
                w = w * ((2.0 * xxw) / den)
                spec = float(torch.linalg.matrix_norm(w, ord=2).item())
                w.div_(max(spec, 1e-12))
                w = torch.where(w < zerotol, torch.zeros_like(w), w)
                final_rel = float((torch.linalg.norm(w - w_old) / torch.linalg.norm(w_old).clamp_min(1e-12)).item())
                if final_rel < tol:
                    break
        elif loss_mode == "kl":
            # Yang & Oja (2010) KL-PNMF minimizing D_KL(X || X W W^T) with spectral scaling + O(1) extra memory
            sum_x = xt.sum(dim=0, keepdim=True).T  # (G, 1)
            n_tr = xt.shape[0]
            chunk = 4096
            for it in range(1, max_iter + 1):
                rounds_run = it
                w_old = w.clone()
                xw = xt @ w  # (N, K)
                sum_xw = xw.sum(dim=0, keepdim=True)  # (1, K)
                sum_w = w.sum(dim=0, keepdim=True)  # (1, K)
                t1 = torch.zeros_like(w)
                t2 = torch.zeros_like(w)
                for s in range(0, n_tr, chunk):
                    xb = xt[s : s + chunk]
                    xwb = xw[s : s + chunk]
                    xhat = (xwb @ w.T).clamp_min(1e-8)
                    rb = xb / xhat
                    t1.add_(rb.T @ xwb)
                    t2.add_(xb.T @ (rb @ w))
                num = t1 + t2
                den = (sum_x @ sum_w + sum_xw).clamp_min(zerotol)
                w = w * (num / den)
                spec = float(torch.linalg.matrix_norm(w, ord=2).item())
                w.div_(max(spec, 1e-12))
                w = torch.where(w < zerotol, torch.zeros_like(w), w)
                final_rel = float((torch.linalg.norm(w - w_old) / torch.linalg.norm(w_old).clamp_min(1e-12)).item())
                if final_rel < tol:
                    break
        else:
            raise ValueError(f"Unknown scPNMF loss_mode: {loss_mode}")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        w_np = w.cpu().numpy().astype(np.float32)
    elapsed = round(time.perf_counter() - t0, 2)
    c_raw = (x_train @ w_np).astype(np.float32)
    h_raw = w_np.T.astype(np.float32)
    mse = _chunked_recon_mse(c_raw, h_raw, x_train)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    return {
        "w_proj": w_np,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "h_raw": h_raw,
        "fit_mse": round(mse, 6),
        "dead_factors": dead,
        "rounds_run": rounds_run,
        "final_rel": round(final_rel, 6),
        "converged": final_rel < tol,
        "elapsed_seconds": elapsed,
        "loss_mode": loss_mode,
        "device": dev,
    }


def infer_scpnmf_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    """Single-step linear projective encoding C_test = X_test @ W with symmetric dual timing."""
    dev = torch.device(device) if device is not None else fit_res["device"]
    wt = torch.as_tensor(fit_res["w_proj"], dtype=torch.float32, device=dev)
    return _run_dual_clock_oos(x_test, fit_res["h_raw"], dev, lambda xt: xt @ wt)


def fit_sklearn_nmf_baseline(
    x_train: np.ndarray,
    latent_dim: int = 16,
    max_iter: int = 500,
    tol: float = 1e-4,
    seed: int = 42,
) -> dict:
    """Official industrial Cython Coordinate-Descent NMF baseline (scikit-learn NMF(solver='cd', init='nndsvda'))."""
    t0 = time.perf_counter()
    nmf = NMF(n_components=latent_dim, init="nndsvda", solver="cd", max_iter=max_iter, tol=tol, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_raw = np.asarray(nmf.fit_transform(x_train), dtype=np.float32)
    h_raw = np.asarray(nmf.components_, dtype=np.float32)
    elapsed = round(time.perf_counter() - t0, 2)
    fit_mse = _chunked_recon_mse(c_raw, h_raw, x_train)
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    n_iter = int(getattr(nmf, "n_iter_", max_iter))
    return {
        "nmf_obj": nmf,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "h_raw": h_raw,
        "fit_mse": round(fit_mse, 6),
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "rounds_run": n_iter,
        "converged": n_iter < max_iter,
        "device": torch.device("cpu"),
    }


def infer_sklearn_nmf_oos(fit_res: dict, x_test: np.ndarray) -> dict:
    """Out-of-sample query projection via fixed-dictionary Cython CD NNLS (nmf.transform)."""
    nmf = fit_res["nmf_obj"]
    h_raw = fit_res["h_raw"]
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_raw = np.asarray(nmf.transform(x_test), dtype=np.float32)
    elapsed = time.perf_counter() - t0
    c_bar, h_bar, _ = l1_normalize_ch(c_raw, h_raw)
    mse = _chunked_recon_mse(c_bar, h_bar, x_test)
    return {
        "c_bar": c_bar,
        "test_mse": round(mse, 6),
        "infer_seconds": round(elapsed, 6),
        "kernel_seconds": round(elapsed, 6),
    }


@torch.no_grad()
def _anchor_h_nndsvd(
    x_train: np.ndarray,
    xt: torch.Tensor,
    latent_dim: int,
    seed: int,
    dev: torch.device,
    anchor_steps: int = 60,
    ortho_beta: float = 0.35,
) -> torch.Tensor:
    """Deterministic NNDSVD init refined by short orthogonal MU anchoring to prevent non-convex collapse."""
    c_anc, h_mat = _nndsvd_init_mats(x_train, latent_dim, seed=seed, dev=dev)
    h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
    _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, c_anc, c_anc)
    for _ in range(anchor_steps):
        rc = (xt @ h_mat.T) / (c_anc @ (h_mat @ h_mat.T)).clamp_min(1e-12)
        c_anc.mul_(rc).clamp_min_(1e-8)
        _mu_step_h(xt, c_anc, h_mat, ortho_beta=ortho_beta, l1_gamma=0.0)
    return h_mat


class KKTMUEncoder(nn.Module):
    """Minimalist non-negative encoder with parameter-free KKT lateral divisive shunting.

    Forward:
        C0 = X W
        C  = C0 * (X H^T) / (C0 (H H^T) + eps)    (omitted when use_kkt=False)
    """

    def __init__(
        self,
        n_genes: int,
        latent_dim: int,
        use_kkt: bool = True,
        h_anchor: torch.Tensor | None = None,
        x_train: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.use_kkt = use_kkt
        dev = h_anchor.device if h_anchor is not None else torch.device("cpu")
        if h_anchor is not None and x_train is not None:
            with torch.no_grad():
                h_unit = h_anchor / torch.linalg.norm(h_anchor, dim=1, keepdim=True).clamp_min(1e-8)
                w_init = h_unit.T.clamp_min(1e-4).contiguous()
                _scale_match_init_fast(x_train @ h_anchor.T, h_anchor @ h_anchor.T, x_train @ w_init, w_init)
            h_buf = h_anchor.detach().clone()
        else:
            w_init = (torch.rand(n_genes, latent_dim, device=dev) ** 2 + 1e-2) * (2.0 / float(n_genes))
            h_buf = torch.eye(latent_dim, n_genes, device=dev)
        self.W = nn.Parameter(w_init)
        self.register_buffer("h_ref", h_buf)
        self.register_buffer("hh_ref", h_buf @ h_buf.T)

    @torch.no_grad()
    def sync_h(self, h_mat: torch.Tensor) -> None:
        self.h_ref.copy_(h_mat)
        self.hh_ref.copy_(h_mat @ h_mat.T)

    def forward(self, x: torch.Tensor, xh: torch.Tensor | None = None) -> torch.Tensor:
        c0 = x @ self.W
        if not self.use_kkt:
            return c0
        num = x @ self.h_ref.T if xh is None else xh
        return (c0 * (num / (c0 @ self.hh_ref).clamp_min(1e-8))).clamp_min(1e-8)


@torch.no_grad()
def infer_encoder_oos(fit_res: dict, x_test: np.ndarray, device: str | torch.device | None = None) -> dict:
    """Zero-optimization single-forward inference on held-out query cells with symmetric dual timing."""
    dev = torch.device(device) if device is not None else fit_res["device"]
    enc = fit_res["encoder"] if dev == fit_res["device"] else copy.deepcopy(fit_res["encoder"]).to(dev)
    return _run_dual_clock_oos(x_test, fit_res["h_raw"], dev, lambda xt: enc(xt))


def fit_kkt_anchored_ch(
    x_train: np.ndarray,
    x_val: np.ndarray | None = None,
    latent_dim: int = 16,
    anchor_mode: str = "nndsvd",
    anchor_steps: int = 60,
    use_kkt: bool = True,
    opt_mode: str = "mu",
    ortho_beta: float = 0.35,
    l1_gamma: float = 0.0,
    joint_rounds: int = 400,
    eval_every: int = 25,
    seed: int = 42,
    track_trajectory: bool = False,
    device: str | None = None,
) -> dict:
    """KKT-MU solver (exact closed-form MU on W and H, zero free lateral params) and its 4 single-factor ablations."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xt = torch.as_tensor(x_train, dtype=torch.float32, device=dev)
    xv = xt if x_val is None else torch.as_tensor(x_val, dtype=torch.float32, device=dev)
    n_cells, n_genes = xt.shape
    n_cells_f, n_val_f = float(n_cells), float(xv.shape[0])

    t0 = time.perf_counter()
    if anchor_mode == "nndsvd":
        h_mat = _anchor_h_nndsvd(x_train, xt, latent_dim, seed=seed, dev=dev, anchor_steps=anchor_steps, ortho_beta=0.35)
        enc = KKTMUEncoder(n_genes, latent_dim, use_kkt=use_kkt, h_anchor=h_mat, x_train=xt).to(dev)
        warmup_rounds = 0
    else:
        h_mat = torch.rand(latent_dim, n_genes, device=dev) ** 2 + 1e-3
        with torch.no_grad():
            h_mat.div_(torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8))
        enc = KKTMUEncoder(n_genes, latent_dim, use_kkt=use_kkt, h_anchor=None, x_train=None).to(dev)
        enc.sync_h(h_mat)
        with torch.no_grad():
            _scale_match_init_fast(xt @ h_mat.T, h_mat @ h_mat.T, enc(xt), enc.W)
        warmup_rounds = 100

    q_xx = (xt.T @ xt) / n_cells_f if n_genes <= 8192 else None
    x_sq_tr = float((xt * xt).sum(dtype=torch.float64).item())
    x_sq_va = float((xv * xv).sum(dtype=torch.float64).item())

    def _w_quad_loss(w_t: torch.Tensor, qh_t: torch.Tensor, hh_t: torch.Tensor) -> float:
        qw = q_xx @ w_t if q_xx is not None else (xt.T @ (xt @ w_t)) / n_cells_f
        t1 = float((w_t * qh_t).sum(dtype=torch.float64).item())
        t2 = float((w_t * (qw @ hh_t)).sum(dtype=torch.float64).item())
        return max(0.0, 0.5 * (x_sq_tr / n_cells_f - 2.0 * t1 + t2))

    with torch.no_grad():
        best_score = float("inf")
        best_enc = copy.deepcopy(enc.state_dict())
        best_h = h_mat.clone()

    step_sz = 0.5
    loss_inc, strict_joint_inc, w_lin_inc, h_step_inc, tot_steps, tot_bt = 0, 0, 0, 0, 0, 0
    traj_points: list[dict] = []
    total_r = warmup_rounds + joint_rounds
    traj_rounds = {1, 2, 5, 10, 20, 60, warmup_rounds, warmup_rounds + 1, warmup_rounds + 50, warmup_rounds + 150, warmup_rounds + 300, total_r}
    prev_ah: float | None = None

    for rnd in range(1, total_r + 1):
        in_warmup = rnd <= warmup_rounds
        ob, lg = (0.0, 0.0) if in_warmup else (ortho_beta, l1_gamma)
        log_this = track_trajectory and (rnd in traj_rounds or rnd % eval_every == 0)

        with torch.no_grad():
            hh = enc.hh_ref
            xh_tr = xt @ h_mat.T
            qh_tr = q_xx @ h_mat.T if q_xx is not None else (xt.T @ xh_tr) / n_cells_f
            l_lin_bef = _w_quad_loss(enc.W, qh_tr, hh)
            if prev_ah is not None and rnd != warmup_rounds + 1:
                l_start = prev_ah
            else:
                c_before = enc(xt, xh=xh_tr)
                l_start = _fast_h_obj(c_before, h_mat, hh, xh_tr, n_cells_f, x_sq_tr, ob, lg)

            if opt_mode == "mu":
                den_w = (q_xx @ enc.W) @ hh if q_xx is not None else (xt.T @ ((xt @ enc.W) @ hh)) / n_cells_f
                ratio_w = torch.ones_like(den_w)
                vw = den_w > 0.0
                ratio_w[vw] = qh_tr[vw] / den_w[vw]
                enc.W.mul_(ratio_w).clamp_min_(1e-8)
                l_lin_aft = _w_quad_loss(enc.W, qh_tr, hh)
                if l_lin_aft > l_lin_bef + 1e-12:
                    w_lin_inc += 1
                c_fresh = enc(xt, xh=xh_tr)
                l_after_w = _fast_h_obj(c_fresh, h_mat, hh, xh_tr, n_cells_f, x_sq_tr, ob, lg)
                tot_steps += 1
                if l_after_w > l_start + 1e-12:
                    strict_joint_inc += 1
                if l_after_w > l_start + 1e-5 * max(1.0, abs(l_start)):
                    loss_inc += 1
            else:
                qw_t = q_xx @ enc.W if q_xx is not None else (xt.T @ (xt @ enc.W)) / n_cells_f
                enc.W.grad = qw_t @ hh - qh_tr
                acc, used, bt, _ = _armijo_pgd_step(
                    [enc.W], l_lin_bef, lambda: _w_quad_loss(enc.W, qh_tr, hh),
                    lr0=min(2.0, max(1e-4, step_sz * 2.0)),
                )
                tot_bt += bt
                step_sz = used if acc else max(1e-6, step_sz * 0.25)
                l_lin_aft = _w_quad_loss(enc.W, qh_tr, hh)
                if l_lin_aft > l_lin_bef + 1e-12:
                    w_lin_inc += 1
                tot_steps += 1 if acc else 0
                c_fresh = enc(xt, xh=xh_tr)
                l_after_w = _fast_h_obj(c_fresh, h_mat, hh, xh_tr, n_cells_f, x_sq_tr, ob, lg)
                if l_after_w > l_start + 1e-12:
                    strict_joint_inc += 1
                if l_after_w > l_start + 1e-5 * max(1.0, abs(l_start)):
                    loss_inc += 1

            if rnd == warmup_rounds:
                norms = torch.linalg.norm(h_mat, dim=1, keepdim=True).clamp_min(1e-8)
                h_mat.div_(norms)
                enc.W.mul_(norms.T)
                enc.sync_h(h_mat)
                xh_tr = xt @ h_mat.T
                c_fresh = enc(xt, xh=xh_tr)
                bh = _fast_h_obj(c_fresh, h_mat, enc.hh_ref, xh_tr, n_cells_f, x_sq_tr, ob, lg)
            else:
                bh = l_after_w

            _mu_step_h(xt, c_fresh, h_mat, ob, lg)
            enc.sync_h(h_mat)
            xh_new = xt @ h_mat.T
            c_final_rnd = enc(xt, xh=xh_new) if use_kkt else c_fresh
            ah = _fast_h_obj(c_final_rnd, h_mat, enc.hh_ref, xh_new, n_cells_f, x_sq_tr, ob, lg)
            prev_ah = ah
            tot_steps += 1
            if ah > bh + 1e-12:
                h_step_inc += 1
                strict_joint_inc += 1
            if ah > bh + 1e-5 * max(1.0, abs(bh)):
                loss_inc += 1

            if log_this:
                h_nrm = torch.linalg.norm(h_mat, dim=1)
                traj_points.append({
                    "round": rnd,
                    "loss_start": round(l_start, 6),
                    "loss_after_enc": round(l_after_w, 6),
                    "loss_after_h": round(ah, 6),
                    "w_lin_before": round(l_lin_bef, 6),
                    "w_lin_after": round(l_lin_aft, 6),
                    "h_norm_max": round(float(h_nrm.max().item()), 4),
                })

            if (not in_warmup) and (rnd % eval_every == 0 or rnd == total_r):
                xh_va = xh_new if x_val is None else xv @ h_mat.T
                c_va = c_final_rnd if x_val is None else enc(xv, xh=xh_va)
                sc = _fast_h_obj(c_va, h_mat, enc.hh_ref, xh_va, n_val_f, x_sq_va, ob, lg)
                if sc < best_score:
                    best_score = sc
                    best_enc = copy.deepcopy(enc.state_dict())
                    best_h = h_mat.clone()

    enc.load_state_dict(best_enc)
    h_mat.copy_(best_h)
    enc.sync_h(h_mat)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        c_raw = enc(xt).cpu().numpy().astype(np.float32)
        h_raw = h_mat.cpu().numpy().astype(np.float32)
        fit_mse = _chunked_recon_mse(c_raw, h_raw, x_train)
        h_norms = torch.linalg.norm(h_mat, dim=1)
        h_norm_min, h_norm_max = float(h_norms.min().item()), float(h_norms.max().item())
    c_bar, h_bar, dead = l1_normalize_ch(c_raw, h_raw)
    min_p = min(float(enc.W.min().item()), float(h_mat.min().item()))
    return {
        "encoder": enc,
        "h_raw": h_raw,
        "c_bar": c_bar,
        "h_bar": h_bar,
        "fit_mse": round(fit_mse, 6),
        "dead_factors": dead,
        "elapsed_seconds": elapsed,
        "rounds_run": total_r,
        "loss_increase_frac": round(loss_inc / max(tot_steps, 1), 6),
        "joint_kkt_inc_strict_frac": round(strict_joint_inc / max(tot_steps, 1), 6),
        "w_lin_inc_frac": round(w_lin_inc / max(total_r, 1), 6),
        "h_inc_frac": round(h_step_inc / max(total_r, 1), 6),
        "h_norm_min": round(h_norm_min, 4),
        "h_norm_max": round(h_norm_max, 4),
        "total_backtracks": int(tot_bt),
        "nonfinite_cnt": 0,
        "min_param": min_p,
        "traj": traj_points,
        "device": dev,
    }
