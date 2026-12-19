"""Paper-1 minimalist benchmark runner: smoke, sim, kang2018, hca_query, pbmc68k_query, query_scale."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from paper1_data import generate_simulation, l1_normalize_ch, load_kang_doublets, load_real_dataset
from paper1_metrics import (
    align_and_score_recovery,
    build_count_level_mixtures,
    cosine_matrix,
    evaluate_coactivation_metrics,
    evaluate_confounds,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    stability_across_runs,
)
from paper1_models import (
    fit_kkt_anchored_ch,
    fit_nmf_family,
    fit_scpnmf_baseline,
    fit_sklearn_nmf_baseline,
    fit_tied_kkt_baseline,
    infer_encoder_oos,
    infer_scpnmf_oos,
    infer_sklearn_nmf_oos,
    infer_tied_kkt_oos,
    project_nmf_fixed_h_oos,
)

ROUND_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROUND_DIR / "results" / "paper1"

ORTHO_BETA = 0.35
L1_GAMMA = 0.005

PAPER_MODELS = (
    "MU-NMF", "Ortho-NMF", "NNDSVD-Ortho", "Tied-KKT", "scPNMF", "sklearn-CD",
    "KKT-MU", "NoKKT-MU", "RandInit-KKT", "KKT-H0", "PGD-KKT",
)


def _leiden_matched_k(
    nbr_idx: np.ndarray,
    nbr_dist: np.ndarray,
    n_cls: int,
    seed: int = 42,
) -> np.ndarray:
    """Build weighted undirected kNN igraph and bisect Leiden resolution to match ground-truth n_cls (scIB standard)."""
    n_nodes, k_nn = nbr_idx.shape
    u = np.repeat(np.arange(n_nodes, dtype=np.int64), k_nn)
    v = nbr_idx.reshape(-1).astype(np.int64)
    d = nbr_dist.reshape(-1)
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    valid = a != b
    a, b, d = a[valid], b[valid], d[valid]
    keys = a * n_nodes + b
    _, uniq = np.unique(keys, return_index=True)
    au, bu, du = a[uniq], b[uniq], d[uniq]
    med_d = max(float(np.median(du)), 1e-8)
    wu = np.exp(-du / med_d).astype(np.float64)

    g = ig.Graph(n=n_nodes, edges=np.column_stack([au, bu]), directed=False)
    g.es["weight"] = wu.tolist()

    lo, hi = 0.02, 4.0
    best_mem = None
    best_gap = 10**9
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        part = la.find_partition(
            g, la.RBConfigurationVertexPartition, weights="weight",
            resolution_parameter=mid, n_iterations=2, seed=seed,
        )
        n_found = len(part)
        gap = abs(n_found - n_cls)
        if gap < best_gap:
            best_gap = gap
            best_mem = np.asarray(part.membership, dtype=np.int32)
        if n_found == n_cls:
            break
        if n_found < n_cls:
            lo = mid
        else:
            hi = mid
    return best_mem if best_mem is not None else np.zeros(n_nodes, dtype=np.int32)


def _eval_c_clustering(
    z: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    max_sil_n: int = 12000,
    eval_leiden: bool = True,
) -> dict[str, float]:
    """Scale-invariant clustering evaluation strictly on row-L2-normalized embeddings (L2-KMeans, Leiden, 15-NN Purity)."""
    y = np.asarray(labels, dtype=str)
    keep = (y != "Unassigned") & (y != "Unlabeled")
    if int(keep.sum()) < 20 or len(np.unique(y[keep])) < 2:
        return {"knn_purity": float("nan"), "l2_ari": float("nan"), "l2_nmi": float("nan"), "l2_sil": float("nan"), "leiden_ari": float("nan")}

    z = np.asarray(z[keep], dtype=np.float32)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    y = y[keep]
    n_cls = len(np.unique(y))

    nn = NearestNeighbors(n_neighbors=min(16, len(z)), metric="euclidean", n_jobs=1).fit(z)
    dists, nbr = nn.kneighbors(z, return_distance=True)
    nbr_idx, nbr_dist = nbr[:, 1:], dists[:, 1:]
    pur = float(np.mean(y[nbr_idx] == y[:, None]))

    pred = KMeans(n_clusters=n_cls, random_state=seed, n_init=20).fit_predict(z)
    if len(z) > max_sil_n:
        sub = np.random.default_rng(seed).choice(len(z), size=max_sil_n, replace=False)
        sil = float(silhouette_score(z[sub], y[sub], metric="euclidean"))
    else:
        sil = float(silhouette_score(z, y, metric="euclidean"))

    l_ari = float("nan")
    if eval_leiden:
        leiden_mem = _leiden_matched_k(nbr_idx, nbr_dist, n_cls=n_cls, seed=seed)
        l_ari = float(adjusted_rand_score(y, leiden_mem))

    return {
        "knn_purity": round(pur, 4),
        "l2_ari": round(float(adjusted_rand_score(y, pred)), 4),
        "l2_nmi": round(float(normalized_mutual_info_score(y, pred, average_method="arithmetic")), 4),
        "l2_sil": round(sil, 4),
        "leiden_ari": round(l_ari, 4) if np.isfinite(l_ari) else float("nan"),
    }


def _fit_one(model_name: str, x_tr: np.ndarray, k: int, seed: int, x_val: np.ndarray | None = None, track_traj: bool = False) -> dict:
    if model_name == "MU-NMF":
        return fit_nmf_family(x_tr, latent_dim=k, ortho_beta=0.0, l1_gamma=0.0, seed=seed)
    if model_name == "Ortho-NMF":
        return fit_nmf_family(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, l1_gamma=L1_GAMMA, seed=seed)
    if model_name == "NNDSVD-Ortho":
        return fit_nmf_family(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, l1_gamma=0.0, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=seed)
    if model_name == "Tied-KKT":
        return fit_tied_kkt_baseline(x_tr, latent_dim=k, ortho_beta=ORTHO_BETA, k_steps=1, seed=seed)
    if model_name == "scPNMF":
        return fit_scpnmf_baseline(x_tr, latent_dim=k, seed=seed)
    if model_name == "sklearn-CD":
        return fit_sklearn_nmf_baseline(x_tr, latent_dim=k, max_iter=500, seed=seed)
    if model_name == "KKT-MU":
        return fit_kkt_anchored_ch(x_tr, x_val=x_val, latent_dim=k, anchor_mode="nndsvd", use_kkt=True, opt_mode="mu", ortho_beta=ORTHO_BETA, seed=seed, track_trajectory=track_traj)
    if model_name == "NoKKT-MU":
        return fit_kkt_anchored_ch(x_tr, x_val=x_val, latent_dim=k, anchor_mode="nndsvd", use_kkt=False, opt_mode="mu", ortho_beta=ORTHO_BETA, seed=seed)
    if model_name == "RandInit-KKT":
        return fit_kkt_anchored_ch(x_tr, x_val=x_val, latent_dim=k, anchor_mode="random", use_kkt=True, opt_mode="mu", ortho_beta=ORTHO_BETA, seed=seed)
    if model_name == "KKT-H0":
        return fit_kkt_anchored_ch(x_tr, x_val=x_val, latent_dim=k, anchor_mode="nndsvd", use_kkt=True, opt_mode="mu", ortho_beta=0.0, seed=seed)
    if model_name == "PGD-KKT":
        return fit_kkt_anchored_ch(x_tr, x_val=x_val, latent_dim=k, anchor_mode="nndsvd", use_kkt=True, opt_mode="pgd", ortho_beta=ORTHO_BETA, seed=seed, track_trajectory=track_traj)
    raise ValueError(f"Unknown model: {model_name}")


def _eval_oos_dispatch(model_name: str, fit_res: dict, x_target: np.ndarray, device: str | torch.device | None = None) -> dict:
    """Dispatch held-out query projection symmetrically across all models."""
    if model_name in ("MU-NMF", "Ortho-NMF", "NNDSVD-Ortho"):
        return project_nmf_fixed_h_oos(fit_res, x_target, device=device)
    if model_name == "Tied-KKT":
        return infer_tied_kkt_oos(fit_res, x_target, device=device)
    if model_name == "sklearn-CD":
        return infer_sklearn_nmf_oos(fit_res, x_target)
    if model_name == "scPNMF":
        return infer_scpnmf_oos(fit_res, x_target, device=device)
    return infer_encoder_oos(fit_res, x_target, device=device)


def _save_stability_ora_confounds(
    dataset_tag: str,
    h_banks: dict[str, list[np.ndarray]],
    res_seed0: dict[str, dict],
    c_conf_by_model: dict[str, np.ndarray],
    g_names: np.ndarray,
    libs: dict,
    lib_size_conf: np.ndarray,
    batch_conf: np.ndarray | None,
    ls_grid: tuple[int, ...] = (10, 20, 50, 100, 200),
) -> None:
    """Shared cross-seed dictionary stability, traceable ORA, and confounding reporter."""
    stab_rows, jacc_rows, prog_rows, ora_frames, ora_summary, conf_frames = [], [], [], [], [], []
    mat_npz: dict[str, np.ndarray] = {}

    for m in PAPER_MODELS:
        st = stability_across_runs(h_banks[m], top_ls=ls_grid, n_perm_null=15)
        stab_rows.append({
            "dataset": dataset_tag, "model": m, "n_seeds": len(h_banks[m]),
            "pair_cos_mean": st["pair_cos_mean"], "pair_cos_median": st["pair_cos_median"],
            "null_cos_median": st["null_cos_median"],
            "jacc50_mean": st["jacc_mean_by_l"][50], "null_jacc50_median": st["null_jacc_median_by_l"][50],
        })
        for l_val in ls_grid:
            jacc_rows.append({
                "dataset": dataset_tag, "model": m, "top_l": l_val,
                "jacc_mean": st["jacc_mean_by_l"][l_val], "jacc_median": st["jacc_median_by_l"][l_val],
                "null_jacc_median": st["null_jacc_median_by_l"][l_val],
            })
        ref_mat = st["ref_per_prog_cos"]
        for r_idx in range(ref_mat.shape[0]):
            for p_idx in range(ref_mat.shape[1]):
                prog_rows.append({"dataset": dataset_tag, "model": m, "pair_idx": r_idx, "program": p_idx, "cos_to_ref": float(ref_mat[r_idx, p_idx])})
        tag = m.replace("-", "_")
        mat_npz[f"{tag}_raw_sim"] = st["sample_raw_sim"]
        mat_npz[f"{tag}_aligned_sim"] = st["sample_aligned_sim"]
        mat_npz[f"{tag}_self_gram"] = cosine_matrix(res_seed0[m]["h_bar"], res_seed0[m]["h_bar"])

        df_o = run_traceable_ora(res_seed0[m]["h_bar"], g_names, libs, top_l=50, q_thresh=0.05)
        if len(df_o):
            df_o.insert(0, "model", m)
            df_o.insert(0, "dataset", dataset_tag)
            ora_frames.append(df_o)
            db_cnts = df_o["database"].value_counts().to_dict()
            n_progs = int(df_o["program"].nunique())
            n_uniq = int(df_o["term"].nunique())
        else:
            db_cnts, n_progs, n_uniq = {}, 0, 0
        ora_summary.append({
            "dataset": dataset_tag, "model": m, "enriched_programs": n_progs,
            "total_hits": int(len(df_o)), "unique_terms": n_uniq,
            "dup_ratio": round(len(df_o) / max(n_uniq, 1), 2),
            "go_bp": db_cnts.get("GO_BP", 0),
            "reactome": db_cnts.get("Reactome", 0), "hallmark": db_cnts.get("Hallmark", 0),
            "collectri_tf": db_cnts.get("CollecTRI_TF", 0),
        })

        if m in c_conf_by_model:
            cf = evaluate_confounds(c_conf_by_model[m], lib_size_conf, batch_conf)
            cf.insert(0, "model", m)
            cf.insert(0, "dataset", dataset_tag)
            conf_frames.append(cf)

    pd.DataFrame(stab_rows).to_csv(OUT_DIR / f"{dataset_tag}_stability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(jacc_rows).to_csv(OUT_DIR / f"{dataset_tag}_jacc_curve.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prog_rows).to_csv(OUT_DIR / f"{dataset_tag}_per_program_cos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ora_summary).to_csv(OUT_DIR / f"{dataset_tag}_ora_summary.csv", index=False, encoding="utf-8-sig")
    if ora_frames:
        pd.concat(ora_frames, ignore_index=True).to_csv(OUT_DIR / f"{dataset_tag}_ora_hits.csv", index=False, encoding="utf-8-sig")
    if conf_frames:
        pd.concat(conf_frames, ignore_index=True).to_csv(OUT_DIR / f"{dataset_tag}_confounds.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT_DIR / f"{dataset_tag}_stability_mats.npz", **mat_npz)


def _summarize_sim_df(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    grp = df.groupby(group_cols, sort=False)
    mean_df = grp.mean(numeric_only=True).round(4)
    med_df = grp[["e_h", "e_c", "e_c_oos", "cos_min"]].median().rename(
        columns={"e_h": "e_h_median", "e_c": "e_c_median", "e_c_oos": "e_c_oos_median", "cos_min": "cos_min_median"}
    ).round(4)
    col_df = grp["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4)).rename("collapse_rate")
    eh_gt015_df = grp["e_h"].apply(lambda s: round(float((s > 0.15).mean()), 4)).rename("eh_gt_015_rate")
    return pd.concat([mean_df, med_df, col_df, eh_gt015_df], axis=1)


def run_phase_sim() -> None:
    """Controlled simulation sweeps (10 seeds + 70/30 OOS split): noise sweep & overlap phase-transition."""
    print("\n=== SIMULATION (10 Seeds, 70/30 OOS): Noise Sweep & Overlap Phase-Transition ===")
    noises = (0.10, 0.25, 0.45, 0.70, 1.00)
    overlaps = (0.00, 0.25, 0.50, 1.00, 1.50)
    sim_seeds = tuple(range(100, 110))
    save_models = {"KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "Ortho-NMF", "scPNMF", "sklearn-CD"}

    noise_rows, ov_rows = [], []
    arrays_out: dict[str, np.ndarray] = {}

    def _run_grid(noise: float, ov: float, store_list: list[dict], save_repr: bool = False) -> None:
        for s_seed in sim_seeds:
            sd = generate_simulation("sim_overlap", noise_level=noise, overlap_level=ov, sim_seed=s_seed)
            x_obs, c_st, h_st = sd["x_obs"], sd["c_star"], sd["h_star"]
            k = h_st.shape[0]
            perm = np.random.default_rng(s_seed + 1000).permutation(len(x_obs))
            n_tr = int(0.70 * len(x_obs))
            tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
            x_tr, x_te = x_obs[tr_idx], x_obs[te_idx]
            c_tr_st, c_te_st = c_st[tr_idx], c_st[te_idx]
            is_repr = save_repr and (s_seed == 100) and (abs(noise - 0.45) < 1e-6) and (abs(ov - 1.0) < 1e-6)
            if is_repr:
                c_ref_te, h_ref, _ = l1_normalize_ch(c_te_st, h_st)
                arrays_out["sim_c_star"] = c_ref_te
                arrays_out["sim_h_star"] = h_ref
                arrays_out["sim_y_true"] = np.asarray(sd["y_true"][te_idx], dtype=str)

            for m in PAPER_MODELS:
                res = _fit_one(m, x_tr, k=k, seed=42)
                inf_te = _eval_oos_dispatch(m, res, x_te)
                rec_tr = align_and_score_recovery(res["c_bar"], res["h_bar"], x_tr, c_tr_st, h_st)
                rec_te = align_and_score_recovery(inf_te["c_bar"], res["h_bar"], x_te, c_te_st, h_st)
                intr = h_intrinsic_summary(res["h_bar"])
                row = {
                    "regime": "sim_overlap", "noise": noise, "overlap": ov, "sim_seed": s_seed, "model": m,
                    "e_c": rec_tr["e_c"], "e_c_oos": rec_te["e_c"], "e_h": rec_tr["e_h"],
                    "e_x": rec_tr["e_x"], "e_x_oos": rec_te["e_x"],
                    "e_x0": rec_tr["e_x0"], "e_x0_oos": rec_te["e_x0"],
                    "cos_mean": rec_tr["matched_cos_mean"], "cos_min": rec_tr["matched_cos_min"],
                    "offdiag_cos": intr["h_offdiag_cos"], "hoyer": intr["h_hoyer"],
                    "dead": rec_tr["dead_factors"], "time_s": res["elapsed_seconds"],
                }
                store_list.append(row)
                if is_repr and m in save_models:
                    tag = m.replace("-", "_")
                    arrays_out[f"sim_{tag}_c"] = rec_te["c_aligned"]
                    arrays_out[f"sim_{tag}_h"] = rec_te["h_aligned"]
                    arrays_out[f"sim_{tag}_sim"] = rec_te["sim_aligned"]
                print(f"  [n={noise:.2f} ov={ov:.2f} s={s_seed} | {m:12s}] eH={row['e_h']:.3f} eC_oos={row['e_c_oos']:.3f} Cos={row['cos_mean']:.3f}", flush=True)

    for noise in noises:
        _run_grid(noise, 1.00, noise_rows, save_repr=True)
    df_n = pd.DataFrame(noise_rows)
    df_n.to_csv(OUT_DIR / "sim_noise_metrics.csv", index=False, encoding="utf-8-sig")
    _summarize_sim_df(df_n, ["regime", "noise", "overlap", "model"]).to_csv(OUT_DIR / "sim_noise_summary.csv", encoding="utf-8-sig")
    np.savez_compressed(OUT_DIR / "sim_arrays.npz", **arrays_out)

    for ov in overlaps:
        if abs(ov - 1.00) < 1e-6:
            ov_rows.extend([r for r in noise_rows if abs(r["noise"] - 0.45) < 1e-6])
        else:
            _run_grid(0.45, ov, ov_rows, save_repr=False)
    df_o = pd.DataFrame(ov_rows)
    df_o.to_csv(OUT_DIR / "sim_overlap_metrics.csv", index=False, encoding="utf-8-sig")
    _summarize_sim_df(df_o, ["regime", "overlap", "noise", "model"]).to_csv(OUT_DIR / "sim_overlap_summary.csv", encoding="utf-8-sig")
    print(f"  Saved sim_noise ({len(df_n)} rows) + sim_overlap ({len(df_o)} rows) + sim_arrays.npz", flush=True)


def run_phase_kang2018(seeds: list[int], k_prog: int = 12) -> None:
    """Real co-activation benchmark on Kang2018 (Cell Identity x IFN-beta + Natural Doublets + Mixtures)."""
    print(f"\n=== KANG2018 CO-ACTIVATION BENCHMARK (K={k_prog}, leak-free train->val->test+doublets) ===", flush=True)
    ds = load_real_dataset("kang2018", load_counts=True)
    dbl = load_kang_doublets()
    libs = load_pathway_libraries(ds["gene_names"])

    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, y_tr, s_tr = ds["x_log1p"][m_tr], ds["y_all"][m_tr], ds["stim"][m_tr]
    x_va = ds["x_log1p"][m_va]
    x_te, y_te, s_te = ds["x_log1p"][m_te], ds["y_all"][m_te], ds["stim"][m_te]
    x_dbl = dbl["x_log1p"]
    x_mix, mix_a, mix_b = build_count_level_mixtures(ds["counts"][m_te], y_te, s_te, n_mix=1000, seed=42)

    run_rows, traj_rows = [], []
    h_banks: dict[str, list[np.ndarray]] = {}
    res_seed0: dict[str, dict] = {}
    c_te_seed0: dict[str, np.ndarray] = {}
    c_dbl_seed0: dict[str, np.ndarray] = {}

    for m in PAPER_MODELS:
        h_banks[m] = []
        for sd in seeds:
            track = (sd == seeds[0]) and (m in ("KKT-MU", "PGD-KKT"))
            res = _fit_one(m, x_tr, k=k_prog, seed=sd, x_val=x_va, track_traj=track)
            h_banks[m].append(res["h_bar"])
            c_tr = res["c_bar"]
            inf_te = _eval_oos_dispatch(m, res, x_te)
            inf_dbl = _eval_oos_dispatch(m, res, x_dbl)
            inf_mix = _eval_oos_dispatch(m, res, x_mix)

            if sd == seeds[0]:
                res_seed0[m] = res
                c_te_seed0[m] = inf_te["c_bar"]
                c_dbl_seed0[m] = inf_dbl["c_bar"]
                if track and res.get("traj"):
                    for tp in res["traj"]:
                        traj_rows.append({"dataset": "kang2018", "model": m, **tp})

            co_out = evaluate_coactivation_metrics(
                c_tr, y_tr, s_tr, inf_te["c_bar"], y_te, s_te, inf_dbl["c_bar"], inf_mix["c_bar"], mix_a, mix_b
            )
            coact = co_out["metrics"]
            lin_cols = co_out["non_stim_progs"]
            cm_all = _eval_c_clustering(inf_te["c_bar"], y_te, seed=42)
            cm_ctrl = _eval_c_clustering(inf_te["c_bar"][s_te == "ctrl"][:, lin_cols], y_te[s_te == "ctrl"], seed=42)
            cm_stim = _eval_c_clustering(inf_te["c_bar"][s_te == "stim"][:, lin_cols], y_te[s_te == "stim"], seed=42)
            intr = h_intrinsic_summary(res["h_bar"], gene_names=ds["gene_names"])
            row = {
                "dataset": "kang2018", "model": m, "seed": sd,
                "fit_mse": res["fit_mse"], "test_mse": inf_te["test_mse"],
                "dbl_mse": inf_dbl["test_mse"], "mix_mse": inf_mix["test_mse"],
                **cm_all,
                "ctrl_l2_ari": cm_ctrl["l2_ari"], "ctrl_leiden_ari": cm_ctrl["leiden_ari"], "ctrl_pur": cm_ctrl["knn_purity"],
                "stim_l2_ari": cm_stim["l2_ari"], "stim_leiden_ari": cm_stim["leiden_ari"], "stim_pur": cm_stim["knn_purity"],
                **coact, **intr,
                "train_s": res["elapsed_seconds"],
                "infer_s": inf_te["infer_seconds"],
                "kernel_s": inf_te["kernel_seconds"],
                "loss_inc_frac": res.get("loss_increase_frac", np.nan),
                "joint_kkt_inc_strict_frac": res.get("joint_kkt_inc_strict_frac", np.nan),
                "w_lin_inc_frac": res.get("w_lin_inc_frac", np.nan),
                "h_inc_frac": res.get("h_inc_frac", np.nan),
                "h_norm_max": res.get("h_norm_max", np.nan),
                "total_backtracks": res.get("total_backtracks", np.nan),
                "nonfinite": res.get("nonfinite_cnt", 0), "min_param": res.get("min_param", np.nan),
            }
            run_rows.append(row)
            print(
                f"  [Kang s={sd} | {m:12s}] MSE={row['test_mse']:.4f} Off={row['h_offdiag_cos']:.4f} "
                f"IFN_AUC={row['ifn_auc']:.4f} Fold={row['ifn_fold']:.1f}x DblAUC={row['dbl_auc']:.4f} "
                f"CtrlMarg={row['ctrl_lin_margin']:.3f} Leiden={row['leiden_ari']:.3f}",
                flush=True,
            )

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(OUT_DIR / "kang2018_by_seed.csv", index=False, encoding="utf-8-sig")
    df_runs.groupby("model", sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / "kang2018_summary.csv", encoding="utf-8-sig")
    pd.DataFrame(traj_rows).to_csv(OUT_DIR / "kang2018_s2_traj.csv", index=False, encoding="utf-8-sig")

    conf_models = {m: c_te_seed0[m] for m in ("Ortho-NMF", "NNDSVD-Ortho", "Tied-KKT", "scPNMF", "sklearn-CD", "KKT-MU", "NoKKT-MU")}
    _save_stability_ora_confounds(
        "kang2018", h_banks, res_seed0, conf_models, ds["gene_names"], libs,
        ds["lib_size"][m_te], ds["batch_key"][m_te],
    )

    k_rows = []
    k_models = ("Ortho-NMF", "NNDSVD-Ortho", "Tied-KKT", "scPNMF", "sklearn-CD", "KKT-MU", "NoKKT-MU")
    for k_val in (8, 12, 16, 24):
        for m in k_models:
            hk = []
            for sd in seeds:
                rk = _fit_one(m, x_tr, k=k_val, seed=sd, x_val=x_va)
                hk.append(rk["h_bar"])
                c_tr_k = rk["c_bar"]
                inf_te_k = _eval_oos_dispatch(m, rk, x_te)
                inf_dbl_k = _eval_oos_dispatch(m, rk, x_dbl)
                inf_mix_k = _eval_oos_dispatch(m, rk, x_mix)
                co_k_out = evaluate_coactivation_metrics(
                    c_tr_k, y_tr, s_tr, inf_te_k["c_bar"], y_te, s_te, inf_dbl_k["c_bar"], inf_mix_k["c_bar"], mix_a, mix_b
                )
                co_k = co_k_out["metrics"]
                lin_k = co_k_out["non_stim_progs"]
                cm_k = _eval_c_clustering(inf_te_k["c_bar"], y_te, seed=42)
                cm_c_k = _eval_c_clustering(inf_te_k["c_bar"][s_te == "ctrl"][:, lin_k], y_te[s_te == "ctrl"], seed=42)
                int_k = h_intrinsic_summary(rk["h_bar"], gene_names=ds["gene_names"])
                k_rows.append({
                    "dataset": "kang2018", "K": k_val, "model": m, "seed": sd,
                    "test_mse": inf_te_k["test_mse"], "l2_ari": cm_k["l2_ari"], "leiden_ari": cm_k["leiden_ari"],
                    "ctrl_l2_ari": cm_c_k["l2_ari"], "ctrl_leiden_ari": cm_c_k["leiden_ari"],
                    "knn_purity": cm_k["knn_purity"], "h_offdiag_cos": int_k["h_offdiag_cos"],
                    "ifn_auc": co_k["ifn_auc"], "ifn_fold": co_k["ifn_fold"], "dbl_auc": co_k["dbl_auc"],
                    "ctrl_lin_margin": co_k["ctrl_lin_margin"], "sparsity_lt1pct": co_k["sparsity_lt1pct"],
                })
            stk = stability_across_runs(hk, top_ls=(50,), n_perm_null=5)
            for kr in k_rows[-len(seeds):]:
                kr["cross_seed_cos"] = stk["pair_cos_mean"]
                kr["cross_seed_j50"] = stk["jacc_mean_by_l"][50]

    df_k = pd.DataFrame(k_rows)
    df_k.to_csv(OUT_DIR / "kang2018_k_sensitivity_by_seed.csv", index=False, encoding="utf-8-sig")
    df_k.groupby(["K", "model"], sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / "kang2018_k_sensitivity.csv", encoding="utf-8-sig")

    repr_payload = {
        "y_test": y_te, "stim_test": s_te, "gene_names": ds["gene_names"],
        "lib_size_test": ds["lib_size"][m_te], "stim_dbl": dbl["stim"],
    }
    for m_key in ("KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "Ortho-NMF", "scPNMF", "sklearn-CD"):
        tk = m_key.replace("-", "_")
        repr_payload[f"{tk}_c_test"] = c_te_seed0[m_key]
        repr_payload[f"{tk}_c_dbl"] = c_dbl_seed0[m_key]
        repr_payload[f"{tk}_h"] = res_seed0[m_key]["h_bar"]
    np.savez_compressed(OUT_DIR / "kang2018_repr.npz", **repr_payload)
    del ds, dbl, repr_payload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("  Completed Kang2018 benchmark.", flush=True)


def _run_heldout_atlas(
    dataset_name: str,
    seeds: list[int],
    k_prog: int = 16,
    save_repr_cap: int | None = None,
) -> None:
    """Shared leak-free held-out query atlas pipeline for HCA Heart (donors) and PBMC68k (50k labeled cells)."""
    print(f"\n=== HELD-OUT ATLAS ({dataset_name}, K={k_prog}) ===", flush=True)
    ds = load_real_dataset(dataset_name)
    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, x_va, x_te = ds["x_log1p"][m_tr], ds["x_log1p"][m_va], ds["x_log1p"][m_te]
    y_te = ds["y_all"][m_te]
    lib_te = ds["lib_size"][m_te]
    batch_te = ds["batch_key"][m_te] if ds["batch_key"] is not None else None
    libs = load_pathway_libraries(ds["gene_names"])

    rows, traj_rows = [], []
    h_banks: dict[str, list[np.ndarray]] = {}
    res_seed0: dict[str, dict] = {}
    c_te_seed0: dict[str, np.ndarray] = {}

    for m in PAPER_MODELS:
        h_banks[m] = []
        for sd in seeds:
            track = (sd == seeds[0]) and (m in ("KKT-MU", "PGD-KKT"))
            res = _fit_one(m, x_tr, k=k_prog, seed=sd, x_val=x_va, track_traj=track)
            h_banks[m].append(res["h_bar"])
            inf = _eval_oos_dispatch(m, res, x_te)
            cm = _eval_c_clustering(inf["c_bar"], y_te, seed=42)
            p_te = inf["c_bar"] / np.maximum(inf["c_bar"].sum(axis=1, keepdims=True), 1e-8)
            intr = h_intrinsic_summary(res["h_bar"], gene_names=ds["gene_names"])
            if sd == seeds[0]:
                res_seed0[m] = res
                c_te_seed0[m] = inf["c_bar"]
                if track and res.get("traj"):
                    for tp in res["traj"]:
                        traj_rows.append({"dataset": dataset_name, "model": m, **tp})
            row = {
                "dataset": dataset_name, "model": m, "seed": sd,
                "fit_mse": res["fit_mse"], "test_mse": inf["test_mse"],
                "test_l2_ari": cm["l2_ari"], "test_leiden_ari": cm["leiden_ari"],
                "test_pur": cm["knn_purity"], "test_l2_nmi": cm["l2_nmi"], "test_l2_sil": cm["l2_sil"],
                "sparsity_lt1pct": round(float(np.mean(p_te < 0.01)), 4),
                "top2_mass": round(float(np.sort(p_te, axis=1)[:, -2:].sum(axis=1).mean()), 4),
                **intr,
                "train_s": res["elapsed_seconds"],
                "infer_s": inf["infer_seconds"],
                "kernel_s": inf["kernel_seconds"],
                "loss_inc_frac": res.get("loss_increase_frac", np.nan),
                "joint_kkt_inc_strict_frac": res.get("joint_kkt_inc_strict_frac", np.nan),
                "w_lin_inc_frac": res.get("w_lin_inc_frac", np.nan),
                "h_inc_frac": res.get("h_inc_frac", np.nan),
                "h_norm_max": res.get("h_norm_max", np.nan),
                "total_backtracks": res.get("total_backtracks", np.nan),
                "nonfinite": res.get("nonfinite_cnt", 0), "min_param": res.get("min_param", np.nan),
            }
            rows.append(row)
            print(
                f"  [{dataset_name} s={sd} | {m:12s}] MSE={row['test_mse']:.4f} Off={row['h_offdiag_cos']:.4f} "
                f"Pur={row['test_pur']} L2ARI={row['test_l2_ari']} Leid={row['test_leiden_ari']} "
                f"inf={row['infer_s']*1000:.1f}ms (kern={row['kernel_s']*1000:.1f}ms)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"{dataset_name}_by_seed.csv", index=False, encoding="utf-8-sig")
    df.groupby("model", sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / f"{dataset_name}_summary.csv", encoding="utf-8-sig")
    pd.DataFrame(traj_rows).to_csv(OUT_DIR / f"{dataset_name}_s2_traj.csv", index=False, encoding="utf-8-sig")

    conf_models = {m: c_te_seed0[m] for m in ("Ortho-NMF", "NNDSVD-Ortho", "Tied-KKT", "scPNMF", "sklearn-CD", "KKT-MU", "NoKKT-MU")}
    _save_stability_ora_confounds(dataset_name, h_banks, res_seed0, conf_models, ds["gene_names"], libs, lib_te, batch_te)

    sub_idx = np.arange(len(y_te))
    if save_repr_cap is not None and len(sub_idx) > save_repr_cap:
        sub_idx = np.sort(np.random.default_rng(42).choice(len(y_te), size=save_repr_cap, replace=False))
    repr_payload = {"y_test": y_te[sub_idx], "gene_names": ds["gene_names"], "lib_size_test": lib_te[sub_idx]}
    if batch_te is not None:
        repr_payload["batch_test"] = batch_te[sub_idx]
    for m_key in ("KKT-MU", "NoKKT-MU", "Tied-KKT", "NNDSVD-Ortho", "Ortho-NMF", "scPNMF", "sklearn-CD"):
        tk = m_key.replace("-", "_")
        repr_payload[f"{tk}_c_test"] = c_te_seed0[m_key][sub_idx]
        repr_payload[f"{tk}_h"] = res_seed0[m_key]["h_bar"]
    np.savez_compressed(OUT_DIR / f"{dataset_name}_repr.npz", **repr_payload)
    del ds, x_tr, x_va, x_te, repr_payload
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  Completed held-out atlas outputs for {dataset_name}.", flush=True)


def run_phase_query_scale() -> None:
    """Genuine PBMC68k held-out scaling benchmark (2k..50k real query cells, dual symmetric end-to-end & kernel clocks)."""
    print("\n=== REAL QUERY SCALING BENCHMARK (PBMC68k 15k train -> up to 50k real query cells) ===", flush=True)
    ds = load_real_dataset("pbmc68k")
    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, x_va = ds["x_log1p"][m_tr], ds["x_log1p"][m_va]
    x_pool = np.ascontiguousarray(ds["x_log1p"][m_te], dtype=np.float32)

    scale_models = ("KKT-MU", "NoKKT-MU", "Tied-KKT", "scPNMF", "NNDSVD-Ortho", "Ortho-NMF", "MU-NMF", "sklearn-CD")
    fitted = {m: _fit_one(m, x_tr, k=16, seed=42, x_val=x_va if m in ("KKT-MU", "NoKKT-MU") else None) for m in scale_models}
    n_grid = (2000, 10000, 25000, 50000)
    perm_pool = np.random.default_rng(2026).permutation(len(x_pool))

    prev_threads = torch.get_num_threads()
    rows = []
    try:
        for dev_name in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
            if dev_name == "cpu":
                torch.set_num_threads(1)
                dev_label = "cpu_1t"
                active_models = scale_models
            else:
                torch.set_num_threads(prev_threads)
                dev_label = "gpu_cuda"
                active_models = tuple(m for m in scale_models if m != "sklearn-CD")

            x_warm = x_pool[:1000].copy()
            for m in active_models:
                _ = _eval_oos_dispatch(m, fitted[m], x_warm, device=dev_name)
            del x_warm
            gc.collect()
            if dev_name == "cuda":
                torch.cuda.empty_cache()

            for n_q in n_grid:
                x_q = np.ascontiguousarray(x_pool[perm_pool[:n_q]], dtype=np.float32)
                for m in active_models:
                    n_rep = 2 if (dev_name == "cpu" and n_q >= 25000 and m == "sklearn-CD") else 3
                    for rep in range(n_rep):
                        out = _eval_oos_dispatch(m, fitted[m], x_q, device=dev_name)
                        rows.append({
                            "device": dev_label, "n_query": n_q, "model": m, "repeat": rep,
                            "train_s": fitted[m]["elapsed_seconds"],
                            "query_s": out["infer_seconds"],
                            "query_ms": round(out["infer_seconds"] * 1000.0, 3),
                            "kernel_s": out["kernel_seconds"],
                            "kernel_ms": round(out["kernel_seconds"] * 1000.0, 3),
                            "query_mse": out["test_mse"],
                        })
                    q_sub = [r["query_ms"] for r in rows[-n_rep:]]
                    k_sub = [r["kernel_ms"] for r in rows[-n_rep:]]
                    print(f"  [{dev_label:8s} N={n_q:5d} | {m:12s}] e2e={np.mean(q_sub):8.2f}ms kern={np.mean(k_sub):8.2f}ms MSE={rows[-1]['query_mse']:.5f}", flush=True)
                del x_q
                gc.collect()
                if dev_name == "cuda":
                    torch.cuda.empty_cache()
    finally:
        torch.set_num_threads(prev_threads)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "query_scaling_metrics.csv", index=False, encoding="utf-8-sig")
    summary = (
        df.groupby(["device", "n_query", "model"], sort=False)
        .agg(
            train_s=("train_s", "mean"),
            query_ms_mean=("query_ms", "mean"),
            query_ms_std=("query_ms", "std"),
            query_s_mean=("query_s", "mean"),
            kernel_ms_mean=("kernel_ms", "mean"),
            kernel_ms_std=("kernel_ms", "std"),
            kernel_s_mean=("kernel_s", "mean"),
            query_mse_mean=("query_mse", "mean"),
        )
        .reset_index()
    )
    for col in ("query_ms_mean", "query_ms_std", "kernel_ms_mean", "kernel_ms_std"):
        summary[col] = summary[col].fillna(0.0).round(3)
    for col in ("query_s_mean", "kernel_s_mean"):
        summary[col] = summary[col].round(5)
    summary["query_mse_mean"] = summary["query_mse_mean"].round(6)
    summary.to_csv(OUT_DIR / "query_scaling_summary.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved query_scaling_metrics.csv ({len(df)} rows) + query_scaling_summary.csv", flush=True)


def run_smoke() -> None:
    """Fast end-to-end smoke check verifying all 10 models, Leiden, vectorized ORA, & dual clocks."""
    print("=== SMOKE CHECK (10 Models: Sim-Overlap + Kang2018 + HCA + PBMC68k + Dual Clocks) ===")
    for ov in (0.0, 1.0):
        sd = generate_simulation("sim_overlap", noise_level=0.35, overlap_level=ov, sim_seed=2, n_cells=400, n_genes=240, n_programs=8)
        for m in PAPER_MODELS:
            r = _fit_one(m, sd["x_obs"], k=8, seed=42, track_traj=(m == "KKT-MU" and ov == 1.0))
            rec = align_and_score_recovery(r["c_bar"], r["h_bar"], sd["x_obs"], sd["c_star"], sd["h_star"])
            print(f"  Sim(ov={ov:.1f}) {m:12s}: eC={rec['e_c']:.3f} eH={rec['e_h']:.3f} Cos={rec['matched_cos_mean']:.3f} dead={r['dead_factors']}", flush=True)

    for ds_name in ("kang2018", "hca", "pbmc68k"):
        ds = load_real_dataset(ds_name)
        libs = load_pathway_libraries(ds["gene_names"])
        n_cls = len(np.unique(ds["y_all"]))
        print(f"  Real {ds_name:8s}: X={ds['x_log1p'].shape} classes={n_cls} libs={ {k: len(v) for k, v in libs.items()} }", flush=True)

    kds = load_real_dataset("kang2018")
    x_sub, x_q, y_q = kds["x_log1p"][:1200], kds["x_log1p"][1200:2000], kds["y_all"][1200:2000]
    for m in ("KKT-MU", "Tied-KKT", "sklearn-CD", "NNDSVD-Ortho", "scPNMF"):
        fit_r = _fit_one(m, x_sub, k=12, seed=42)
        q_r = _eval_oos_dispatch(m, fit_r, x_q, device="cpu")
        cm = _eval_c_clustering(q_r["c_bar"], y_q, seed=42)
        print(
            f"  CPU Query smoke (800 Kang) {m:12s}: e2e={q_r['infer_seconds']*1000:.2f}ms kern={q_r['kernel_seconds']*1000:.2f}ms "
            f"MSE={q_r['test_mse']:.4f} L2ARI={cm['l2_ari']} Leid={cm['leiden_ari']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-1 experiment runner.")
    parser.add_argument(
        "--phase", default="smoke",
        choices=["smoke", "sim", "kang2018", "hca_query", "pbmc68k_query", "query_scale"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "smoke":
        run_smoke()
    elif args.phase == "sim":
        run_phase_sim()
    elif args.phase == "kang2018":
        run_phase_kang2018(args.seeds)
    elif args.phase == "hca_query":
        _run_heldout_atlas("hca", args.seeds, k_prog=16)
    elif args.phase == "pbmc68k_query":
        _run_heldout_atlas("pbmc68k", args.seeds, k_prog=16, save_repr_cap=12000)
    elif args.phase == "query_scale":
        run_phase_query_scale()


if __name__ == "__main__":
    main()
