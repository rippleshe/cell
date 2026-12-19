"""Comprehensive fair-baseline audit & full-strength benchmark suite.

Parts (fast, RAM-safe for 16 GB host / 6 GB avail, sequential RTX 4050 CUDA + joblib CPU parallelism):
  --part ae         : Fix NN-AE & NN-AE-Ortho (anchor_steps=60, unified 0.5/B sum MSE), compare anc=0 vs anc=60,
                      and surgically refresh affected CSVs (upgrade_baselines, baron, norman, nb_scsim, traj, msigdb).
  --part ridge_conv : Widen Ridge-Clip grid (0.1..30000 via single eigh), check NNDSVD-Ortho & sklearn-CD at max_iter=1500
                      in parallel on CPU cores, and refresh Ridge-Clip rows where applicable.
  --part scpnmf_pca : Audit scPNMF Euc(500 vs 2000), KL(2000), Euc+basisSelect, plus mean-centered PCA vs uncentered SVD.
  --part cnmf       : Real Kotliar et al. (eLife 2019) consensus NMF on unit-variance raw counts (parallel joblib CD)
                      paired apples-to-apples with KKT-MU on the exact same unit-variance raw counts (NB-scsim + Kang2018).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd
import warnings

from paper1_data import DATA_DIR, generate_simulation, l1_normalize_ch, load_kang_doublets, load_real_dataset
from paper1_kkt_and_baselines import (
    _compute_train_scalar,
    _eval_kang_bundle,
    _multi_res_leiden_best,
    eval_transfer_diagnostics,
    fit_nn_ae_baseline,
    fit_nn_ae_ortho_baseline,
    fit_ridge_clip_from_nmf,
    infer_kkt_fixed_steps_zerosync,
    infer_linear_clip_oos,
)
from paper1_metrics import (
    align_and_score_recovery,
    build_count_level_mixtures,
    evaluate_coactivation_metrics,
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    stability_across_runs,
)
from paper1_models import (
    _chunked_recon_mse,
    _scale_match_init_fast,
    fit_kkt_anchored_ch,
    fit_nmf_family,
    fit_scpnmf_baseline,
    select_scpnmf_bases,
)
from paper1_non_immune import _eval_norman_combinatorial
from paper1_realistic_sims import (
    HALLMARK_12,
    _score_common,
    gen_msigdb_semisynth,
    gen_nb_scsim,
    gen_trajectory_corr,
    load_hallmark_libs_and_universe,
)
from paper1_run import _eval_c_clustering

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "paper1"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ORTHO_BETA = 0.35


def _replace_rows(csv_path: Path, df_new: pd.DataFrame, match_fn) -> pd.DataFrame:
    df_old = pd.read_csv(csv_path)
    out = pd.concat([df_old[~match_fn(df_old)], df_new], ignore_index=True)
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return out


# =============================================================================
# PART A: FAIR NN-AE / NN-AE-ORTHO (anchor_steps=60, unified 0.5/B sum MSE)
# =============================================================================
def run_part_ae() -> None:
    print("\n=== [PART A] FAIR NN-AE / NN-AE-ORTHO (anchor_steps=60, unified 0.5/B sum MSE) ===", flush=True)
    ae_mods = ("NN-AE", "NN-AE-Ortho")
    audit_rows = []

    # 1. Sim-Overlap ov=1.0 & ov=1.5 (10 seeds)
    up_rows = []
    for ov in (1.0, 1.5):
        for sd in range(100, 110):
            s = generate_simulation("sim_overlap", noise_level=0.45, overlap_level=ov, sim_seed=sd)
            p = np.random.default_rng(sd + 1000).permutation(len(s["x_obs"]))
            ntr = int(0.70 * len(p))
            x_tr, x_te, c_te_st = s["x_obs"][p[:ntr]], s["x_obs"][p[ntr:]], s["c_star"][p[ntr:]]
            for m in ae_mods:
                fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                    x_tr, None, latent_dim=12, anchor_steps=60, epochs=80, batch_size=256, lr=2e-3, seed=sd
                )
                inf = infer_linear_clip_oos(fr, x_te)
                rec = align_and_score_recovery(inf["c_bar"], fr["h_bar"], x_te, c_te_st, s["h_star"])
                up_rows.append({
                    "dataset": f"sim_ov{ov}", "model": m, "seed": sd,
                    "e_h": rec["e_h"], "e_c_oos": rec["e_c"], "cos_mean": rec["matched_cos_mean"],
                    "cos_min": rec["matched_cos_min"], "offdiag_cos": rec["offdiag_cross_cos"],
                    "test_mse": inf["test_mse"], "train_s": fr["elapsed_seconds"],
                })
        sub = [r for r in up_rows if r["dataset"] == f"sim_ov{ov}"]
        for m in ae_mods:
            sm = [r for r in sub if r["model"] == m]
            col = np.mean([r["cos_min"] < 0.80 for r in sm])
            eh = np.mean([r["e_h"] for r in sm])
            ec = np.mean([r["e_c_oos"] for r in sm])
            audit_rows.append({"suite": f"sim_ov{ov}", "model": f"{m} (anc=60)", "e_h": round(eh, 4), "e_c_oos": round(ec, 4), "collapse_rate": round(float(col), 4)})
            print(f"  [sim_ov{ov} | {m:11s}] eH={eh:.4f} eC_oos={ec:.4f} col={col:.0%}", flush=True)

    # 2. NB-scsim, Trajectory-Corr, MSigDB-SemiSynth (5 seeds)
    _, universe, libs_hm = load_hallmark_libs_and_universe()
    hm_idx = libs_hm["Hallmark"]
    planted_set = set(HALLMARK_12)
    seeds_nb = (100, 101, 102, 103, 104)

    # NB-scsim
    nb_rows = []
    for sd in seeds_nb:
        sim = gen_nb_scsim(seed=sd)
        p = np.random.default_rng(sd + 500).permutation(len(sim["x_sng"]))
        ntr = int(0.70 * len(p))
        x_tr, x_te, c_te_st = sim["x_sng"][p[:ntr]], sim["x_sng"][p[ntr:]], sim["c_star"][p[ntr:]]
        ab, ap, k = sim["act_bin"][p[ntr:]], sim["act_phi"][p[ntr:]], sim["k_true"]
        for m in ae_mods:
            fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                x_tr, None, latent_dim=k, anchor_steps=60, epochs=70, batch_size=256, lr=3e-3, seed=sd
            )
            ite = infer_linear_clip_oos(fr, x_te)
            idb = infer_linear_clip_oos(fr, sim["x_dbl"])
            sc = _score_common({"is_pca": False, "h_bar": fr["h_bar"], "c_te": ite["c_bar"]}, c_te_st, sim["h_star"])
            act_auc = float(roc_auc_score(ab, sc["c_aligned"][:, -1]))
            act_r = float(np.corrcoef(ap, sc["c_aligned"][:, -1])[0, 1])
            g_auc = float(np.mean([roc_auc_score(sim["h_de_mask"][j], sc["h_score"][j]) for j in range(k)]))
            def _ek(mat):
                pr = np.maximum(mat, 0.0); pr = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8)
                return 1.0 / np.maximum(np.sum(pr * pr, axis=1), 1e-8)
            dbl_auc = float(roc_auc_score(np.concatenate([np.zeros(len(ite["c_bar"])), np.ones(len(idb["c_bar"]))]), np.concatenate([_ek(ite["c_bar"]), _ek(idb["c_bar"])])))
            nb_rows.append({
                "suite": "nb_scsim", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"], "c_pearson_mean": sc["c_pearson_mean"],
                "offdiag_cos": sc["offdiag_cos"], "gene_de_auc": round(g_auc, 4),
                "act_auc": round(act_auc, 4), "act_r": round(act_r, 4), "dbl_auc": round(dbl_auc, 4),
            })
    df_nb = _replace_rows(OUT_DIR / "sim_nb_scsim_metrics.csv", pd.DataFrame(nb_rows), lambda d: d["model"].isin(ae_mods))
    g = df_nb.groupby("model", sort=False)
    su = g.mean(numeric_only=True).round(4); su["cos_min_med"] = g["cos_min"].median().round(4)
    su["collapse_rate"] = g["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    su.to_csv(OUT_DIR / "sim_nb_scsim_summary.csv", encoding="utf-8-sig")
    for m in ae_mods:
        r = su.loc[m]
        audit_rows.append({"suite": "nb_scsim", "model": f"{m} (anc=60)", "e_h": r.e_h, "e_c_oos": r.e_c_oos, "collapse_rate": r.collapse_rate, "act_auc": r.act_auc, "dbl_auc": r.dbl_auc})
        print(f"  [nb_scsim | {m:11s}] eH={r.e_h:.4f} eC={r.e_c_oos:.4f} act={r.act_auc:.4f} dbl={r.dbl_auc:.4f} col={r.collapse_rate:.0%}", flush=True)

    # Trajectory-Corr
    t_rows = []
    for sd in seeds_nb:
        sim = gen_trajectory_corr(seed=sd)
        p = np.random.default_rng(sd + 700).permutation(len(sim["x_obs"]))
        ntr = int(0.70 * len(p))
        x_tr, x_te, c_te_st, t_te = sim["x_obs"][p[:ntr]], sim["x_obs"][p[ntr:]], sim["c_star"][p[ntr:]], sim["t"][p[ntr:]]
        for m in ae_mods:
            fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                x_tr, None, latent_dim=10, anchor_steps=60, epochs=70, batch_size=256, lr=3e-3, seed=sd
            )
            ite = infer_linear_clip_oos(fr, x_te)
            sc = _score_common({"is_pca": False, "h_bar": fr["h_bar"], "c_te": ite["c_bar"]}, c_te_st, sim["h_star"])
            er = float(np.corrcoef(sc["c_aligned"][:, 6], sc["c_aligned"][:, 7])[0, 1])
            tr_ = float(np.corrcoef(c_te_st[:, 6], c_te_st[:, 7])[0, 1])
            wr = [float(np.corrcoef(c_te_st[:, j], sc["c_aligned"][:, j])[0, 1]) for j in range(6)]
            trmax = max(abs(float(np.corrcoef(t_te, sc["c_aligned"][:, j])[0, 1])) for j in range(6))
            t_rows.append({
                "suite": "trajectory_corr", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"], "wave_r_mean": round(float(np.mean(wr)), 4),
                "c_pearson_mean": sc["c_pearson_mean"], "rho_true": round(tr_, 4), "rho_est": round(er, 4),
                "rho_abs_err": round(abs(er - tr_), 4), "t_r_max": round(trmax, 4), "offdiag_cos": sc["offdiag_cos"],
            })
    df_t = _replace_rows(OUT_DIR / "sim_trajectory_metrics.csv", pd.DataFrame(t_rows), lambda d: d["model"].isin(ae_mods))
    g = df_t.groupby("model", sort=False)
    su = g.mean(numeric_only=True).round(4); su["cos_min_med"] = g["cos_min"].median().round(4)
    su["collapse_rate"] = g["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    su.to_csv(OUT_DIR / "sim_trajectory_summary.csv", encoding="utf-8-sig")
    for m in ae_mods:
        r = su.loc[m]
        print(f"  [traj     | {m:11s}] eH={r.e_h:.4f} wave_r={r.wave_r_mean:.4f} gram={r.gram_err:.4f} rho_err={r.rho_abs_err:.4f}", flush=True)

    # MSigDB-SemiSynth
    m_rows = []
    ora_sets = {}
    for sd in seeds_nb:
        sim = gen_msigdb_semisynth(universe, hm_idx, seed=sd)
        p = np.random.default_rng(sd + 900).permutation(len(sim["x_obs"]))
        ntr = int(0.70 * len(p))
        x_tr, x_te, c_te_st = sim["x_obs"][p[:ntr]], sim["x_obs"][p[ntr:]], sim["c_star"][p[ntr:]]
        k = sim["k_true"]
        for m in ae_mods:
            fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                x_tr, None, latent_dim=k, anchor_steps=60, epochs=70, batch_size=256, lr=3e-3, seed=sd
            )
            ite = infer_linear_clip_oos(fr, x_te)
            sc = _score_common({"is_pca": False, "h_bar": fr["h_bar"], "c_te": ite["c_bar"]}, c_te_st, sim["h_star"])
            df_o = run_traceable_ora(sc["h_aligned"], sim["gene_names"], libs_hm, top_l=60, q_thresh=0.05)
            t1 = 0; st_terms = set()
            if len(df_o):
                st_terms = set(df_o["term"].astype(str).tolist())
                for j in range(k):
                    sub = df_o[df_o["program"] == j].sort_values("q_value")
                    if len(sub) and str(sub.iloc[0]["term"]) == HALLMARK_12[j]:
                        t1 += 1
            tp, fp = len(st_terms & planted_set), len(st_terms - planted_set)
            pr = tp / max(tp + fp, 1); rc = tp / float(k)
            ora_sets.setdefault(m, []).append(st_terms)
            m_rows.append({
                "suite": "msigdb_semisynth", "seed": sd, "model": m, "zero_frac": sim["zero_frac"],
                "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_mean": sc["cos_mean"], "cos_min": sc["cos_min"],
                "gram_err": sc["gram_err"], "c_corr_err": sc["c_corr_err"], "c_pearson_mean": sc["c_pearson_mean"],
                "offdiag_cos": sc["offdiag_cos"], "top1_exact_rate": round(t1 / float(k), 4),
                "planted_recall": round(rc, 4), "ora_fp_terms": fp,
                "ora_f1": round(2 * pr * rc / max(pr + rc, 1e-12), 4), "ora_total_uniq": len(st_terms),
            })
    df_m = _replace_rows(OUT_DIR / "sim_msigdb_metrics.csv", pd.DataFrame(m_rows), lambda d: d["model"].isin(ae_mods))
    old_sum = pd.read_csv(OUT_DIR / "sim_msigdb_summary.csv").set_index("model")
    j_map = {m: float(old_sum.loc[m, "ora_seed_jacc"]) for m in old_sum.index}
    for m, sl in ora_sets.items():
        js = [len(sl[i] & sl[j]) / max(len(sl[i] | sl[j]), 1) for i in range(len(sl)) for j in range(i + 1, len(sl))]
        j_map[m] = round(float(np.mean(js)), 4)
    g = df_m.groupby("model", sort=False)
    su = g.mean(numeric_only=True).round(4); su["cos_min_med"] = g["cos_min"].median().round(4)
    su["collapse_rate"] = g["cos_min"].apply(lambda s: round(float((s < 0.80).mean()), 4))
    su["ora_seed_jacc"] = [j_map[m] for m in su.index]
    su.to_csv(OUT_DIR / "sim_msigdb_summary.csv", encoding="utf-8-sig")
    for m in ae_mods:
        r = su.loc[m]
        audit_rows.append({"suite": "msigdb", "model": f"{m} (anc=60)", "e_h": r.e_h, "e_c_oos": r.e_c_oos, "collapse_rate": r.collapse_rate, "top1": r.top1_exact_rate, "ora_f1": r.ora_f1})
        print(f"  [msigdb   | {m:11s}] eH={r.e_h:.4f} eC={r.e_c_oos:.4f} top1={r.top1_exact_rate:.3f} col={r.collapse_rate:.0%} jacc={r.ora_seed_jacc:.3f}", flush=True)

    # 3. Real datasets: Kang2018, HCA, PBMC68k, Baron2016, Norman2019 (3 seeds)
    up_ora = []
    for ds_name, k_prog in [("kang2018", 12), ("hca", 16), ("pbmc68k", 16)]:
        ds = load_real_dataset(ds_name, load_counts=(ds_name == "kang2018"))
        libs = load_pathway_libraries(ds["gene_names"])
        mt, mv, mte = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, y_tr, x_va, x_te, y_te = ds["x_log1p"][mt], ds["y_all"][mt], ds["x_log1p"][mv], ds["x_log1p"][mte], ds["y_all"][mte]
        if ds_name == "kang2018":
            dbl = load_kang_doublets(); s_tr, s_te = ds["stim"][mt], ds["stim"][mte]; x_dbl = dbl["x_log1p"]
            x_mix, ma, mb = build_count_level_mixtures(ds["counts"][mte], y_te, s_te, n_mix=1000, seed=42)
        for sd in (42, 43, 44):
            for m in ae_mods:
                fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                    x_tr, x_va, latent_dim=k_prog, anchor_steps=60, epochs=60, batch_size=512, lr=2e-3, seed=sd
                )
                ite = infer_linear_clip_oos(fr, x_te)
                if ds_name == "kang2018":
                    idb = infer_linear_clip_oos(fr, x_dbl); imx = infer_linear_clip_oos(fr, x_mix)
                    st = _eval_kang_bundle(fr["c_bar"], y_tr, s_tr, ite["c_bar"], y_te, s_te, idb["c_bar"], imx["c_bar"], ma, mb, fr["h_bar"], ds["gene_names"])
                    up_rows.append({"dataset": ds_name, "model": m, "seed": sd, "test_mse": ite["test_mse"], "train_s": fr["elapsed_seconds"], **st})
                else:
                    intr = h_intrinsic_summary(fr["h_bar"], gene_names=ds["gene_names"])
                    td = eval_transfer_diagnostics(fr["c_bar"], y_tr, ite["c_bar"], y_te, eval_multires=(ds_name == "hca"))
                    if ds_name == "pbmc68k":
                        sub = np.random.default_rng(42).choice(len(y_te), 8000, replace=False)
                        zs = ite["c_bar"][sub]; zs = zs / np.maximum(np.linalg.norm(zs, axis=1, keepdims=True), 1e-12)
                        bi, br, bn = _multi_res_leiden_best(zs, y_te[sub])
                        td.update({"leiden_best_ari": bi, "leiden_best_res": br, "leiden_best_n_clusters": bn})
                    up_rows.append({"dataset": ds_name, "model": m, "seed": sd, "test_mse": ite["test_mse"], "train_s": fr["elapsed_seconds"], **intr, **td})
                dfo = run_traceable_ora(fr["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
                up_ora.append({"dataset": ds_name, "model": m, "seed": sd, "enriched_programs": int(dfo["program"].nunique()) if len(dfo) else 0,
                               "total_hits": len(dfo), "unique_terms": int(dfo["term"].nunique()) if len(dfo) else 0,
                               "dup_ratio": round(len(dfo) / max(int(dfo["term"].nunique()) if len(dfo) else 1, 1), 3)})
        print(f"  [{ds_name}] NN-AE/NN-AE-Ortho refreshed.", flush=True)
        del ds, x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()

    df_up = _replace_rows(OUT_DIR / "upgrade_baselines_by_seed.csv", pd.DataFrame(up_rows), lambda d: d["model"].isin(ae_mods))
    df_up.groupby(["dataset", "model"], sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / "upgrade_baselines_summary.csv", encoding="utf-8-sig")
    df_uo = _replace_rows(OUT_DIR / "upgrade_ora_3seed_by_seed.csv", pd.DataFrame(up_ora), lambda d: (d["dataset"].isin(["kang2018", "hca", "pbmc68k"])) & (d["model"].isin(ae_mods)))
    oa = df_uo.groupby(["dataset", "model"], sort=False)[["enriched_programs", "total_hits", "unique_terms", "dup_ratio"]].agg(["mean", "std"]).round(2)
    oa.columns = [f"{a}_{b}" for a, b in oa.columns]; oa.to_csv(OUT_DIR / "upgrade_ora_3seed_summary.csv", encoding="utf-8-sig")

    for ds_name, is_norman in [("baron2016", False), ("norman2019", True)]:
        ds = load_real_dataset(ds_name)
        libs = load_pathway_libraries(ds["gene_names"])
        man = json.loads((DATA_DIR / ds_name / "manifest.json").read_text(encoding="utf-8"))
        mt, mv, mte = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, y_tr, x_va, x_te, y_te = ds["x_log1p"][mt], ds["y_all"][mt], ds["x_log1p"][mv], ds["x_log1p"][mte], ds["y_all"][mte]
        rows, orows, hb = [], [], {}
        for sd in (42, 43, 44):
            for m in ae_mods:
                fr = (fit_nn_ae_baseline if m == "NN-AE" else fit_nn_ae_ortho_baseline)(
                    x_tr, x_va, latent_dim=16, anchor_steps=60, epochs=60, batch_size=512, lr=2e-3, seed=sd
                )
                hb.setdefault(m, []).append(fr["h_bar"])
                ite = infer_linear_clip_oos(fr, x_te)
                intr = h_intrinsic_summary(fr["h_bar"], gene_names=ds["gene_names"])
                r = {"dataset": ds_name, "model": m, "seed": sd, "test_mse": ite["test_mse"], "train_s": fr["elapsed_seconds"], **intr}
                if is_norman:
                    r.update(_eval_norman_combinatorial(fr["c_bar"], y_tr, ite["c_bar"], y_te, man))
                    kc = ["ctrl"] + man["single_perts"]
                    r.update(eval_transfer_diagnostics(fr["c_bar"][np.isin(y_tr, kc)], y_tr[np.isin(y_tr, kc)], ite["c_bar"][np.isin(y_te, kc)], y_te[np.isin(y_te, kc)], eval_multires=False))
                else:
                    r.update(_eval_c_clustering(ite["c_bar"], y_te, seed=42))
                    r.update(eval_transfer_diagnostics(fr["c_bar"], y_tr, ite["c_bar"], y_te, eval_multires=True))
                rows.append(r)
                dfo = run_traceable_ora(fr["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
                orows.append({"dataset": ds_name, "model": m, "seed": sd, "enriched_programs": int(dfo["program"].nunique()) if len(dfo) else 0,
                              "total_hits": len(dfo), "unique_terms": int(dfo["term"].nunique()) if len(dfo) else 0,
                              "dup_ratio": round(len(dfo) / max(int(dfo["term"].nunique()) if len(dfo) else 1, 1), 3)})
        df_b = _replace_rows(OUT_DIR / f"{ds_name}_by_seed.csv", pd.DataFrame(rows), lambda d: d["model"].isin(ae_mods))
        df_b.groupby("model", sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / f"{ds_name}_summary.csv", encoding="utf-8-sig")
        df_ob = _replace_rows(OUT_DIR / f"{ds_name}_ora_by_seed.csv", pd.DataFrame(orows), lambda d: d["model"].isin(ae_mods))
        oa = df_ob.groupby("model", sort=False)[["enriched_programs", "total_hits", "unique_terms", "dup_ratio"]].agg(["mean", "std"]).round(2)
        oa.columns = [f"{a}_{b}" for a, b in oa.columns]; oa.to_csv(OUT_DIR / f"{ds_name}_ora_summary.csv", encoding="utf-8-sig")
        st_b = [{"dataset": ds_name, "model": m, "pair_cos_mean": stability_across_runs(hb[m], top_ls=(50,), n_perm_null=10)["pair_cos_mean"],
                 "jacc50_mean": stability_across_runs(hb[m], top_ls=(50,), n_perm_null=10)["jacc_mean_by_l"][50]} for m in ae_mods]
        _replace_rows(OUT_DIR / f"{ds_name}_stability.csv", pd.DataFrame(st_b), lambda d: d["model"].isin(ae_mods))
        print(f"  [{ds_name}] NN-AE/NN-AE-Ortho refreshed.", flush=True)
        del ds, x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()

    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "audit_nnae_fairness.csv", index=False, encoding="utf-8-sig")
    print("  [OK] Saved audit_nnae_fairness.csv & refreshed all NN-AE rows.", flush=True)


# =============================================================================
# PART B: WIDENED RIDGE-CLIP GRID + NNDSVD/SKLEARN-CD CONVERGENCE (max_iter=1500)
# =============================================================================
def _fit_sk_worker(ds_name: str, x_tr: np.ndarray, x_te: np.ndarray, k: int, max_iter: int, seed: int) -> dict:
    t0 = time.perf_counter()
    nmf = NMF(n_components=k, init="nndsvda", solver="cd", max_iter=max_iter, tol=1e-4, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_tr = np.asarray(nmf.fit_transform(x_tr), dtype=np.float32)
    h_raw = np.asarray(nmf.components_, dtype=np.float32)
    t_tr = round(time.perf_counter() - t0, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        c_te = np.asarray(nmf.transform(x_te), dtype=np.float32)
    cb_te, hb, _ = l1_normalize_ch(c_te, h_raw)
    cb_tr, _, _ = l1_normalize_ch(c_tr, h_raw)
    return {
        "dataset": ds_name, "model": f"sklearn-CD (max={max_iter})", "max_iter": max_iter,
        "rounds_run": int(nmf.n_iter_), "converged": bool(nmf.n_iter_ < max_iter),
        "test_mse": round(_chunked_recon_mse(cb_te, hb, x_te), 6), "train_s": t_tr,
        "c_bar_tr": cb_tr, "c_bar_te": cb_te, "h_bar": hb,
    }


def run_part_ridge_conv() -> None:
    print("\n=== [PART B] WIDENED RIDGE-CLIP GRID & NNDSVD / SKLEARN-CD max_iter=1500 CONVERGENCE ===", flush=True)
    rows = []
    ridge_up_rows = []
    sk_jobs = []
    meta_cache = {}

    for ds_name, k_prog in [("kang2018", 12), ("hca", 16), ("pbmc68k", 16), ("baron2016", 16)]:
        ds = load_real_dataset(ds_name, load_counts=(ds_name == "kang2018"))
        mt, mv, mte = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
        x_tr, y_tr, x_va, x_te, y_te = ds["x_log1p"][mt], ds["y_all"][mt], ds["x_log1p"][mv], ds["x_log1p"][mte], ds["y_all"][mte]
        # 1. NNDSVD-Ortho max_rounds=500 vs 1500 + Ridge-Clip widened grid
        n500 = fit_nmf_family(x_tr, latent_dim=k_prog, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=42)
        n1500 = fit_nmf_family(x_tr, latent_dim=k_prog, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=1500, min_rounds=250, seed=42)
        r_old = fit_ridge_clip_from_nmf(x_tr, x_va, n500, lambdas=(0.1, 1.0, 10.0, 100.0))
        r_new = fit_ridge_clip_from_nmf(x_tr, x_va, n500)  # widened 0.1..30000
        it_o = infer_linear_clip_oos(r_old, x_te)
        it_n = infer_linear_clip_oos(r_new, x_te)
        wt5, st5 = _compute_train_scalar(x_tr, n500["h_raw"], DEV)
        wt15, st15 = _compute_train_scalar(x_tr, n1500["h_raw"], DEV)
        i5 = infer_kkt_fixed_steps_zerosync(x_te, n500["h_raw"], wt5, 50, DEV, True, st5)
        i15 = infer_kkt_fixed_steps_zerosync(x_te, n1500["h_raw"], wt15, 50, DEV, True, st15)

        extra_n5, extra_n15, extra_ro, extra_rn = "", "", "", ""
        if ds_name == "kang2018":
            dbl = load_kang_doublets(); s_tr, s_te = ds["stim"][mt], ds["stim"][mte]
            x_mix, ma, mb = build_count_level_mixtures(ds["counts"][mte], y_te, s_te, n_mix=1000, seed=42)
            def _kb(cb_tr, cb_te, c_dbl, c_mx, hb):
                co = evaluate_coactivation_metrics(cb_tr, y_tr, s_tr, cb_te, y_te, s_te, c_dbl, c_mx, ma, mb)["metrics"]
                return f"IFN={co['ifn_auc']:.4f} eta2={co['ifn_ct_eta2']:.4f} marg={co['ctrl_lin_margin']:.4f}"
            extra_n5 = _kb(n500["c_bar"], i5["c_bar"], infer_kkt_fixed_steps_zerosync(dbl["x_log1p"], n500["h_raw"], wt5, 50, DEV, True, st5)["c_bar"], infer_kkt_fixed_steps_zerosync(x_mix, n500["h_raw"], wt5, 50, DEV, True, st5)["c_bar"], n500["h_bar"])
            extra_n15 = _kb(n1500["c_bar"], i15["c_bar"], infer_kkt_fixed_steps_zerosync(dbl["x_log1p"], n1500["h_raw"], wt15, 50, DEV, True, st15)["c_bar"], infer_kkt_fixed_steps_zerosync(x_mix, n1500["h_raw"], wt15, 50, DEV, True, st15)["c_bar"], n1500["h_bar"])
            extra_ro = _kb(r_old["c_bar"], it_o["c_bar"], infer_linear_clip_oos(r_old, dbl["x_log1p"])["c_bar"], infer_linear_clip_oos(r_old, x_mix)["c_bar"], r_old["h_bar"])
            extra_rn = _kb(r_new["c_bar"], it_n["c_bar"], infer_linear_clip_oos(r_new, dbl["x_log1p"])["c_bar"], infer_linear_clip_oos(r_new, x_mix)["c_bar"], r_new["h_bar"])
            meta_cache[ds_name] = (y_tr, y_te, s_tr, s_te, dbl["x_log1p"], x_mix, ma, mb)
        else:
            meta_cache[ds_name] = (y_tr, y_te)
            if ds_name == "baron2016":
                extra_n5 = f"ARI={_eval_c_clustering(i5['c_bar'], y_te, eval_leiden=False)['l2_ari']:.4f}"
                extra_n15 = f"ARI={_eval_c_clustering(i15['c_bar'], y_te, eval_leiden=False)['l2_ari']:.4f}"
                extra_ro = f"ARI={_eval_c_clustering(it_o['c_bar'], y_te, eval_leiden=False)['l2_ari']:.4f}"
                extra_rn = f"ARI={_eval_c_clustering(it_n['c_bar'], y_te, eval_leiden=False)['l2_ari']:.4f}"

        for lbl, rr, cv, mse, ts, ex, bl in [
            ("NNDSVD-Ortho (max=500)", n500["rounds_run"], n500["rounds_run"] < 500, i5["test_mse"], n500["elapsed_seconds"], extra_n5, None),
            ("NNDSVD-Ortho (max=1500)", n1500["rounds_run"], n1500["rounds_run"] < 1500, i15["test_mse"], n1500["elapsed_seconds"], extra_n15, None),
            ("Ridge-Clip (<=100)", 1, True, it_o["test_mse"], r_old["elapsed_seconds"], extra_ro, r_old["best_lambda"]),
            ("Ridge-Clip (<=30000)", 1, True, it_n["test_mse"], r_new["elapsed_seconds"], extra_rn, r_new["best_lambda"]),
        ]:
            rows.append({"dataset": ds_name, "model": lbl, "rounds_run": rr, "converged": cv, "best_lambda": bl, "test_mse": mse, "train_s": ts, "notes": ex})
            print(f"  [{ds_name:9s} | {lbl:24s}] r={rr:4d} conv={str(cv):5s} lam={str(bl):7s} mse={mse:.5f} {ex}", flush=True)
        # Queue sklearn-CD max_iter=1500 (on CPU, run in parallel across 4 cores!)
        sk_jobs.append((ds_name, x_tr.copy(), x_te.copy(), k_prog, 1500, 42))
        del ds, x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()

    print("  Launching 4 parallel CPU sklearn-CD (max_iter=1500) fits...", flush=True)
    sk_res = Parallel(n_jobs=4, backend="loky")(delayed(_fit_sk_worker)(*job) for job in sk_jobs)
    for res in sk_res:
        dn = res["dataset"]
        ex = ""
        if dn == "baron2016":
            y_tr, y_te = meta_cache[dn]
            ex = f"ARI={_eval_c_clustering(res['c_bar_te'], y_te, eval_leiden=False)['l2_ari']:.4f}"
        elif dn == "kang2018":
            ex = "ref_s42_max1500"
        rows.append({"dataset": dn, "model": res["model"], "rounds_run": res["rounds_run"], "converged": res["converged"],
                     "best_lambda": None, "test_mse": res["test_mse"], "train_s": res["train_s"], "notes": ex})
        print(f"  [{dn:9s} | {res['model']:24s}] r={res['rounds_run']:4d} conv={str(res['converged']):5s} mse={res['test_mse']:.5f} t={res['train_s']:.1f}s {ex}", flush=True)

    # Also test NB-scsim s=100 Ridge lambda & sklearn-CD convergence
    sim = gen_nb_scsim(seed=100)
    p = np.random.default_rng(600).permutation(len(sim["x_sng"])); ntr = int(0.70 * len(p))
    x_tr, x_te = sim["x_sng"][p[:ntr]], sim["x_sng"][p[ntr:]]
    n500 = fit_nmf_family(x_tr, latent_dim=14, ortho_beta=ORTHO_BETA, init_mode="nndsvd", max_rounds=500, min_rounds=250, seed=100)
    rn = fit_ridge_clip_from_nmf(x_tr, None, n500)
    sk_nb = _fit_sk_worker("nb_scsim_s100", x_tr, x_te, 14, 1500, 100)
    rows.append({"dataset": "nb_scsim_s100", "model": "NNDSVD-Ortho (max=500)", "rounds_run": n500["rounds_run"], "converged": n500["rounds_run"] < 500, "best_lambda": None, "test_mse": None, "train_s": n500["elapsed_seconds"], "notes": ""})
    rows.append({"dataset": "nb_scsim_s100", "model": "Ridge-Clip (<=30000)", "rounds_run": 1, "converged": True, "best_lambda": rn["best_lambda"], "test_mse": infer_linear_clip_oos(rn, x_te)["test_mse"], "train_s": rn["elapsed_seconds"], "notes": ""})
    rows.append({"dataset": "nb_scsim_s100", "model": sk_nb["model"], "rounds_run": sk_nb["rounds_run"], "converged": sk_nb["converged"], "best_lambda": None, "test_mse": sk_nb["test_mse"], "train_s": sk_nb["train_s"], "notes": ""})
    print(f"  [nb_scsim  | Ridge<=30000 lam={rn['best_lambda']}, NNDSVD r={n500['rounds_run']}, CD r={sk_nb['rounds_run']} conv={sk_nb['converged']}]", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "audit_ridge_and_convergence.csv", index=False, encoding="utf-8-sig")
    print("  [OK] Saved audit_ridge_and_convergence.csv.", flush=True)


# =============================================================================
# PART C: scPNMF FULL AUDIT (Euc 500 vs 2000, KL 2000, basisSelect) + CENTERED PCA
# =============================================================================
def run_part_scpnmf_pca() -> None:
    print("\n=== [PART C] scPNMF (Euc 500/2000, KL 2000, basisSelect) & CENTERED PCA ===", flush=True)
    s_rows = []

    # 1. Kang2018 & Baron2016
    for ds_name, k_prog in [("kang2018", 12), ("baron2016", 16)]:
        ds = load_real_dataset(ds_name, load_counts=(ds_name == "kang2018"))
        mt, mte = ds["split"] == "train", ds["split"] == "test"
        x_tr, y_tr, x_te, y_te = ds["x_log1p"][mt], ds["y_all"][mt], ds["x_log1p"][mte], ds["y_all"][mte]
        lib_tr = ds["lib_size"][mt]
        if ds_name == "kang2018":
            dbl = load_kang_doublets(); s_tr, s_te = ds["stim"][mt], ds["stim"][mte]; x_dbl = dbl["x_log1p"]
            x_mix, ma, mb = build_count_level_mixtures(ds["counts"][mte], y_te, s_te, n_mix=1000, seed=42)

        for lbl, mode, mit, do_bs in [
            ("scPNMF-Euc (500)", "euc", 500, False),
            ("scPNMF-Euc (2000)", "euc", 2000, False),
            ("scPNMF-Euc+basisSel", "euc", 2000, True),
            ("scPNMF-KL (2000)", "kl", 2000, False),
            ("scPNMF-KL+basisSel", "kl", 2000, True),
        ]:
            fr = fit_scpnmf_baseline(x_tr, latent_dim=k_prog, max_iter=mit, tol=1e-4, loss_mode=mode, seed=42)
            w = fr["w_proj"]; h_raw = fr["h_raw"]
            n_kept = k_prog
            if do_bs:
                keep = select_scpnmf_bases(x_tr @ w, lib_tr, corr_thresh=0.70, bic_delta=0.0)
                w = w[:, keep]; h_raw = h_raw[keep, :]; n_kept = int(keep.sum())
            c_tr, h_bar, _ = l1_normalize_ch((x_tr @ w).astype(np.float32), h_raw)
            c_te, _, _ = l1_normalize_ch((x_te @ w).astype(np.float32), h_raw)
            mse_te = round(_chunked_recon_mse(c_te, h_bar, x_te), 5)
            # Median |depth spearman|
            from scipy.stats import spearmanr
            lib_te = ds["lib_size"][mte]
            d_med = float(np.median([abs(spearmanr(c_te[:, j], lib_te).statistic) for j in range(n_kept)]))
            r = {
                "dataset": ds_name, "variant": lbl, "k_kept": n_kept,
                "rounds_run": fr["rounds_run"], "converged": fr["converged"], "final_rel": fr["final_rel"],
                "test_mse": mse_te, "depth_rho_med": round(d_med, 4), "train_s": fr["elapsed_seconds"],
            }
            if ds_name == "kang2018":
                c_dbl, _, _ = l1_normalize_ch((x_dbl @ w).astype(np.float32), h_raw)
                c_mx, _, _ = l1_normalize_ch((x_mix @ w).astype(np.float32), h_raw)
                st = _eval_kang_bundle(c_tr, y_tr, s_tr, c_te, y_te, s_te, c_dbl, c_mx, ma, mb, h_bar, ds["gene_names"])
                r.update({"ifn_auc": st["ifn_auc"], "ifn_ct_eta2": st["ifn_ct_eta2"], "within_stim_eta2": st["ifn_within_stim_eta2"],
                          "ctrl_margin": st["ctrl_lin_margin"], "dbl_auc": st["dbl_auc"], "leiden_best": st["leiden_best_ari"]})
            else:
                cm = _eval_c_clustering(c_te, y_te, seed=42)
                td = eval_transfer_diagnostics(c_tr, y_tr, c_te, y_te, eval_multires=False)
                r.update({"l2_ari": cm["l2_ari"], "knn_pur": cm["knn_purity"], "knn15_macro_f1": td["knn15_macro_f1"]})
            s_rows.append(r)
            print(f"  [{ds_name:9s} | {lbl:19s}] k={n_kept:2d} r={fr['rounds_run']:4d} conv={str(fr['converged']):5s} mse={mse_te:.4f} depth={d_med:.3f}", flush=True)
        del ds, x_tr, x_te; gc.collect(); torch.cuda.empty_cache()

    # 2. NB-scsim & Sim ov=1.5 (5 seeds)
    for sd in (100, 101, 102, 103, 104):
        sim = gen_nb_scsim(seed=sd)
        p = np.random.default_rng(sd + 500).permutation(len(sim["x_sng"])); ntr = int(0.70 * len(p))
        x_tr, x_te, c_te_st = sim["x_sng"][p[:ntr]], sim["x_sng"][p[ntr:]], sim["c_star"][p[ntr:]]
        for lbl, mode, mit in [("scPNMF-Euc (500)", "euc", 500), ("scPNMF-Euc (2000)", "euc", 2000), ("scPNMF-KL (2000)", "kl", 2000)]:
            fr = fit_scpnmf_baseline(x_tr, latent_dim=14, max_iter=mit, tol=1e-4, loss_mode=mode, seed=sd)
            c_te, h_bar, _ = l1_normalize_ch((x_te @ fr["w_proj"]).astype(np.float32), fr["h_raw"])
            sc = _score_common({"is_pca": False, "h_bar": h_bar, "c_te": c_te}, c_te_st, sim["h_star"])
            s_rows.append({
                "dataset": "nb_scsim", "variant": lbl, "seed": sd, "rounds_run": fr["rounds_run"], "converged": fr["converged"],
                "final_rel": fr["final_rel"], "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "cos_min": sc["cos_min"], "train_s": fr["elapsed_seconds"],
            })
        sd_ov = generate_simulation("sim_overlap", noise_level=0.45, overlap_level=1.5, sim_seed=sd)
        p2 = np.random.default_rng(sd + 1000).permutation(len(sd_ov["x_obs"])); ntr2 = int(0.70 * len(p2))
        xt2, xte2, cte2 = sd_ov["x_obs"][p2[:ntr2]], sd_ov["x_obs"][p2[ntr2:]], sd_ov["c_star"][p2[ntr2:]]
        for lbl, mode, mit in [("scPNMF-Euc (2000)", "euc", 2000), ("scPNMF-KL (2000)", "kl", 2000)]:
            fr = fit_scpnmf_baseline(xt2, latent_dim=12, max_iter=mit, tol=1e-4, loss_mode=mode, seed=sd)
            c_te, h_bar, _ = l1_normalize_ch((xte2 @ fr["w_proj"]).astype(np.float32), fr["h_raw"])
            rec = align_and_score_recovery(c_te, h_bar, xte2, cte2, sd_ov["h_star"])
            s_rows.append({
                "dataset": "sim_ov1.5", "variant": lbl, "seed": sd, "rounds_run": fr["rounds_run"], "converged": fr["converged"],
                "final_rel": fr["final_rel"], "e_h": rec["e_h"], "e_c_oos": rec["e_c"], "cos_min": rec["matched_cos_min"], "train_s": fr["elapsed_seconds"],
            })

    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(OUT_DIR / "audit_scpnmf_variants.csv", index=False, encoding="utf-8-sig")
    print("  [scPNMF NB-scsim / Sim ov=1.5 means]:")
    sub = df_s[df_s["dataset"].isin(["nb_scsim", "sim_ov1.5"])]
    print(sub.groupby(["dataset", "variant"], sort=False)[["rounds_run", "converged", "e_h", "e_c_oos", "cos_min"]].mean(numeric_only=True).round(4).to_string())

    # 3. Centered PCA vs Uncentered SVD across 3 realistic NB suites (5 seeds)
    _, universe, libs_hm = load_hallmark_libs_and_universe()
    hm_idx = libs_hm["Hallmark"]
    pca_rows = []
    for sd in (100, 101, 102, 103, 104):
        for suite in ("nb_scsim", "trajectory_corr", "msigdb_semisynth"):
            if suite == "nb_scsim":
                sim = gen_nb_scsim(seed=sd); p = np.random.default_rng(sd + 500).permutation(len(sim["x_sng"])); ntr = int(0.7 * len(p))
                x_tr, x_te, c_te_st, k = sim["x_sng"][p[:ntr]], sim["x_sng"][p[ntr:]], sim["c_star"][p[ntr:]], 14
                x_dbl, ab = sim["x_dbl"], sim["act_bin"][p[ntr:]]
            elif suite == "trajectory_corr":
                sim = gen_trajectory_corr(seed=sd); p = np.random.default_rng(sd + 700).permutation(len(sim["x_obs"])); ntr = int(0.7 * len(p))
                x_tr, x_te, c_te_st, k = sim["x_obs"][p[:ntr]], sim["x_obs"][p[ntr:]], sim["c_star"][p[ntr:]], 10
                x_dbl, ab = None, None
            else:
                sim = gen_msigdb_semisynth(universe, hm_idx, seed=sd); p = np.random.default_rng(sd + 900).permutation(len(sim["x_obs"])); ntr = int(0.7 * len(p))
                x_tr, x_te, c_te_st, k = sim["x_obs"][p[:ntr]], sim["x_obs"][p[ntr:]], sim["c_star"][p[ntr:]], 12
                x_dbl, ab = None, None

            for centered, vname in [(False, "SVD_uncentered"), (True, "PCA_centered")]:
                mu = x_tr.mean(axis=0, keepdims=True) if centered else np.zeros((1, x_tr.shape[1]), dtype=np.float32)
                _, _, vt = randomized_svd(x_tr - mu, n_components=k, random_state=sd)
                v = vt.T.astype(np.float32)
                c_te = ((x_te - mu) @ v).astype(np.float32)
                sc = _score_common({"is_pca": True, "h_signed": vt.astype(np.float32), "c_te_signed": c_te}, c_te_st, sim["h_star"])
                r = {"suite": suite, "variant": vname, "seed": sd, "e_h": sc["e_h"], "e_c_oos": sc["e_c_oos"], "gram_err": sc["gram_err"], "cos_min": sc["cos_min"]}
                if suite == "nb_scsim":
                    r["act_auc"] = round(float(roc_auc_score(ab, sc["c_aligned"][:, -1])), 4)
                    c_dbl = ((x_dbl - mu) @ v).astype(np.float32)
                    def _ek(mat):
                        pr = np.maximum(mat, 0.0); pr = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8)
                        return 1.0 / np.maximum(np.sum(pr * pr, axis=1), 1e-8)
                    r["dbl_auc"] = round(float(roc_auc_score(np.concatenate([np.zeros(len(c_te)), np.ones(len(c_dbl))]), np.concatenate([_ek(c_te), _ek(c_dbl)]))), 4)
                elif suite == "trajectory_corr":
                    wr = [float(np.corrcoef(c_te_st[:, j], sc["c_aligned"][:, j])[0, 1]) for j in range(6)]
                    er = float(np.corrcoef(sc["c_aligned"][:, 6], sc["c_aligned"][:, 7])[0, 1])
                    tr_ = float(np.corrcoef(c_te_st[:, 6], c_te_st[:, 7])[0, 1])
                    r["wave_r"] = round(float(np.mean(wr)), 4); r["rho_err"] = round(abs(er - tr_), 4)
                pca_rows.append(r)

    df_p = pd.DataFrame(pca_rows)
    df_p.to_csv(OUT_DIR / "audit_pca_centered.csv", index=False, encoding="utf-8-sig")
    print("  [PCA Centered vs Uncentered SVD]:")
    print(df_p.groupby(["suite", "variant"], sort=False).mean(numeric_only=True).round(4).to_string())


# =============================================================================
# PART D: REAL cNMF (Kotliar et al. eLife 2019) vs KKT-MU ON SAME VAR-SCALED COUNTS
# =============================================================================
def _cnmf_one_restart(x_scaled: np.ndarray, k: int, max_iter: int, seed: int) -> np.ndarray:
    nmf = NMF(n_components=k, init="random", solver="cd", beta_loss="frobenius", max_iter=max_iter, tol=1e-4, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        nmf.fit(x_scaled)
    h = np.asarray(nmf.components_, dtype=np.float32)
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return h


def fit_cnmf_consensus(
    x_scaled_tr: np.ndarray,
    k: int,
    n_restarts: int = 30,
    max_iter: int = 400,
    rho_frac: float = 0.30,
    tau: float = 0.20,
    n_jobs: int = 6,
    base_seed: int = 42,
) -> dict:
    """Faithful Kotliar et al. (eLife 2019) cNMF consensus pipeline on unit-variance scaled raw counts."""
    t0 = time.perf_counter()
    h_list = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_cnmf_one_restart)(x_scaled_tr, k, max_iter, base_seed + r) for r in range(n_restarts)
    )
    pool = np.vstack(h_list)  # (R*K, G)
    n_nbr = max(2, int(round(rho_frac * n_restarts)))
    nn = NearestNeighbors(n_neighbors=min(n_nbr + 1, len(pool)), metric="euclidean", n_jobs=1).fit(pool)
    dists, _ = nn.kneighbors(pool)
    mean_d = dists[:, 1:].mean(axis=1)
    keep = mean_d < tau
    tau_used = tau
    if int(keep.sum()) < max(k * 2, int(0.30 * len(pool))):
        tau_used = float(np.quantile(mean_d, 0.80))
        keep = mean_d <= tau_used
    pool_f = pool[keep]
    km = KMeans(n_clusters=k, n_init=10, random_state=base_seed).fit(pool_f)
    h_cons = np.vstack([np.median(pool_f[km.labels_ == j], axis=0) for j in range(k)]).astype(np.float32)
    h_cons = np.maximum(h_cons, 1e-12)
    h_bar = h_cons / np.maximum(h_cons.sum(axis=1, keepdims=True), 1e-12)
    elapsed = round(time.perf_counter() - t0, 2)
    return {"h_bar": h_bar, "h_raw": h_bar.copy(), "elapsed_seconds": elapsed, "kept_frac": round(float(keep.mean()), 4), "tau_used": round(tau_used, 4)}


def _solve_nnls_fixed_h_gpu(x_mat: np.ndarray, h_raw: np.ndarray, steps: int = 500) -> np.ndarray:
    """Fast exact fixed-H NNLS usage solver (500 Lee-Seung MU steps on CUDA, matches cNMF usage step)."""
    with torch.no_grad():
        xt = torch.as_tensor(x_mat, dtype=torch.float32, device=DEV)
        ht = torch.as_tensor(h_raw, dtype=torch.float32, device=DEV).clamp_min(1e-12)
        h_u = ht / torch.linalg.norm(ht, dim=1, keepdim=True).clamp_min(1e-8)
        hht = ht @ ht.T
        xht = xt @ ht.T
        c = (xt @ h_u.T).clamp_min(1e-4)
        _scale_match_init_fast(xht, hht, c, c)
        for _ in range(steps):
            c.mul_(xht / (c @ hht).clamp_min(1e-12)).clamp_min_(1e-10)
        return c.cpu().numpy().astype(np.float32)


def run_part_cnmf() -> None:
    print("\n=== [PART D] REAL cNMF (unit-variance raw counts + consensus) vs KKT-MU (same raw scale & log1p) ===", flush=True)
    rows = []

    # 1. NB-scsim (5 seeds, R=20 restarts each, exact raw Gamma-Poisson counts!)
    for sd in (100, 101, 102, 103, 104):
        rng = np.random.default_rng(sd)
        # Re-generate exact counts by temporarily calling _sample_nb_counts logic from gen_nb_scsim?
        # Easier: reproduce NB-scsim raw counts directly matching gen_nb_scsim exact RNG sequence!
        from paper1_realistic_sims import _sample_nb_counts
        n_sng, n_dbl, n_g, n_id, bcv = 3400, 204, 1200, 13, 0.50
        k_tot = n_id + 1
        h_star = rng.uniform(0.015, 0.045, size=(k_tot, n_g)).astype(np.float32)
        h_de = np.zeros((k_tot, n_g), dtype=np.int32)
        stride = n_g // k_tot; span = int(round(1.32 * stride))
        for k in range(k_tot):
            st = (k * stride) % n_g
            cols = np.arange(st, st + span) % n_g
            h_star[k, cols] += rng.lognormal(mean=0.0, sigma=0.45, size=len(cols)).astype(np.float32)
            h_de[k, cols] = 1
        h_prob = h_star / np.maximum(h_star.sum(axis=1, keepdims=True), 1e-12)
        id_assign = rng.integers(0, n_id, size=n_sng)
        act_bin = (rng.uniform(0, 1, size=n_sng) < 0.35) & (id_assign < 4)
        act_phi = np.where(act_bin, rng.uniform(0.10, 0.70, size=n_sng), 0.0).astype(np.float32)
        phi = np.zeros((n_sng, k_tot), dtype=np.float32)
        for i in range(n_sng):
            phi[i, id_assign[i]] = 1.0 - act_phi[i]
            phi[i, -1] = act_phi[i]
        lib = np.exp(rng.normal(6.9, 0.55, size=(n_sng, 1))).astype(np.float32)
        cnt_sng = _sample_nb_counts(lib * (phi @ h_prob), bcv=bcv, rng=rng)
        da = rng.integers(0, n_sng, size=n_dbl); db = rng.integers(0, n_sng, size=n_dbl)
        cnt_dbl = cnt_sng[da] + cnt_sng[db]
        p = np.random.default_rng(sd + 500).permutation(n_sng); ntr = int(0.70 * n_sng)
        c_tr_raw, c_te_raw = cnt_sng[p[:ntr]], cnt_sng[p[ntr:]]
        # cNMF unit-variance scaling strictly from TRAIN!
        g_std = np.maximum(c_tr_raw.std(axis=0, keepdims=True), 1e-6)
        x_tr_sc = (c_tr_raw / g_std).astype(np.float32)
        x_te_sc = (c_te_raw / g_std).astype(np.float32)
        x_db_sc = (cnt_dbl / g_std).astype(np.float32)
        c_te_st = phi[p[ntr:]]; ab = act_bin[p[ntr:]]; ap = act_phi[p[ntr:]]
        # True H* in var-scaled space isn't 1:1 with probability H*, so evaluate against H_prob (same as cNMF TPM refit!)
        # Actually for pure cNMF comparison, map H_cons back to counts/TPM space via fixed-U NNLS (Kotliar step 4)!
        cnmf = fit_cnmf_consensus(x_tr_sc, k=k_tot, n_restarts=20, max_iter=400, tau=0.20, n_jobs=6, base_seed=sd)
        u_tr = _solve_nnls_fixed_h_gpu(x_tr_sc, cnmf["h_bar"], steps=500)
        u_te = _solve_nnls_fixed_h_gpu(x_te_sc, cnmf["h_bar"], steps=500)
        u_db = _solve_nnls_fixed_h_gpu(x_db_sc, cnmf["h_bar"], steps=500)
        # Convert H from variance-scaled back to raw count units (multiply by g_std) for apples-to-apples H* match!
        h_cnmf_raw = cnmf["h_bar"] * g_std
        cb_te_c, hb_c, _ = l1_normalize_ch(u_te, h_cnmf_raw)
        cb_db_c, _, _ = l1_normalize_ch(u_db, h_cnmf_raw)
        sc_c = _score_common({"is_pca": False, "h_bar": hb_c, "c_te": cb_te_c}, c_te_st, h_prob)
        def _ek(mat):
            pr = np.maximum(mat, 0.0); pr = pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8)
            return 1.0 / np.maximum(np.sum(pr * pr, axis=1), 1e-8)
        rows.append({
            "dataset": "nb_scsim", "model": "cNMF (R=20, var-cnt)", "seed": sd,
            "e_h": sc_c["e_h"], "e_c_oos": sc_c["e_c_oos"], "cos_min": sc_c["cos_min"], "gram_err": sc_c["gram_err"],
            "act_auc": round(float(roc_auc_score(ab, sc_c["c_aligned"][:, -1])), 4),
            "dbl_auc": round(float(roc_auc_score(np.concatenate([np.zeros(len(cb_te_c)), np.ones(len(cb_db_c))]), np.concatenate([_ek(cb_te_c), _ek(cb_db_c)]))), 4),
            "kept_frac": cnmf["kept_frac"], "tau_used": cnmf["tau_used"], "train_s": cnmf["elapsed_seconds"],
        })
        # Also run KKT-MU on exact SAME var-scaled counts for 1-to-1 scale parity!
        fk = fit_kkt_anchored_ch(x_tr_sc, latent_dim=k_tot, use_kkt=True, seed=sd)
        wk = fk["encoder"].W.detach().cpu().numpy().astype(np.float32)
        itk = infer_kkt_fixed_steps_zerosync(x_te_sc, fk["h_raw"], wk, 1, DEV)
        idk = infer_kkt_fixed_steps_zerosync(x_db_sc, fk["h_raw"], wk, 1, DEV)
        # Un-scale H back to raw count units
        h_kkt_raw = fk["h_raw"] * g_std
        # Compute c_te_raw un-normalized to re-normalize cleanly
        c_raw_k = (itk["c_bar"] / np.maximum(fk["h_raw"].sum(axis=1), 1e-12)[None, :])
        d_raw_k = (idk["c_bar"] / np.maximum(fk["h_raw"].sum(axis=1), 1e-12)[None, :])
        cb_te_k, hb_k, _ = l1_normalize_ch(c_raw_k, h_kkt_raw)
        cb_db_k, _, _ = l1_normalize_ch(d_raw_k, h_kkt_raw)
        sc_k = _score_common({"is_pca": False, "h_bar": hb_k, "c_te": cb_te_k}, c_te_st, h_prob)
        rows.append({
            "dataset": "nb_scsim", "model": "KKT-MU (var-cnt)", "seed": sd,
            "e_h": sc_k["e_h"], "e_c_oos": sc_k["e_c_oos"], "cos_min": sc_k["cos_min"], "gram_err": sc_k["gram_err"],
            "act_auc": round(float(roc_auc_score(ab, sc_k["c_aligned"][:, -1])), 4),
            "dbl_auc": round(float(roc_auc_score(np.concatenate([np.zeros(len(cb_te_k)), np.ones(len(cb_db_k))]), np.concatenate([_ek(cb_te_k), _ek(cb_db_k)]))), 4),
            "kept_frac": 1.0, "tau_used": 0.0, "train_s": fk["elapsed_seconds"],
        })
    print("  [NB-scsim] cNMF vs KKT-MU (both on var-scaled raw counts) done.", flush=True)

    # 2. Kang2018 (R=30 restarts in parallel across 6 CPU cores, exact raw UMI counts scaled by train std!)
    ds = load_real_dataset("kang2018", load_counts=True)
    dbl = load_kang_doublets()
    mt, mte = ds["split"] == "train", ds["split"] == "test"
    y_tr, s_tr, y_te, s_te = ds["y_all"][mt], ds["stim"][mt], ds["y_all"][mte], ds["stim"][mte]
    cnt_tr = np.asarray(ds["counts"][mt], dtype=np.float32)
    cnt_te = np.asarray(ds["counts"][mte], dtype=np.float32)
    # Reconstruct raw doublet counts aligned to genes? Check if dbl has 'counts'
    has_dbl_cnt = "counts" in dbl
    g_std = np.maximum(cnt_tr.std(axis=0, keepdims=True), 1e-6)
    x_tr_sc = (cnt_tr / g_std).astype(np.float32)
    x_te_sc = (cnt_te / g_std).astype(np.float32)
    # Count-level mixtures
    rng_m = np.random.default_rng(42)
    rng_t = np.random.default_rng(42)
    # Reuse build_count_level_mixtures? That outputs log1p; build raw sum quickly matching exact protocol
    mix_list, ma, mb = [], [], []
    for st_val in ("ctrl", "stim"):
        cts_ok = [c for c in np.unique(y_te[s_te == st_val]) if int(((y_te == c) & (s_te == st_val)).sum()) >= 20]
        for _ in range(500):
            ca, cb = rng_m.choice(cts_ok, size=2, replace=False)
            ia = rng_m.choice(np.where((y_te == ca) & (s_te == st_val))[0])
            ib = rng_m.choice(np.where((y_te == cb) & (s_te == st_val))[0])
            mix_list.append(cnt_te[ia] + cnt_te[ib]); ma.append(ca); mb.append(cb)
    x_mix_sc = (np.vstack(mix_list) / g_std).astype(np.float32)
    x_dbl_sc = (np.asarray(dbl["counts"], dtype=np.float32) / g_std) if has_dbl_cnt else None
    libs = load_pathway_libraries(ds["gene_names"])

    print(f"  Running Kang2018 cNMF (R=30 restarts, 6 CPU workers) on {x_tr_sc.shape} var-scaled raw counts...", flush=True)
    cnmf_k = fit_cnmf_consensus(x_tr_sc, k=12, n_restarts=30, max_iter=400, tau=0.20, n_jobs=4, base_seed=42)
    t_inf0 = time.perf_counter()
    u_te_c = _solve_nnls_fixed_h_gpu(x_te_sc, cnmf_k["h_bar"], steps=500)
    t_inf_c = round(time.perf_counter() - t_inf0, 4)
    u_tr_c = _solve_nnls_fixed_h_gpu(x_tr_sc, cnmf_k["h_bar"], steps=500)
    u_mx_c = _solve_nnls_fixed_h_gpu(x_mix_sc, cnmf_k["h_bar"], steps=500)
    u_db_c = _solve_nnls_fixed_h_gpu(x_dbl_sc, cnmf_k["h_bar"], steps=500) if has_dbl_cnt else u_mx_c[:100]
    cb_tr_c, hb_c, _ = l1_normalize_ch(u_tr_c, cnmf_k["h_bar"])
    cb_te_c, _, _ = l1_normalize_ch(u_te_c, cnmf_k["h_bar"])
    cb_mx_c, _, _ = l1_normalize_ch(u_mx_c, cnmf_k["h_bar"])
    cb_db_c, _, _ = l1_normalize_ch(u_db_c, cnmf_k["h_bar"])
    st_c = _eval_kang_bundle(cb_tr_c, y_tr, s_tr, cb_te_c, y_te, s_te, cb_db_c, cb_mx_c, np.array(ma), np.array(mb), hb_c, ds["gene_names"])
    dfo_c = run_traceable_ora(hb_c, ds["gene_names"], libs, top_l=50, q_thresh=0.05)
    nu_c = int(dfo_c["term"].nunique()) if len(dfo_c) else 0
    rows.append({
        "dataset": "kang2018", "model": "cNMF (R=30, var-cnt)", "seed": 42,
        "ifn_auc": st_c["ifn_auc"], "ifn_ct_eta2": st_c["ifn_ct_eta2"], "within_stim_eta2": st_c["ifn_within_stim_eta2"],
        "ctrl_margin": st_c["ctrl_lin_margin"], "leiden_best": st_c["leiden_best_ari"],
        "dbl_auc": st_c["dbl_auc"] if has_dbl_cnt else float("nan"), "mix_cos": st_c["mix_cos"],
        "offdiag_cos": round(float(h_intrinsic_summary(hb_c, ds["gene_names"])["h_offdiag_cos"]), 4),
        "ora_uniq": nu_c, "ora_dup": round(len(dfo_c) / max(nu_c, 1), 2),
        "kept_frac": cnmf_k["kept_frac"], "tau_used": cnmf_k["tau_used"],
        "train_s": cnmf_k["elapsed_seconds"], "infer_gpu_s": t_inf_c,
    })

    # KKT-MU on exact SAME Kang2018 var-scaled raw counts!
    fk_k = fit_kkt_anchored_ch(x_tr_sc, latent_dim=12, use_kkt=True, seed=42)
    wk_k = fk_k["encoder"].W.detach().cpu().numpy().astype(np.float32)
    t_ik0 = time.perf_counter()
    it_kk = infer_kkt_fixed_steps_zerosync(x_te_sc, fk_k["h_raw"], wk_k, 1, DEV)
    t_ik = round(time.perf_counter() - t_ik0, 4)
    im_kk = infer_kkt_fixed_steps_zerosync(x_mix_sc, fk_k["h_raw"], wk_k, 1, DEV)
    id_kk = infer_kkt_fixed_steps_zerosync(x_dbl_sc, fk_k["h_raw"], wk_k, 1, DEV) if has_dbl_cnt else im_kk
    st_k = _eval_kang_bundle(fk_k["c_bar"], y_tr, s_tr, it_kk["c_bar"], y_te, s_te, id_kk["c_bar"], im_kk["c_bar"], np.array(ma), np.array(mb), fk_k["h_bar"], ds["gene_names"])
    dfo_k = run_traceable_ora(fk_k["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
    nu_k = int(dfo_k["term"].nunique()) if len(dfo_k) else 0
    rows.append({
        "dataset": "kang2018", "model": "KKT-MU (var-cnt)", "seed": 42,
        "ifn_auc": st_k["ifn_auc"], "ifn_ct_eta2": st_k["ifn_ct_eta2"], "within_stim_eta2": st_k["ifn_within_stim_eta2"],
        "ctrl_margin": st_k["ctrl_lin_margin"], "leiden_best": st_k["leiden_best_ari"],
        "dbl_auc": st_k["dbl_auc"] if has_dbl_cnt else float("nan"), "mix_cos": st_k["mix_cos"],
        "offdiag_cos": round(float(h_intrinsic_summary(fk_k["h_bar"], ds["gene_names"])["h_offdiag_cos"]), 4),
        "ora_uniq": nu_k, "ora_dup": round(len(dfo_k) / max(nu_k, 1), 2),
        "kept_frac": 1.0, "tau_used": 0.0,
        "train_s": fk_k["elapsed_seconds"], "infer_gpu_s": t_ik,
    })

    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT_DIR / "audit_cnmf_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n  [cNMF vs KKT-MU SUMMARY]:")
    print(df_c[df_c["dataset"] == "nb_scsim"].groupby("model", sort=False).mean(numeric_only=True).round(4).to_string())
    print(df_c[df_c["dataset"] == "kang2018"].to_string(index=False))
    print("  [OK] Saved audit_cnmf_comparison.csv.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "ae", "ridge_conv", "scpnmf_pca", "cnmf"], default="all")
    args = parser.parse_args()
    if args.part in ("all", "ae"):
        run_part_ae()
    if args.part in ("all", "ridge_conv"):
        run_part_ridge_conv()
    if args.part in ("all", "scpnmf_pca"):
        run_part_scpnmf_pca()
    if args.part in ("all", "cnmf"):
        run_part_cnmf()
    print("\nBASELINE AUDIT COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
