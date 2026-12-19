"""Evaluate KKT-MU & full rival suite on two NON-IMMUNE real single-cell benchmarks:
1. Baron2016 Human Pancreas (GSE84133): donor-inductive cross-donor transfer (K=16).
2. Norman2019 K562 Perturb-seq (GSE133344): single + dual combinatorial CRISPRa co-activation (K=16).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from paper1_data import DATA_DIR, l1_normalize_ch, load_real_dataset
from paper1_kkt_and_baselines import (
    _compute_train_scalar,
    eval_transfer_diagnostics,
    fit_nn_ae_baseline,
    fit_nn_ae_ortho_baseline,
    fit_pinv_clip_from_nmf,
    fit_ridge_clip_from_nmf,
    infer_kkt_fixed_steps_zerosync,
    infer_linear_clip_oos,
)
from paper1_metrics import (
    h_intrinsic_summary,
    load_pathway_libraries,
    run_traceable_ora,
    stability_across_runs,
)
from paper1_models import (
    _chunked_recon_mse,
    fit_kkt_anchored_ch,
    fit_nmf_family,
    fit_scpnmf_baseline,
    fit_sklearn_nmf_baseline,
)
from paper1_run import _eval_c_clustering

ROUND_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROUND_DIR / "results" / "paper1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ORTHO_BETA = 0.35


def _eval_norman_combinatorial(
    c_tr: np.ndarray,
    y_tr: np.ndarray,
    c_te: np.ndarray,
    y_te: np.ndarray,
    manifest: dict,
) -> dict:
    """Zero-leakage combinatorial dual-perturbation (A+B) disentanglement benchmark.

    Fit single-perturbation delta centroids strictly on train (pert - ctrl).
    Evaluate on held-out test dual-combo cells A+B and held-out single perturbations.
    """
    def _l2_rows(m: np.ndarray) -> np.ndarray:
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    singles = [p for p in manifest["single_perts"] if int(np.sum(y_tr == p)) >= 20]
    combos = [p for p in manifest["combo_perts"] if int(np.sum(y_te == p)) >= 10]
    mu_ctrl = c_tr[y_tr == "ctrl"].mean(axis=0)

    # Delta centroids in raw L1-normalized program space
    deltas_tr = np.vstack([c_tr[y_tr == s].mean(axis=0) - mu_ctrl for s in singles])
    deltas_tr_u = _l2_rows(deltas_tr)
    s2i = {s: i for i, s in enumerate(singles)}

    # Evaluate combinatorial dual-perturbation cells A+B
    combo_mask = np.isin(y_te, combos)
    combo_cos_list, rec2_list, top1_any_list = [], [], []
    if combo_mask.any():
        c_cm = c_te[combo_mask] - mu_ctrl[None, :]
        y_cm = y_te[combo_mask]
        c_cm_u = _l2_rows(c_cm)
        sim_cm = c_cm_u @ deltas_tr_u.T
        for i in range(len(y_cm)):
            a, b = str(y_cm[i]).split("+")
            if a not in s2i or b not in s2i:
                continue
            target = deltas_tr[s2i[a]] + deltas_tr[s2i[b]]
            tn = float(np.linalg.norm(target))
            if tn < 1e-12:
                continue
            target_u = target / tn
            combo_cos_list.append(float(np.dot(c_cm_u[i], target_u)))
            top2_idx = np.argsort(sim_cm[i])[::-1][:2]
            top2_names = {singles[idx] for idx in top2_idx}
            rec2_list.append(len(top2_names & {a, b}) / 2.0)
            top1_any_list.append(1.0 if singles[int(top2_idx[0])] in (a, b) else 0.0)

    # Best-program AUROC (selected strictly on TRAIN!) for each single perturbation vs ctrl (top 10 strongest)
    tr_best_aucs, te_best_aucs = [], []
    ctrl_tr = y_tr == "ctrl"
    ctrl_te = y_te == "ctrl"
    k_prog = c_tr.shape[1]
    for s in singles:
        ms_tr = y_tr == s
        ms_te = y_te == s
        if ms_te.sum() < 10:
            continue
        yt_tr = np.concatenate([np.zeros(ctrl_tr.sum()), np.ones(ms_tr.sum())])
        yt_te = np.concatenate([np.zeros(ctrl_te.sum()), np.ones(ms_te.sum())])
        aucs_tr = []
        for j in range(k_prog):
            sc = np.concatenate([c_tr[ctrl_tr, j], c_tr[ms_tr, j]])
            # Orient symmetrically since repression or activation could flip sign
            a = float(roc_auc_score(yt_tr, sc))
            aucs_tr.append((max(a, 1.0 - a), a >= 0.5, j))
        best_tr, pos_dir, best_j = max(aucs_tr, key=lambda x: x[0])
        sc_te = np.concatenate([c_te[ctrl_te, best_j], c_te[ms_te, best_j]])
        a_te = float(roc_auc_score(yt_te, sc_te))
        te_best_aucs.append(a_te if pos_dir else 1.0 - a_te)
        tr_best_aucs.append((best_tr, len(te_best_aucs) - 1))
    # Mean across all evaluated singles & Top-15 most transcriptionally distinct singles (by train AUROC)
    top15_idx = [idx for _, idx in sorted(tr_best_aucs, key=lambda x: -x[0])[:15]]
    rand_rec2 = round(2.0 / max(len(singles), 1), 4)

    # Also test single-perturbation centroid delta cosine (sanity check)
    single_mask = np.isin(y_te, singles)
    s_cos = []
    if single_mask.any():
        c_sm_u = _l2_rows(c_te[single_mask] - mu_ctrl[None, :])
        y_sm = y_te[single_mask]
        for i in range(len(y_sm)):
            s_cos.append(float(np.dot(c_sm_u[i], deltas_tr_u[s2i[str(y_sm[i])]])))

    return {
        "n_singles_eval": len(singles),
        "n_combos_eval": len(combos),
        "combo_cos": round(float(np.mean(combo_cos_list)), 4) if combo_cos_list else float("nan"),
        "combo_recall2": round(float(np.mean(rec2_list)), 4) if rec2_list else float("nan"),
        "combo_recall2_rand": rand_rec2,
        "combo_top1_any": round(float(np.mean(top1_any_list)), 4) if top1_any_list else float("nan"),
        "single_delta_cos": round(float(np.mean(s_cos)), 4) if s_cos else float("nan"),
        "single_prog_auc_all": round(float(np.mean(te_best_aucs)), 4) if te_best_aucs else float("nan"),
        "single_prog_auc_top15": round(float(np.mean([te_best_aucs[i] for i in top15_idx])), 4) if top15_idx else float("nan"),
    }


def _run_dataset(ds_name: str, k_prog: int = 16, seeds: tuple[int, ...] = (42, 43, 44), is_norman: bool = False) -> None:
    print(f"\n=== NON-IMMUNE BENCHMARK: {ds_name.upper()} (K={k_prog}) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_real_dataset(ds_name)
    libs = load_pathway_libraries(ds["gene_names"])
    manifest = json.loads((DATA_DIR / ds_name / "manifest.json").read_text(encoding="utf-8"))

    m_tr, m_va, m_te = ds["split"] == "train", ds["split"] == "validation", ds["split"] == "test"
    x_tr, y_tr = ds["x_log1p"][m_tr], ds["y_all"][m_tr]
    x_va = ds["x_log1p"][m_va]
    x_te, y_te = ds["x_log1p"][m_te], ds["y_all"][m_te]
    print(f"  Shapes: train={x_tr.shape}, val={x_va.shape}, test={x_te.shape}, classes={len(np.unique(y_te))}", flush=True)

    rows, ora_rows = [], []
    h_banks: dict[str, list[np.ndarray]] = {}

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

        def _eval_scp(fit_s, x):
            cr = (x @ fit_s["w_proj"]).astype(np.float32)
            cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
            return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x), "infer_seconds": 0.0, "kernel_seconds": 0.0}

        entries = [
            ("KKT-MU", fit_kkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_kkt["h_raw"], w_kkt, 1, dev)),
            ("NoKKT-MU", fit_nokkt, lambda x: infer_kkt_fixed_steps_zerosync(x, fit_nokkt["h_raw"], fit_nokkt["encoder"].W.detach().cpu().numpy(), 0, dev)),
            ("Tied-KKT", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 1, dev, True, s_tied)),
            ("NNDSVD-Ortho", base_nmf, lambda x: infer_kkt_fixed_steps_zerosync(x, base_nmf["h_raw"], w_tied, 50, dev, True, s_tied)),
            ("Ridge-Clip", fit_ridge, lambda x: infer_linear_clip_oos(fit_ridge, x)),
            ("Pinv-Clip", fit_pinv, lambda x: infer_linear_clip_oos(fit_pinv, x)),
            ("NN-AE", fit_ae, lambda x: infer_linear_clip_oos(fit_ae, x)),
            ("NN-AE-Ortho", fit_ae_o, lambda x: infer_linear_clip_oos(fit_ae_o, x)),
            ("scPNMF", fit_scp, lambda x, _f=fit_scp: _eval_scp(_f, x)),
        ]
        # sklearn-CD: all 3 seeds on Baron2016 (~15s), seed 42 on Norman2019 (deterministic nndsvda, avoid redundant long run)
        if (not is_norman) or (sd == seeds[0]):
            fit_sk = fit_sklearn_nmf_baseline(x_tr, latent_dim=k_prog, seed=sd)
            def _eval_sk(fit_s, x):
                cr = fit_s["nmf_obj"].transform(x).astype(np.float32)
                cb, hb, _ = l1_normalize_ch(cr, fit_s["h_raw"])
                return {"c_bar": cb, "test_mse": _chunked_recon_mse(cb, hb, x), "infer_seconds": 0.0, "kernel_seconds": 0.0}
            entries.append(("sklearn-CD", fit_sk, lambda x, _f=fit_sk: _eval_sk(_f, x)))

        for m_name, fit_r, inf_fn in entries:
            h_banks.setdefault(m_name, []).append(fit_r["h_bar"])
            inf = inf_fn(x_te)
            c_tr_eval = inf_fn(x_tr)["c_bar"] if m_name in ("Tied-KKT", "NNDSVD-Ortho") else fit_r["c_bar"]
            intr = h_intrinsic_summary(fit_r["h_bar"], gene_names=ds["gene_names"])
            row = {
                "dataset": ds_name, "model": m_name, "seed": sd,
                "test_mse": round(float(inf["test_mse"]), 6),
                "train_s": fit_r["elapsed_seconds"],
                **intr,
            }
            if is_norman:
                comb = _eval_norman_combinatorial(c_tr_eval, y_tr, inf["c_bar"], y_te, manifest)
                row.update(comb)
                # Transfer diagnostics on ctrl + top single perturbations (avoid noisy 100+ tiny class macro-F1 dilution)
                keep_cls = ["ctrl"] + manifest["single_perts"]
                mt_tr = np.isin(y_tr, keep_cls)
                mt_te = np.isin(y_te, keep_cls)
                td = eval_transfer_diagnostics(c_tr_eval[mt_tr], y_tr[mt_tr], inf["c_bar"][mt_te], y_te[mt_te], eval_multires=False)
                row.update(td)
                print(f"  [Norman s={sd} | {m_name:12s}] MSE={row['test_mse']:.4f} Off={row['h_offdiag_cos']:.3f} "
                      f"cCos={row['combo_cos']:.3f} R2={row['combo_recall2']:.3f} AUC15={row['single_prog_auc_top15']:.3f} "
                      f"kNN_F1={row['knn15_macro_f1']:.3f}", flush=True)
            else:
                cm = _eval_c_clustering(inf["c_bar"], y_te, seed=42)
                td = eval_transfer_diagnostics(c_tr_eval, y_tr, inf["c_bar"], y_te, eval_multires=True)
                row.update({**cm, **td})
                print(f"  [Baron  s={sd} | {m_name:12s}] MSE={row['test_mse']:.4f} Off={row['h_offdiag_cos']:.3f} "
                      f"Pur={row['knn_purity']:.3f} Leid={row['leiden_ari']:.3f} BestLeid={row['leiden_best_ari']:.3f} "
                      f"kNN_F1={row['knn15_macro_f1']:.3f} LR_F1={row['linprobe_macro_f1']:.3f}", flush=True)
            rows.append(row)

            df_o = run_traceable_ora(fit_r["h_bar"], ds["gene_names"], libs, top_l=50, q_thresh=0.05)
            ora_rows.append({
                "dataset": ds_name, "model": m_name, "seed": sd,
                "enriched_programs": int(df_o["program"].nunique()) if len(df_o) else 0,
                "total_hits": int(len(df_o)),
                "unique_terms": int(df_o["term"].nunique()) if len(df_o) else 0,
                "dup_ratio": round(len(df_o) / max(int(df_o["term"].nunique()) if len(df_o) else 1, 1), 3),
            })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stability across seeds
    stab_rows = []
    for m_name, bank in h_banks.items():
        if len(bank) >= 2:
            st = stability_across_runs(bank, top_ls=(50,), n_perm_null=10)
            stab_rows.append({"dataset": ds_name, "model": m_name, "pair_cos_mean": st["pair_cos_mean"], "jacc50_mean": st["jacc_mean_by_l"][50]})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"{ds_name}_by_seed.csv", index=False, encoding="utf-8-sig")
    df.groupby("model", sort=False).mean(numeric_only=True).round(4).to_csv(OUT_DIR / f"{ds_name}_summary.csv", encoding="utf-8-sig")
    df_o = pd.DataFrame(ora_rows)
    df_o.to_csv(OUT_DIR / f"{ds_name}_ora_by_seed.csv", index=False, encoding="utf-8-sig")
    oa = df_o.groupby("model", sort=False)[["enriched_programs", "total_hits", "unique_terms", "dup_ratio"]].agg(["mean", "std"]).round(2)
    oa.columns = [f"{a}_{b}" for a, b in oa.columns]
    oa.to_csv(OUT_DIR / f"{ds_name}_ora_summary.csv", encoding="utf-8-sig")
    if stab_rows:
        pd.DataFrame(stab_rows).to_csv(OUT_DIR / f"{ds_name}_stability.csv", index=False, encoding="utf-8-sig")

    del ds, x_tr, x_va, x_te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  Saved {ds_name}_summary.csv, {ds_name}_ora_summary.csv, {ds_name}_stability.csv", flush=True)


def main() -> None:
    _run_dataset("baron2016", k_prog=16, seeds=(42, 43, 44), is_norman=False)
    _run_dataset("norman2019", k_prog=16, seeds=(42, 43, 44), is_norman=True)


if __name__ == "__main__":
    main()
