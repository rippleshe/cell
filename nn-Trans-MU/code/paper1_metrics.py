"""Paper-1 unified alignment, ground-truth recovery, multi-L stability, vectorized ORA, and co-activation metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from paper1_data import PRIORS_DIR, l1_normalize_ch


def _top_gene_set(vec: np.ndarray, top_l: int) -> set[int]:
    order = np.lexsort((np.arange(len(vec)), -vec))
    return set(map(int, order[:top_l]))


def cosine_matrix(ha: np.ndarray, hb: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity matrix (Ka, Kb)."""
    ua = ha / np.maximum(np.linalg.norm(ha, axis=1, keepdims=True), 1e-12)
    ub = hb / np.maximum(np.linalg.norm(hb, axis=1, keepdims=True), 1e-12)
    return (ua @ ub.T).astype(np.float32)


def align_and_score_recovery(
    c_est: np.ndarray,
    h_est: np.ndarray,
    x_obs: np.ndarray,
    c_star: np.ndarray,
    h_star: np.ndarray,
) -> dict:
    """L1-normalize (C, H), match H_est to H* via single Hungarian assignment, and compute Fig-2 metrics."""
    c_bar, h_bar, dead = l1_normalize_ch(c_est, h_est)
    c_ref, h_ref, _ = l1_normalize_ch(c_star, h_star)

    k_ref = h_ref.shape[0]
    sim = cosine_matrix(h_ref, h_bar)
    ri, ci = linear_sum_assignment(-sim)
    perm_cols = ci[np.argsort(ri)]
    h_aligned = h_bar[perm_cols]
    c_aligned = c_bar[:, perm_cols]
    sim_aligned = cosine_matrix(h_ref, h_aligned)

    matched_cos = np.diag(sim_aligned)
    off_mask = ~np.eye(k_ref, dtype=bool)
    off_mean = float(np.abs(sim_aligned[off_mask]).mean()) if k_ref > 1 else 0.0

    e_c = float(np.linalg.norm(c_aligned - c_ref) / max(np.linalg.norm(c_ref), 1e-12))
    e_h = float(np.linalg.norm(h_aligned - h_ref) / max(np.linalg.norm(h_ref), 1e-12))
    e_x = float(np.linalg.norm(c_aligned @ h_aligned - x_obs) / max(np.linalg.norm(x_obs), 1e-12))
    e_x0 = float(np.linalg.norm(c_aligned @ h_aligned - (c_ref @ h_ref)) / max(np.linalg.norm(c_ref @ h_ref), 1e-12))

    return {
        "c_aligned": c_aligned,
        "h_aligned": h_aligned,
        "sim_aligned": sim_aligned,
        "matched_cos_per_prog": matched_cos.astype(np.float32),
        "matched_cos_mean": round(float(matched_cos.mean()), 4),
        "matched_cos_min": round(float(matched_cos.min()), 4),
        "e_c": round(e_c, 4),
        "e_h": round(e_h, 4),
        "e_x": round(e_x, 4),
        "e_x0": round(e_x0, 4),
        "offdiag_cross_cos": round(off_mean, 4),
        "dead_factors": dead,
    }


def stability_across_runs(
    h_runs: list[np.ndarray],
    top_ls: tuple[int, ...] = (10, 20, 50, 100, 200),
    n_perm_null: int = 15,
    perm_seed: int = 2026,
) -> dict:
    """Evaluate pairwise & reference-anchored stability + multi-L Jaccard + gene permutation null."""
    if len(h_runs) < 2:
        raise ValueError("Need at least 2 runs for stability evaluation.")

    h_norms = [l1_normalize_ch(np.ones((1, h.shape[0]), dtype=np.float32), h)[1] for h in h_runs]
    k_prog, g_genes = h_norms[0].shape

    pair_cos_means = []
    jacc_by_l = {l: [] for l in top_ls}
    ref_per_prog_cos = []
    sample_raw_sim = sample_aligned_sim = None

    for i in range(len(h_norms)):
        for j in range(i + 1, len(h_norms)):
            sim_raw = cosine_matrix(h_norms[i], h_norms[j])
            ri, ci = linear_sum_assignment(-sim_raw)
            order = ci[np.argsort(ri)]
            sim_al = sim_raw[:, order]
            if sample_raw_sim is None:
                sample_raw_sim, sample_aligned_sim = sim_raw, sim_al
            diag_c = np.diag(sim_al)
            pair_cos_means.append(float(diag_c.mean()))
            if i == 0:
                ref_per_prog_cos.append(diag_c)
            for l_val in top_ls:
                j_exact = []
                for r_idx in range(k_prog):
                    sa = _top_gene_set(h_norms[i][r_idx], l_val)
                    sb = _top_gene_set(h_norms[j][order[r_idx]], l_val)
                    j_exact.append(len(sa & sb) / float(len(sa | sb)))
                jacc_by_l[l_val].append(float(np.mean(j_exact)))

    rng = np.random.default_rng(perm_seed)
    null_by_l = {l: [] for l in top_ls}
    null_cos = []
    ha, hb = h_norms[0], h_norms[1]
    for _ in range(n_perm_null):
        hb_perm = hb[:, rng.permutation(g_genes)]
        sim_p = cosine_matrix(ha, hb_perm)
        ri, ci = linear_sum_assignment(-sim_p)
        order = ci[np.argsort(ri)]
        null_cos.append(float(np.diag(sim_p[:, order]).mean()))
        for l_val in top_ls:
            jv = []
            for r_idx in range(k_prog):
                sa = _top_gene_set(ha[r_idx], l_val)
                sb = _top_gene_set(hb_perm[order[r_idx]], l_val)
                jv.append(len(sa & sb) / float(len(sa | sb)))
            null_by_l[l_val].append(float(np.mean(jv)))

    return {
        "pair_cos_mean": round(float(np.mean(pair_cos_means)), 4),
        "pair_cos_median": round(float(np.median(pair_cos_means)), 4),
        "ref_per_prog_cos": np.vstack(ref_per_prog_cos) if ref_per_prog_cos else np.empty((0, k_prog)),
        "sample_raw_sim": sample_raw_sim,
        "sample_aligned_sim": sample_aligned_sim,
        "jacc_mean_by_l": {int(l): round(float(np.mean(v)), 4) for l, v in jacc_by_l.items()},
        "jacc_median_by_l": {int(l): round(float(np.median(v)), 4) for l, v in jacc_by_l.items()},
        "null_cos_median": round(float(np.median(null_cos)), 4),
        "null_jacc_median_by_l": {int(l): round(float(np.median(v)), 4) for l, v in null_by_l.items()},
    }


def h_intrinsic_summary(h_mat: np.ndarray, gene_names: np.ndarray | None = None) -> dict[str, float]:
    """Intrinsic program sparsity, off-diagonal cosine, Top-50 uniqueness, and MT/Ribo burden."""
    _, h_bar, dead = l1_normalize_ch(np.ones((1, h_mat.shape[0]), dtype=np.float32), h_mat)
    k, g = h_bar.shape
    l1 = np.abs(h_bar).sum(axis=1)
    l2 = np.sqrt((h_bar ** 2).sum(axis=1) + 1e-12)
    active = l2 > 1e-10
    sqg = np.sqrt(float(g))
    hoyer_rows = np.clip((sqg - l1 / np.maximum(l2, 1e-12)) / (sqg - 1.0), 0.0, 1.0)
    h_hoyer = float(hoyer_rows[active].mean()) if active.any() else 0.0

    sim = cosine_matrix(h_bar, h_bar)
    off_mask = ~np.eye(k, dtype=bool)
    offdiag_cos = float(np.abs(sim[off_mask]).mean()) if k > 1 else 0.0

    top50_sets = [_top_gene_set(h_bar[r], 50) for r in range(k)]
    top50_unique = int(len(set().union(*top50_sets)))
    counts = np.zeros(g, dtype=int)
    for s in top50_sets:
        counts[list(s)] += 1
    shared_ge4 = int((counts >= 4).sum())
    mt_ge4 = 0
    if gene_names is not None:
        mt_mask = np.asarray([str(gn).startswith(("MT-", "RPL", "RPS")) for gn in gene_names], dtype=bool)
        mt_ge4 = int(((counts >= 4) & mt_mask).sum())

    return {
        "h_hoyer": round(h_hoyer, 4),
        "h_offdiag_cos": round(offdiag_cos, 4),
        "top50_unique": top50_unique,
        "shared_ge4_genes": shared_ge4,
        "mt_ribo_ge4_genes": mt_ge4,
        "dead_factors": dead,
    }


def load_pathway_libraries(gene_names: np.ndarray, min_overlap_universe: int = 8, max_term_size: int = 250) -> dict[str, dict[str, set[int]]]:
    """Load local GO:BP 2023, Reactome 2022, MSigDB Hallmark, and CollecTRI restricted strictly to HVG universe U."""
    g2i = {str(g): i for i, g in enumerate(gene_names)}
    libs: dict[str, dict[str, set[int]]] = {}

    def _read_gmt(path: Path) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        if not path.exists():
            return out
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            idx_set = {g2i[g.strip()] for g in parts[2:] if g.strip() in g2i}
            if min_overlap_universe <= len(idx_set) <= max_term_size:
                out[parts[0].strip()] = idx_set
        return out

    libs["GO_BP"] = _read_gmt(PRIORS_DIR / "go_bp_2023_human.gmt")
    libs["Reactome"] = _read_gmt(PRIORS_DIR / "reactome_2022_human.gmt")

    hm_path = PRIORS_DIR / "msigdb_hallmark_human.tsv"
    if hm_path.exists():
        df = pd.read_csv(hm_path, sep="\t")
        hm: dict[str, set[int]] = {}
        for src, grp in df.groupby("source"):
            idx_set = {g2i[str(g)] for g in grp["target"] if str(g) in g2i}
            if len(idx_set) >= min_overlap_universe:
                hm[str(src)] = idx_set
        libs["Hallmark"] = hm

    col_path = PRIORS_DIR / "collectri_human.tsv"
    if col_path.exists():
        df = pd.read_csv(col_path, sep="\t")
        sub = df[df["source_genesymbol"].isin(g2i) & df["target_genesymbol"].isin(g2i)]
        tf_sets: dict[str, set[int]] = {}
        for src, tgt in zip(sub["source_genesymbol"], sub["target_genesymbol"]):
            if src != tgt:
                tf_sets.setdefault(str(src), set()).add(g2i[str(tgt)])
        libs["CollecTRI_TF"] = {k: v for k, v in tf_sets.items() if len(v) >= 5}

    return libs


def run_traceable_ora(
    h_bar: np.ndarray,
    gene_names: np.ndarray,
    libs: dict[str, dict[str, set[int]]],
    top_l: int = 50,
    q_thresh: float = 0.05,
) -> pd.DataFrame:
    """Exact traceable Fisher hypergeometric ORA per library with global BH-FDR correction (vectorized hypergeom.sf)."""
    k_prog, n_bg = h_bar.shape
    rows = []
    for db_name, term_dict in libs.items():
        if not term_dict:
            continue
        term_names = list(term_dict.keys())
        term_sets = [term_dict[t] for t in term_names]
        m_arr = np.array([len(s) for s in term_sets], dtype=np.int64)
        records = []
        pvals_list = []

        for k_idx in range(k_prog):
            pos_mask = h_bar[k_idx] > 1e-10
            order = np.lexsort((np.arange(n_bg), -h_bar[k_idx]))
            top_idx = [int(i) for i in order[:top_l] if pos_mask[i]]
            t_set = set(top_idx)
            l_eff = len(t_set)
            if l_eff == 0:
                pvals_k = np.ones(len(term_names), dtype=np.float64)
                a_arr = np.zeros(len(term_names), dtype=np.int64)
            else:
                a_arr = np.array([len(t_set & d_set) for d_set in term_sets], dtype=np.int64)
                pvals_k = np.ones(len(term_names), dtype=np.float64)
                nz = a_arr > 0
                if nz.any():
                    pvals_k[nz] = hypergeom.sf(a_arr[nz] - 1, n_bg, m_arr[nz], l_eff)
            pvals_list.append(pvals_k)
            for t_name, a_val, m_val, d_set, pv in zip(term_names, a_arr, m_arr, term_sets, pvals_k):
                hits_str = ";".join(str(gene_names[i]) for i in top_idx if i in d_set) if a_val > 0 else ""
                records.append((db_name, k_idx, t_name, int(a_val), l_eff, int(m_val), n_bg, int(a_val) / max(l_eff, 1), float(pv), hits_str))

        pvals_all = np.concatenate(pvals_list)
        _, qvals, _, _ = multipletests(pvals_all, method="fdr_bh")
        for rec, qv in zip(records, qvals):
            if qv < q_thresh:
                rows.append({
                    "database": rec[0],
                    "program": rec[1],
                    "term": rec[2],
                    "overlap_a": rec[3],
                    "prog_len_l": rec[4],
                    "term_len_m": rec[5],
                    "bg_u": rec[6],
                    "gene_ratio": round(rec[7], 4),
                    "p_value": rec[8],
                    "q_value": float(qv),
                    "neg_log10_q": round(float(-np.log10(max(qv, 1e-300))), 3),
                    "hit_genes": rec[9],
                })
    df_out = pd.DataFrame(rows)
    if len(df_out):
        df_out = df_out.sort_values(["database", "program", "q_value", "overlap_a"], ascending=[True, True, True, False]).reset_index(drop=True)
    return df_out


def evaluate_confounds(c_bar: np.ndarray, lib_size: np.ndarray, batch_key: np.ndarray | None) -> pd.DataFrame:
    """Check sequencing-depth Spearman correlation and max donor/batch ANOVA eta^2 per program."""
    k = c_bar.shape[1]
    rows = []
    for p in range(k):
        col = c_bar[:, p]
        r_depth = float(spearmanr(col, lib_size).statistic)
        eta2_batch = float("nan")
        top_batch = ""
        top_batch_frac = float("nan")
        if batch_key is not None and len(np.unique(batch_key)) > 1:
            g_mean = col.mean()
            ss_tot = float(((col - g_mean) ** 2).sum())
            ss_bet = sum(float((batch_key == b).sum()) * ((float(col[batch_key == b].mean()) - g_mean) ** 2) for b in np.unique(batch_key))
            eta2_batch = ss_bet / max(ss_tot, 1e-12)
            high_mask = col >= float(np.quantile(col, 0.90))
            if high_mask.any():
                vals, cnts = np.unique(batch_key[high_mask], return_counts=True)
                idx = int(np.argmax(cnts))
                top_batch, top_batch_frac = str(vals[idx]), float(cnts[idx] / high_mask.sum())
        rows.append({
            "program": p,
            "depth_spearman": round(r_depth, 4),
            "batch_eta2": round(eta2_batch, 4) if np.isfinite(eta2_batch) else float("nan"),
            "top10pct_dom_batch": top_batch,
            "top10pct_dom_frac": round(top_batch_frac, 4) if np.isfinite(top_batch_frac) else float("nan"),
        })
    return pd.DataFrame(rows)


def build_count_level_mixtures(
    counts_test: np.ndarray,
    y_test: np.ndarray,
    stim_test: np.ndarray,
    n_mix: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize biophysical droplet doublets by summing held-out singlet UMI counts before 1e4/log1p."""
    rng = np.random.default_rng(seed)
    types = [t for t in np.unique(y_test) if int(np.sum(y_test == t)) >= 20]
    mix_x, meta_a, meta_b = [], [], []
    for _ in range(n_mix):
        ta, tb = rng.choice(types, size=2, replace=False)
        st = rng.choice(["ctrl", "stim"])
        ia_pool = np.where((y_test == ta) & (stim_test == st))[0]
        ib_pool = np.where((y_test == tb) & (stim_test == st))[0]
        if len(ia_pool) == 0 or len(ib_pool) == 0:
            ia_pool = np.where(y_test == ta)[0]
            ib_pool = np.where(y_test == tb)[0]
        c_sum = counts_test[rng.choice(ia_pool)] + counts_test[rng.choice(ib_pool)]
        lib = max(float(c_sum.sum()), 1.0)
        mix_x.append(np.log1p(c_sum * (1e4 / lib)))
        meta_a.append(str(ta))
        meta_b.append(str(tb))
    return np.asarray(mix_x, dtype=np.float32), np.asarray(meta_a), np.asarray(meta_b)


def evaluate_coactivation_metrics(
    c_tr: np.ndarray,
    y_tr: np.ndarray,
    s_tr: np.ndarray,
    c_te: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    c_dbl: np.ndarray,
    c_mix: np.ndarray,
    mix_a: np.ndarray,
    mix_b: np.ndarray,
) -> dict:
    """Evaluate leak-free IFN isolation, non-stim lineage centroid specificity (all 8 cell types), doublets, & mixtures."""
    k_prog = c_tr.shape[1]
    tr_stim_bin = (s_tr == "stim").astype(int)
    te_stim_bin = (s_te == "stim").astype(int)

    aucs_tr = [float(roc_auc_score(tr_stim_bin, c_tr[:, j])) for j in range(k_prog)]
    ifn_idx = int(np.argmax(aucs_tr))
    ifn_auc = float(roc_auc_score(te_stim_bin, c_te[:, ifn_idx]))

    ctrl_m = float(c_te[s_te == "ctrl", ifn_idx].mean())
    stim_m = float(c_te[s_te == "stim", ifn_idx].mean())
    ifn_fold = stim_m / max(ctrl_m, 1e-8)

    col_ifn = c_te[:, ifn_idx]
    gm = float(col_ifn.mean())
    ss_tot = max(float(((col_ifn - gm) ** 2).sum()), 1e-12)
    ss_ct = sum(float((y_te == ct).sum()) * ((float(col_ifn[y_te == ct].mean()) - gm) ** 2) for ct in np.unique(y_te))
    ifn_ct_eta2 = float(ss_ct / ss_tot)

    # Exclude ALL stimulus-responsive programs (AUC > 0.75) to isolate pure lineage subspace cleanly
    stim_set = {j for j, a in enumerate(aucs_tr) if a > 0.75} | {ifn_idx}
    non_stim = [j for j in range(k_prog) if j not in stim_set]
    if len(non_stim) < 2:
        non_stim = [j for j in range(k_prog) if j != ifn_idx]

    # Build normalized cell-type centroids from train Ctrl singlets (zero empty cell types)
    lin_types = sorted(np.unique(y_tr))
    type_to_idx = {t: i for i, t in enumerate(lin_types)}

    def _l2_rows(m: np.ndarray) -> np.ndarray:
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)

    ctrl_tr = s_tr == "ctrl"
    c_tr_lin_l2 = _l2_rows(c_tr[:, non_stim])
    centroids = np.vstack([
        _l2_rows(c_tr_lin_l2[ctrl_tr & (y_tr == t)].mean(axis=0, keepdims=True))[0]
        for t in lin_types
    ])

    # Cell-type centroid cosine margin on held-out singlets (Ctrl and Stim)
    c_te_lin_l2 = _l2_rows(c_te[:, non_stim])
    sim_te = c_te_lin_l2 @ centroids.T  # (N_te, 8)
    margins = np.zeros(len(c_te), dtype=np.float32)
    for i, yt in enumerate(y_te):
        ti = type_to_idx[yt]
        own_s = sim_te[i, ti]
        other_max = float(np.max(np.delete(sim_te[i], ti)))
        margins[i] = float(own_s - other_max)

    p_all_te = c_te / np.maximum(c_te.sum(axis=1, keepdims=True), 1e-8)
    top2_mass = float(np.sort(p_all_te, axis=1)[:, -2:].sum(axis=1).mean())
    sparsity_lt1pct = float(np.mean(p_all_te < 0.01))

    # Natural doublets vs singlets discrimination via inverse Simpson in clean non_stim subspace
    def _eff_k(c_sub: np.ndarray) -> np.ndarray:
        clin = c_sub[:, non_stim]
        p = clin / np.maximum(clin.sum(axis=1, keepdims=True), 1e-8)
        return 1.0 / np.maximum(np.sum(p ** 2, axis=1), 1e-8)

    ek_sng, ek_dbl = _eff_k(c_te), _eff_k(c_dbl)
    dbl_auc = float(roc_auc_score(
        np.concatenate([np.zeros(len(ek_sng)), np.ones(len(ek_dbl))]),
        np.concatenate([ek_sng, ek_dbl]),
    ))

    # Synthetic count-level mixtures: cosine against 50/50 lineage centroid blend & Top-2 centroid recall
    c_mix_lin_l2 = _l2_rows(c_mix[:, non_stim])
    sim_mix = c_mix_lin_l2 @ centroids.T
    mix_cos = np.zeros(len(c_mix), dtype=np.float32)
    mix_rec2 = np.zeros(len(c_mix), dtype=np.float32)
    for i in range(len(c_mix)):
        ta, tb = mix_a[i], mix_b[i]
        target_vec = centroids[type_to_idx[ta]] + centroids[type_to_idx[tb]]
        target_vec /= max(float(np.linalg.norm(target_vec)), 1e-8)
        mix_cos[i] = float(np.dot(c_mix_lin_l2[i], target_vec))
        top2 = {lin_types[pos] for pos in np.argsort(sim_mix[i])[::-1][:2]}
        mix_rec2[i] = len(top2 & {ta, tb}) / 2.0

    return {
        "metrics": {
            "ifn_prog": ifn_idx,
            "n_stim_progs": len(stim_set),
            "ifn_auc": round(ifn_auc, 4),
            "ifn_fold": round(ifn_fold, 3),
            "ifn_ct_eta2": round(ifn_ct_eta2, 4),
            "ctrl_lin_margin": round(float(margins[s_te == "ctrl"].mean()), 4),
            "stim_lin_margin": round(float(margins[s_te == "stim"].mean()), 4),
            "top2_mass": round(top2_mass, 4),
            "sparsity_lt1pct": round(sparsity_lt1pct, 4),
            "dbl_auc": round(dbl_auc, 4),
            "mix_cos": round(float(mix_cos.mean()), 4),
            "mix_recall2": round(float(mix_rec2.mean()), 4),
        },
        "non_stim_progs": non_stim,
    }
