"""signfold v3.0 step 3: train disentangled gene-invariant mechanism models &
full-2,809-gene multi-modal priors strictly on glof, run controlled modality
ablations, validate against actual jennie, official logofunc, proteinmpnn,
saprot, esm-2, foldx, and alphamissense on strictly untouched multi-domain
benchmarks with gene-level statistical testing, and export zero-pickle v3 models.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.conformal import MondrianConformalCalibrator
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
    safe_auc,
    safe_auprc,
)

WORK = Path("/content/work_v3")
DATA = WORK / "data"
FEAT = WORK / "features"
OUT = WORK / "results"
EXPORT = WORK / "export_v3_models"
OUT.mkdir(parents=True, exist_ok=True)
EXPORT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# FEATURE DEFINITIONS (STRICT SEPARATION: SITE-ONLY vs PROTEIN-LEVEL vs GNOMAD)
# =============================================================================
META_COLS = {
    "VARIANTKEY", "LABEL", "ENSG", "GENE_SYMBOL", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT",
    "uniprot_id", "seq_len", "seq_match", "family_cluster", "has_pdb", "is_bidir_gene",
    "y", "fold_gene", "fold_family", "Gene", "Uniprot_id", "Uniprot_variant", "am_score",
    "in_glof_gene", "in_glof_var", "ref_aa", "pos", "alt_aa", "gene", "y_dir", "y_path",
    "data_source", "logofunc_gof", "logofunc_lof", "logofunc_neu", "logofunc_dir",
    "foldx_ddg", "esm1b_llr", "assay", "dms_score", "dms_bin",
    "jennie_path", "jennie_dir", "jennie_p_neu", "jennie_p_lof", "jennie_p_gof",
}


def partition_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    site_cols, prot_cols, gnomad_cols = [], [], []
    for c in df.columns:
        if c in META_COLS or not np.issubdtype(df[c].dtype, np.number):
            continue
        if c.startswith("gnomad_"):
            gnomad_cols.append(c)
        elif c.startswith("prot_"):
            prot_cols.append(c)
        else:
            site_cols.append(c)
    return sorted(site_cols), sorted(prot_cols), sorted(gnomad_cols)


def gene_center_matrix(X: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """subtract per-gene feature mean so models cannot exploit between-gene offsets."""
    Xc = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    df_tmp = pd.DataFrame(Xc)
    means = df_tmp.groupby(genes).transform("mean").to_numpy(dtype=np.float32)
    return Xc - means


def fit_nonneg_logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.05) -> Tuple[np.ndarray, float]:
    """l2-regularized logistic calibration with strict non-negative weights w >= 0."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    K = X.shape[1]

    def obj(params):
        w, b = params[:K], params[K]
        z = np.clip(X @ w + b, -30.0, 30.0)
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * float(np.sum(w * w))
        diff = (expit(z) - y) / len(y)
        return loss, np.append(X.T @ diff + l2 * w, float(np.sum(diff)))

    init = np.append(np.full(K, 1.0 / max(K, 1)), 0.0)
    bounds = [(0.0, 8.0)] * K + [(-10.0, 10.0)]
    res = minimize(obj, init, method="L-BFGS-B", jac=True, bounds=bounds)
    return res.x[:K].astype(np.float64), float(res.x[K])


def fit_nonneg_within_gene_rank(X: np.ndarray, y: np.ndarray, genes: np.ndarray, l2: float = 0.15) -> np.ndarray:
    """non-negative convex weights w >= 0 directly minimizing equal-gene-weighted pairwise ranknet loss."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int32)
    K = X.shape[1]

    diffs, weights = [], []
    for g in np.unique(genes):
        idx = np.where(genes == g)[0]
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        d_flat = (X[pos][:, None, :] - X[neg][None, :, :]).reshape(-1, K)
        diffs.append(d_flat)
        weights.append(np.full(len(d_flat), 1.0 / len(d_flat), dtype=np.float64))

    D = np.concatenate(diffs, axis=0)
    W = np.concatenate(weights, axis=0)
    W = W / W.sum()

    def obj(w):
        z = np.clip(D @ w, -30.0, 30.0)
        loss = float(np.sum(W * np.logaddexp(0.0, -z))) + 0.5 * l2 * float(np.sum((w - 1.0 / K) ** 2))
        grad = -(D.T @ (W * expit(-z))) + l2 * (w - 1.0 / K)
        return loss, grad

    init = np.full(K, 1.0 / K, dtype=np.float64)
    res = minimize(obj, init, method="L-BFGS-B", jac=True, bounds=[(0.0, 5.0)] * K)
    w = res.x
    return (w / w.sum()).astype(np.float64) if w.sum() > 1e-8 else np.full(K, 1.0 / K)


# =============================================================================
# CORE LEARNERS (STRICTLY GENE-INVARIANT SITE MECHANISM + FULL 2,809-GENE PRIOR)
# =============================================================================
def build_pairwise_data(X_s: np.ndarray, y_dir: np.ndarray, genes: np.ndarray, max_pairs_per_gene: int = 300, seed: int = 42):
    """construct equal-gene-weighted within-gene (gof, lof) pairwise training arrays."""
    dr, dy, dw = [], [], []
    cbi, cby, cbg, cbp, cbpw = [], [], [], [], []
    lc, gc = 0, 0
    for gn in np.unique(genes):
        idxs = np.where(genes == gn)[0]
        pi, ni = idxs[y_dir[idxs] == 1], idxs[y_dir[idxs] == 0]
        if len(pi) == 0 or len(ni) == 0:
            continue
        pairs = [(int(a), int(b)) for a in pi for b in ni]
        if len(pairs) > max_pairs_per_gene:
            sel = np.random.default_rng(seed + gc).choice(len(pairs), max_pairs_per_gene, replace=False)
            pairs = [pairs[int(k)] for k in sel]
        pw = 1.0 / len(pairs)
        for a, b in pairs:
            dx = X_s[a] - X_s[b]
            dr.extend([dx, -dx]); dy.extend([1, 0]); dw.extend([pw, pw])
        gm = np.concatenate([pi, ni])
        pm = {int(o): lc + k for k, o in enumerate(pi)}
        nm = {int(o): lc + len(pi) + k for k, o in enumerate(ni)}
        cbi.extend(gm.tolist()); cby.extend([1.0] * len(pi) + [0.0] * len(ni)); cbg.extend([gc] * len(gm))
        for a, b in pairs:
            cbp.append((pm[a], nm[b])); cbpw.append(pw)
        lc += len(gm); gc += 1
    dw_a = np.array(dw, dtype=np.float64)
    dw_a /= (dw_a.mean() + 1e-12)
    return (
        np.stack(dr), np.array(dy, dtype=np.int32), dw_a,
        np.array(cbi, dtype=np.int64), np.array(cby, dtype=np.float32),
        np.array(cbg, dtype=np.int32), cbp, np.array(cbpw, dtype=np.float32),
    )


def fit_within_gene_experts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    rel_idx: np.ndarray,
    eval_list: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[List[Dict[str, np.ndarray]], dict]:
    """train 4 low-variance gene-invariant mechanism experts strictly on training fold.

    experts:
      1. clogit: exact stratified conditional logistic regression on (x_gof - x_lof)
      2. pair_cat: shallow PairLogitPairwise CatBoostRanker (depth=3, l2=25)
      3. pair_lgb: shallow LightGBM trained strictly on within-protein-invariant columns
         (rel_idx: z-scores, percentiles, contrasts, aa chemistry) across bidirectional genes
         so train and single-variant test distributions match identically
      4. site_gbdt: strongly regularized gene-balanced LightGBM + CatBoost on site physics
    """
    X_tr_clean = np.nan_to_num(X_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc = StandardScaler().fit(X_tr_clean)
    X_tr_s = np.clip(sc.transform(X_tr_clean), -6.0, 6.0).astype(np.float32)

    # 1. exact stratified conditional logistic regression on within-gene pairs (nested-CV C)
    dr, dy, dw, cbi, cby, cbg, cbp, cbpw = build_pairwise_data(X_tr_s, y_tr, g_tr, max_pairs_per_gene=350, seed=seed)
    bi_genes = np.unique(g_tr[cbi])
    rng_c = np.random.default_rng(seed)
    perm_g = rng_c.permutation(bi_genes)
    g_splits = np.array_split(perm_g, 3)
    best_c, best_auc = 0.015, -1.0
    for C_cand in (0.005, 0.015, 0.05, 0.15):
        inner_aucs = []
        for sp in g_splits:
            val_set = set(sp.tolist())
            m_val = np.isin(g_tr, list(val_set))
            m_sub = ~m_val
            dr_s, dy_s, dw_s, *_ = build_pairwise_data(X_tr_s[m_sub], y_tr[m_sub], g_tr[m_sub], max_pairs_per_gene=200, seed=seed)
            if len(dr_s) == 0:
                continue
            lr_i = LogisticRegression(C=C_cand, fit_intercept=False, max_iter=300).fit(dr_s, dy_s, sample_weight=dw_s)
            sc_v = X_tr_s[m_val] @ lr_i.coef_[0]
            wg_v = evaluate_within_gene_bidirectional(y_tr[m_val], sc_v, g_tr[m_val])
            if not np.isnan(wg_v["mean_per_gene_auroc"]):
                inner_aucs.append(wg_v["mean_per_gene_auroc"])
        if inner_aucs and np.mean(inner_aucs) > best_auc:
            best_auc = float(np.mean(inner_aucs))
            best_c = C_cand

    lr_clogit = LogisticRegression(C=best_c, fit_intercept=False, max_iter=500).fit(dr, dy, sample_weight=dw)
    w_clogit = lr_clogit.coef_[0].astype(np.float32)

    # 2. shallow PairLogitPairwise CatBoostRanker (mathematically blind to gene-constant offsets!)
    cb_rank = CatBoostRanker(
        loss_function="PairLogitPairwise",
        iterations=350, learning_rate=0.03, depth=3, l2_leaf_reg=25.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(Pool(X_tr_clean[cbi], label=cby, group_id=cbg, pairs=cbp, pairs_weight=cbpw))

    # 3. shallow bidirectional-only LightGBM on strictly within-protein-invariant columns (zero train/test mismatch!)
    bi_mask = np.zeros(len(y_tr), dtype=bool)
    bi_w = np.zeros(len(y_tr), dtype=np.float64)
    for gn in bi_genes:
        m = g_tr == gn
        n1, n0 = int((y_tr[m] == 1).sum()), int((y_tr[m] == 0).sum())
        if n1 > 0 and n0 > 0:
            bi_mask |= m
            bi_w[m & (y_tr == 1)] = 0.5 / n1
            bi_w[m & (y_tr == 0)] = 0.5 / n0
    bi_w_sub = (bi_w[bi_mask] / (bi_w[bi_mask].mean() + 1e-12)).astype(np.float32)
    lgb_pair = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.025, num_leaves=7, max_depth=3,
        min_child_samples=25, subsample=0.75, subsample_freq=1, colsample_bytree=0.65,
        reg_alpha=2.0, reg_lambda=25.0, random_state=seed, n_jobs=-1, verbose=-1,
    ).fit(X_tr_clean[bi_mask][:, rel_idx], y_tr[bi_mask], sample_weight=bi_w_sub)

    # 4. regularized site-physics GBDT (uses ALL training pathogenic variants with inverse-gene-count weights)
    s_g = pd.Series(g_tr)
    cnt = s_g.map(s_g.value_counts()).to_numpy(dtype=np.float64)
    w_s = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w_s = np.where(np.isin(g_tr, bi_genes), w_s * 2.5, w_s)
    w_s = np.where(y_tr == 1, w_s * (w_s[y_tr == 0].sum() / max(w_s[y_tr == 1].sum(), 1e-6)), w_s)
    w_s = (w_s / (w_s.mean() + 1e-12)).astype(np.float32)

    lgb_site = lgb.LGBMClassifier(
        n_estimators=420, learning_rate=0.025, num_leaves=15, max_depth=4,
        min_child_samples=40, subsample=0.75, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=2.0, reg_lambda=15.0, random_state=seed, n_jobs=-1, verbose=-1,
    ).fit(X_tr_clean, y_tr, sample_weight=w_s)

    cat_site = CatBoostClassifier(
        iterations=550, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(X_tr_clean, y_tr, sample_weight=w_s)

    eps = 1e-5
    outs = []
    for X_ev, g_ev in eval_list:
        Xe = np.nan_to_num(X_ev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        Xe_s = np.clip(sc.transform(Xe), -6.0, 6.0).astype(np.float32)
        p_lgb_p = lgb_pair.predict_proba(Xe[:, rel_idx])[:, 1]
        p_lgb_s = lgb_site.predict_proba(Xe)[:, 1]
        p_cat_s = cat_site.predict_proba(Xe)[:, 1]
        outs.append({
            "clogit": (Xe_s @ w_clogit).astype(np.float64),
            "pair_cat": cb_rank.predict(Xe).astype(np.float64),
            "pair_lgb": logit(np.clip(p_lgb_p, eps, 1 - eps)),
            "site_lgb": logit(np.clip(p_lgb_s, eps, 1 - eps)),
            "site_cat": logit(np.clip(p_cat_s, eps, 1 - eps)),
        })

    models = {
        "sc": sc, "w_clogit": w_clogit, "best_c": best_c, "rel_idx": rel_idx,
        "cb_rank": cb_rank, "lgb_pair": lgb_pair,
        "lgb_site": lgb_site, "cat_site": cat_site,
    }
    return outs, models


def fit_gene_prior_v3(
    df_gene_tr: pd.DataFrame,
    h_mean_tr: np.ndarray,
    h_std_tr: np.ndarray,
    gof_frac_tr: np.ndarray,
    tab_cols: List[str],
    eval_tuples: List[Tuple[pd.DataFrame, np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[List[np.ndarray], dict]:
    """multi-modal unseen-gene prior trained on unique genes (ALL 2,809 GLOF genes!).

    combines:
      1. HistGradientBoostingClassifier on SVD-64 ESM-2 + 3D/PeSTo/UniProt (+ optional gnomAD)
      2. L2-regularized LogisticRegression on full 2,560-d L2-norm ESM-2 (mean+std) + tabular
      3. CatBoostClassifier on SVD-48 ESM-2 + tabular (native NaN handling for genes without PDB!)
    """
    def norm_rows(m: np.ndarray) -> np.ndarray:
        m = np.nan_to_num(m.astype(np.float32), nan=0.0)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)

    X_tab_raw = df_gene_tr[tab_cols].to_numpy(dtype=np.float32)
    medians = np.nanmedian(X_tab_raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians).astype(np.float32)
    X_tab_imp = np.where(np.isnan(X_tab_raw), medians[None, :], X_tab_raw)
    sc_t = StandardScaler().fit(X_tab_imp)
    Xt_s = np.clip(sc_t.transform(X_tab_imp), -5.0, 5.0).astype(np.float32)

    hm = norm_rows(h_mean_tr)
    hs = norm_rows(h_std_tr)
    h_all = np.concatenate([hm, hs * 0.6], axis=1)

    svd = TruncatedSVD(n_components=48, random_state=seed).fit(h_all)
    h_svd = svd.transform(h_all).astype(np.float32)

    # exact fractional cross-entropy duplication (unique genes weighted equally!)
    y_fit = np.concatenate([np.ones(len(gof_frac_tr)), np.zeros(len(gof_frac_tr))])
    w_fit = np.concatenate([gof_frac_tr, 1.0 - gof_frac_tr])
    m = w_fit > 1e-6
    y_fit, w_fit = y_fit[m], w_fit[m]
    w_fit = np.where(y_fit == 1, w_fit * (w_fit[y_fit == 0].sum() / max(w_fit[y_fit == 1].sum(), 1e-6)), w_fit)

    # 1. full-spectrum L2 logistic (2,560-d ESM-2 + tabular)
    Z_lr = np.concatenate([Xt_s * 0.40, hm, hs * 0.55], axis=1)
    Z_lr_fit = np.concatenate([Z_lr, Z_lr], axis=0)[m]
    lr_strong = LogisticRegression(C=0.20, max_iter=600).fit(Z_lr_fit, y_fit, sample_weight=w_fit)
    lr_med = LogisticRegression(C=1.0, max_iter=600).fit(Z_lr_fit, y_fit, sample_weight=w_fit)

    # 2. CatBoost on raw NaN-preserving tabular + SVD-48 ESM-2
    G_tree = np.concatenate([X_tab_raw, h_svd], axis=1)
    G_tree_fit = np.concatenate([G_tree, G_tree], axis=0)[m]
    cat_g = CatBoostClassifier(
        iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(G_tree_fit, y_fit, sample_weight=w_fit)

    # 3. LightGBM on raw NaN-preserving tabular + SVD-48 ESM-2 (exact portable zero-pickle JSON export!)
    lgb_g = lgb.LGBMClassifier(
        n_estimators=260, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=10.0, random_state=seed, n_jobs=-1, verbose=-1,
    ).fit(G_tree_fit, y_fit, sample_weight=w_fit)

    eps = 1e-5
    outs = []
    for df_ev, hm_ev, hs_ev in eval_tuples:
        xt_r = df_ev[tab_cols].to_numpy(dtype=np.float32)
        xt_i = np.where(np.isnan(xt_r), medians[None, :], xt_r)
        xt_s = np.clip(sc_t.transform(xt_i), -5.0, 5.0).astype(np.float32)
        hm_n, hs_n = norm_rows(hm_ev), norm_rows(hs_ev)
        h_a = np.concatenate([hm_n, hs_n * 0.6], axis=1)
        Z_ev = np.concatenate([xt_s * 0.40, hm_n, hs_n * 0.55], axis=1)
        Gt_ev = np.concatenate([xt_r, svd.transform(h_a).astype(np.float32)], axis=1)

        p1 = lr_strong.predict_proba(Z_ev)[:, 1]
        p2 = lr_med.predict_proba(Z_ev)[:, 1]
        p3 = cat_g.predict_proba(Gt_ev)[:, 1]
        p4 = lgb_g.predict_proba(Gt_ev)[:, 1]
        l_ens = (
            0.25 * logit(np.clip(p1, eps, 1 - eps))
            + 0.15 * logit(np.clip(p2, eps, 1 - eps))
            + 0.35 * logit(np.clip(p3, eps, 1 - eps))
            + 0.25 * logit(np.clip(p4, eps, 1 - eps))
        )
        outs.append(expit(l_ens))

    bundle = {
        "tab_cols": tab_cols, "medians": medians, "sc_t": sc_t, "svd": svd,
        "lr_strong": lr_strong, "lr_med": lr_med, "cat_g": cat_g, "lgb_g": lgb_g,
    }
    return outs, bundle


def fit_pathogenicity_v3(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_list: List[np.ndarray],
    seed: int = 42,
) -> Tuple[List[np.ndarray], dict]:
    """train upgraded pathogenicity ensemble (LGBM + CatBoost) on 6-modality site physics."""
    Xt = np.nan_to_num(X_tr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clf_l = lgb.LGBMClassifier(
        n_estimators=650, learning_rate=0.035, num_leaves=47, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.0,
        random_state=seed, n_jobs=-1, verbose=-1,
    ).fit(Xt, y_tr)
    clf_c = CatBoostClassifier(
        iterations=750, learning_rate=0.04, depth=6, l2_leaf_reg=6.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(Xt, y_tr)

    eps = 1e-5
    outs = []
    for Xe in eval_list:
        Xec = np.nan_to_num(Xe.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        pl = clf_l.predict_proba(Xec)[:, 1]
        pc = clf_c.predict_proba(Xec)[:, 1]
        outs.append(expit(0.5 * logit(np.clip(pl, eps, 1 - eps)) + 0.5 * logit(np.clip(pc, eps, 1 - eps))))
    return outs, {"lgb": clf_l, "cat": clf_c}


# =============================================================================
# CONTROLLED MODALITY ABLATION LADDER (PROVES NOVELTY OF EACH V3 COMPONENT!)
# =============================================================================
def run_modality_ablation_ladder(glof: pd.DataFrame, site_cols: List[str]) -> List[dict]:
    print("\n=== [ABLATION LADDER] CONTROLLED 6-MODALITY CONTRIBUTION (GLOF 5-FOLD GENE-DISJOINT) ===", flush=True)
    m_p = glof["y"].to_numpy() != 0
    sub = glof[m_p].reset_index(drop=True)
    y_d = (sub["y"].to_numpy() == 2).astype(int)
    genes = sub["GENE_SYMBOL"].to_numpy()
    folds = sub["fold_gene"].to_numpy(dtype=np.int32)

    c_seq = [c for c in site_cols if c.startswith(("esm2_", "aa_")) and "shell8" not in c]
    c_3d = sorted(set(c_seq) | {c for c in site_cols if c.startswith(("plddt", "rsa", "cn", "hse", "dir_", "depth", "dist_cent", "pocket", "is_", "gnm_", "graph_", "contrast_plddt", "contrast_rsa", "inter_steric", "inter_pro", "inter_surf")) or c in ("esm2_shell8_z", "esm2_site_minus_shell8")})
    c_stab = sorted(set(c_3d) | {c for c in site_cols if c.startswith(("ddg_", "mpnn_", "bb_ent", "ctx_ent", "contrast_ddg", "contrast_esm_minus_mpnn", "contrast_ev_minus_ddg", "inter_charge", "inter_hinge", "zs_3d"))})
    c_saprot = sorted(set(c_stab) | {c for c in site_cols if "saprot" in c})
    c_pesto = sorted(set(c_saprot) | {c for c in site_cols if "pesto" in c})
    c_all = list(site_cols)  # adds UniProt 3D functional-site distances!

    tiers = [
        ("1. Sequence-Only (ESM-2 LLR + AA chemistry)", c_seq),
        ("2. + 3D Geometry, RSA, GNM & Contact Graph", c_3d),
        ("3. + ThermoMPNN ddG & Masked-Self ProteinMPNN", c_stab),
        ("4. + SaProt 650M AF2 (3Di+AA Structure-Aware PLM)", c_saprot),
        ("5. + PeSTo 5-Ch 3D Quaternary Interfaces", c_pesto),
        ("6. + UniProt 3D Functional-Site Distances (Full Site)", c_all),
    ]
    rows = []
    for title, cols in tiers:
        X = np.nan_to_num(sub[cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        oof_s = np.zeros(len(sub), dtype=np.float64)
        oof_cl = np.zeros(len(sub), dtype=np.float64)
        for f in range(5):
            tr, te = folds != f, folds == f
            sc = StandardScaler().fit(X[tr])
            Xtr_s = np.clip(sc.transform(X[tr]), -6.0, 6.0)
            Xte_s = np.clip(sc.transform(X[te]), -6.0, 6.0)
            # gene-matched conditional logit
            dr, dy, dw, *_ = build_pairwise_data(Xtr_s, y_d[tr], genes[tr], max_pairs_per_gene=300, seed=42 + f)
            lr_c = LogisticRegression(C=0.02, fit_intercept=False, max_iter=400).fit(dr, dy, sample_weight=dw)
            oof_cl[te] = Xte_s @ lr_c.coef_[0]
            # regularized site GBDT
            s_g = pd.Series(genes[tr])
            cnt = s_g.map(s_g.value_counts()).to_numpy(dtype=np.float64)
            w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
            w = np.where(y_d[tr] == 1, w * (w[y_d[tr] == 0].sum() / max(w[y_d[tr] == 1].sum(), 1e-6)), w)
            clf = lgb.LGBMClassifier(
                n_estimators=350, learning_rate=0.03, num_leaves=15, max_depth=4,
                min_child_samples=40, subsample=0.75, subsample_freq=1, colsample_bytree=0.6,
                reg_alpha=2.0, reg_lambda=15.0, random_state=42 + f, n_jobs=-1, verbose=-1,
            ).fit(X[tr], y_d[tr], sample_weight=w)
            oof_s[te] = clf.predict_proba(X[te])[:, 1]
        wg_s = evaluate_within_gene_bidirectional(y_d, oof_s, genes)
        wg_c = evaluate_within_gene_bidirectional(y_d, oof_cl, genes)
        row = {
            "ablation": title,
            "n_features": len(cols),
            "site_dir_auroc": round(safe_auc(y_d, oof_s), 4),
            "site_wg_mean": wg_s["mean_per_gene_auroc"],
            "site_wg_ge5": wg_s["ge5_mean_per_gene_auroc"],
            "clogit_wg_mean": wg_c["mean_per_gene_auroc"],
            "clogit_wg_ge5": wg_c["ge5_mean_per_gene_auroc"],
            "clogit_wg_dm": wg_c["within_gene_demeaned_auroc"],
        }
        rows.append(row)
        print(
            f"  {title:54s} (d={len(cols):3d}) | SiteDir={row['site_dir_auroc']:.4f} | "
            f"CLogit WG={row['clogit_wg_mean']:.4f} (ge5={row['clogit_wg_ge5']:.4f}, dm={row['clogit_wg_dm']:.4f})",
            flush=True,
        )
    return rows


# =============================================================================
# MAIN V3 TRAINING, UNTOUCHED MULTI-COHORT GENE-LEVEL AUDIT & PORTABLE EXPORT
# =============================================================================
def main() -> None:
    print("[signfold v3.0] loading v3 master feature tables...", flush=True)
    glof_all = pd.read_parquet(DATA / "glof_all.parquet")
    glof = pd.read_parquet(FEAT / "v3_master_glof.parquet")
    hgmd_dir = pd.read_parquet(FEAT / "v3_master_hgmd_dir.parquet")
    hgmd_path = pd.read_parquet(FEAT / "v3_master_hgmd_path.parquet")
    premode = pd.read_parquet(FEAT / "v3_master_premode.parquet")
    dms = pd.read_parquet(FEAT / "v3_master_dms.parquet")
    gene_feat_tbl = pd.read_parquet(FEAT / "v3_protein_gene_features.parquet")

    site_cols, prot_cols, gnomad_cols = partition_columns(glof)
    # strictly within-protein-invariant columns for pair_lgb (zero gene offset, zero train/test mismatch)
    rel_cols = [
        c for c in site_cols
        if c.endswith(("_z", "_pct", "_z_prot", "_rel_site"))
        or c.startswith(("contrast_", "aa_", "inter_"))
        or "minus_" in c
    ]
    rel_idx = np.array([site_cols.index(c) for c in rel_cols], dtype=np.int64)
    print(f"  feature partition: site={len(site_cols)} (within-protein-invariant={len(rel_cols)}), prot={len(prot_cols)}, gnomad={len(gnomad_cols)}", flush=True)

    # load full-length protein ESM-2 mean/std embeddings
    ez = np.load(FEAT / "protein_mean_std_esm2.npz", allow_pickle=False)
    u2i = {str(u): i for i, u in enumerate(ez["uids"])}
    E_mean = ez["mean_emb"]
    E_std = ez["std_emb"]

    def get_prot_embs(uids: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        idxs = np.array([u2i.get(str(u), -1) for u in uids], dtype=np.int64)
        hm = np.zeros((len(uids), 1280), dtype=np.float32)
        hs = np.zeros((len(uids), 1280), dtype=np.float32)
        ok = idxs >= 0
        hm[ok] = E_mean[idxs[ok]].astype(np.float32)
        hs[ok] = E_std[idxs[ok]].astype(np.float32)
        return hm, hs

    # 1. controlled 6-modality ablation ladder on GLOF
    ablation_rows = run_modality_ablation_ladder(glof, site_cols)

    # 2. build FULL 2,809-gene training table for unseen-gene prior (ZERO dropped GLOF genes!)
    glof_dir_all = glof_all[glof_all["y"] != 0].copy()
    gene_agg = glof_dir_all.groupby("GENE_SYMBOL", sort=True).agg(
        uniprot_id=("uniprot_id", "first"),
        fold_gene=("fold_gene", "first"),
        fold_family=("fold_family", "first"),
        n_gof=("y", lambda s: int((s == 2).sum())),
        n_lof=("y", lambda s: int((s == 1).sum())),
    ).reset_index()
    gene_agg["gof_frac"] = gene_agg["n_gof"] / (gene_agg["n_gof"] + gene_agg["n_lof"])

    # join protein-level features + gnomAD v4.1 onto ALL 2,809 unique genes
    g_by_u = gene_feat_tbl.drop_duplicates("uniprot_id").set_index("uniprot_id")
    g_by_g = gene_feat_tbl.drop_duplicates("gene_symbol").set_index("gene_symbol")
    gnomad_df = pd.read_parquet(DATA / "gnomad_v4_constraint.parquet").set_index("gene")

    tab_3d_cols = sorted([c for c in prot_cols if c in gene_feat_tbl.columns])
    tab_gn_cols = sorted([c for c in gnomad_cols if c in gnomad_df.columns])
    tab_all_cols = tab_3d_cols + tab_gn_cols

    def attach_gene_table(df_in: pd.DataFrame, gcol: str, ucol: str) -> pd.DataFrame:
        out = pd.DataFrame(index=df_in.index)
        for c in tab_3d_cols:
            out[c] = df_in[ucol].map(g_by_u[c]).astype(np.float32)
        for c in tab_gn_cols:
            out[c] = df_in[gcol].map(gnomad_df[c]).astype(np.float32)
        return out

    G_agg_tab = attach_gene_table(gene_agg, "GENE_SYMBOL", "uniprot_id")
    hm_agg, hs_agg = get_prot_embs(gene_agg["uniprot_id"])

    G_glof_tab = attach_gene_table(glof, "GENE_SYMBOL", "uniprot_id")
    hm_glof, hs_glof = get_prot_embs(glof["uniprot_id"])

    ext_dfs = {"hgmd_dir": hgmd_dir, "hgmd_path": hgmd_path, "premode": premode, "dms": dms}
    ext_G = {k: attach_gene_table(d, "gene", "uniprot_id") for k, d in ext_dfs.items()}
    ext_hm = {k: get_prot_embs(d["uniprot_id"]) for k, d in ext_dfs.items()}
    ext_X = {k: d[site_cols].to_numpy(dtype=np.float32) for k, d in ext_dfs.items()}

    # 3. 5-fold gene-disjoint & paralog-family-disjoint CV strictly on GLOF!
    y_all = glof["y"].to_numpy(dtype=np.int32)
    m_path = y_all != 0
    y_path = (y_all != 0).astype(int)
    y_dir = (y_all == 2).astype(int)
    genes = glof["GENE_SYMBOL"].to_numpy()
    X_glof = glof[site_cols].to_numpy(dtype=np.float32)

    def run_full_v3_cv(fold_col: str, score_externals: bool = False):
        print(f"\n=== [TRAINING SIGNFOLD V3.0] 5-FOLD {fold_col.upper()} ===", flush=True)
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        agg_folds = gene_agg[fold_col].to_numpy(dtype=np.int32)

        exp_keys = ["clogit", "pair_cat", "pair_lgb", "site_lgb", "site_cat"]
        oof_exp = {k: np.zeros(len(glof), dtype=np.float64) for k in exp_keys}
        oof_gp_no_gn = np.zeros(len(glof), dtype=np.float64)
        oof_gp_full = np.zeros(len(glof), dtype=np.float64)
        oof_path = np.zeros(len(glof), dtype=np.float64)

        ext_exp = {en: {k: np.zeros(len(d), dtype=np.float64) for k in exp_keys} for en, d in ext_dfs.items()} if score_externals else None
        ext_gp_no_gn = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None
        ext_gp_full = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None
        ext_path = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None

        ext_order = list(ext_dfs.keys())

        for f in range(5):
            tr = folds != f
            te = folds == f
            tr_d = tr & m_path

            # A. site within-gene experts (ZERO gene/gnomAD features!)
            eval_s = [(X_glof[te], genes[te])]
            if score_externals:
                eval_s.extend([(ext_X[en], ext_dfs[en]["gene"].to_numpy()) for en in ext_order])
            s_outs, _ = fit_within_gene_experts(X_glof[tr_d], y_dir[tr_d], genes[tr_d], rel_idx, eval_s, seed=42 + f)
            for k in exp_keys:
                oof_exp[k][te] = s_outs[0][k]
            if score_externals:
                for ei, en in enumerate(ext_order):
                    for k in exp_keys:
                        ext_exp[en][k] += s_outs[1 + ei][k] / 5.0

            # B. unseen-gene prior (ALL ~2,240 training genes per fold!): NO gnomAD vs +gnomAD v4.1
            tr_g = agg_folds != f
            ev_g = [(G_glof_tab.iloc[te], hm_glof[te], hs_glof[te])]
            if score_externals:
                ev_g.extend([(ext_G[en], ext_hm[en][0], ext_hm[en][1]) for en in ext_order])

            gp_no_outs, _ = fit_gene_prior_v3(G_agg_tab.iloc[tr_g], hm_agg[tr_g], hs_agg[tr_g], gene_agg["gof_frac"].to_numpy()[tr_g], tab_3d_cols, ev_g, seed=100 + f)
            gp_fu_outs, _ = fit_gene_prior_v3(G_agg_tab.iloc[tr_g], hm_agg[tr_g], hs_agg[tr_g], gene_agg["gof_frac"].to_numpy()[tr_g], tab_all_cols, ev_g, seed=200 + f)
            oof_gp_no_gn[te] = gp_no_outs[0]
            oof_gp_full[te] = gp_fu_outs[0]
            if score_externals:
                for ei, en in enumerate(ext_order):
                    ext_gp_no_gn[en] += gp_no_outs[1 + ei] / 5.0
                    ext_gp_full[en] += gp_fu_outs[1 + ei] / 5.0

            # C. pathogenicity model (6-modality site physics, ZERO gene/gnomAD shortcut!)
            ev_p = [X_glof[te]] + ([ext_X[en] for en in ext_order] if score_externals else [])
            p_outs, _ = fit_pathogenicity_v3(X_glof[tr], y_path[tr], ev_p, seed=300 + f)
            oof_path[te] = p_outs[0]
            if score_externals:
                for ei, en in enumerate(ext_order):
                    ext_path[en] += p_outs[1 + ei] / 5.0

            print(
                f"  [{fold_col} fold {f}] path={safe_auc(y_path[te], oof_path[te]):.4f} | "
                f"gp_noGN={safe_auc(y_dir[te & m_path], oof_gp_no_gn[te & m_path]):.4f} | "
                f"gp_full={safe_auc(y_dir[te & m_path], oof_gp_full[te & m_path]):.4f} | "
                f"clogit_WG={evaluate_within_gene_bidirectional(y_dir[te & m_path], oof_exp['clogit'][te & m_path], genes[te & m_path])['mean_per_gene_auroc']:.4f}",
                flush=True,
            )

        # D. strict non-negative convex RankNet & Bayes fusion (fit strictly inside training folds!)
        # 8 gene-invariant site signals: 5 trained experts + 3 zero-shot foundation axes (mpnn, saprot, esm2)!
        eps = 1e-5
        raw_site_g = [
            oof_exp["clogit"], oof_exp["pair_cat"], oof_exp["pair_lgb"],
            oof_exp["site_lgb"], oof_exp["site_cat"],
            glof["mpnn_ctx_llr_z_prot"].to_numpy(dtype=np.float64),
            glof["saprot_llr_z_prot"].to_numpy(dtype=np.float64),
            glof["esm2_llr_z_prot"].to_numpy(dtype=np.float64),
        ]
        l_gp_nogn = logit(np.clip(oof_gp_no_gn, eps, 1 - eps))
        l_gp_full = logit(np.clip(oof_gp_full, eps, 1 - eps))
        raw_all_g = raw_site_g + [l_gp_nogn, l_gp_full]

        oof_wg = np.zeros(len(glof), dtype=np.float64)
        oof_site = np.zeros(len(glof), dtype=np.float64)
        oof_full_nogn = np.zeros(len(glof), dtype=np.float64)
        oof_full = np.zeros(len(glof), dtype=np.float64)

        ext_wg = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None
        ext_site = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None
        ext_full_nogn = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None
        ext_full = {en: np.zeros(len(d), dtype=np.float64) for en, d in ext_dfs.items()} if score_externals else None

        fusion_params = []
        for f in range(5):
            tr_d = (folds != f) & m_path
            te = folds == f

            mus = [float(np.nanmean(c[tr_d])) for c in raw_all_g]
            sds = [max(float(np.nanstd(c[tr_d])), 1e-6) for c in raw_all_g]
            Z = np.column_stack([(c - m) / s for c, m, s in zip(raw_all_g, mus, sds)])

            # 1. pure within-gene specialist: regularized non-negative convex RankNet over all 8 site signals
            w_wg = fit_nonneg_within_gene_rank(Z[tr_d, :8], y_dir[tr_d], genes[tr_d], l2=0.45)
            s_wg = Z[:, :8] @ w_wg
            aw, bw = fit_nonneg_logistic(s_wg[tr_d, None], y_dir[tr_d], l2=0.02)
            oof_wg[te] = expit(aw[0] * s_wg[te] + bw)

            # 2. gene-invariant site mechanism hybrid
            w_site, b_site = fit_nonneg_logistic(Z[tr_d, :8], y_dir[tr_d], l2=0.15)
            l_site = Z[:, :8] @ w_site + b_site
            oof_site[te] = expit(l_site[te])

            # 3. full bayes (NO gnomAD): site + 3D/PLM gene prior
            Xb_ng = np.column_stack([l_site, Z[:, 8]])
            wf_ng, bf_ng = fit_nonneg_logistic(Xb_ng[tr_d], y_dir[tr_d], l2=0.05)
            oof_full_nogn[te] = expit(Xb_ng[te] @ wf_ng + bf_ng)

            # 4. full bayes (+ gnomAD v4.1): site + full multi-modal gene prior
            Xb_fu = np.column_stack([l_site, Z[:, 9]])
            wf_fu, bf_fu = fit_nonneg_logistic(Xb_fu[tr_d], y_dir[tr_d], l2=0.05)
            oof_full[te] = expit(Xb_fu[te] @ wf_fu + bf_fu)

            fusion_params.append({
                "mus": mus, "sds": sds,
                "w_wg": w_wg.tolist(), "aw": float(aw[0]), "bw": float(bw),
                "w_site": w_site.tolist(), "b_site": float(b_site),
                "w_full_nogn": wf_ng.tolist(), "b_full_nogn": float(bf_ng),
                "w_full": wf_fu.tolist(), "b_full": float(bf_fu),
            })

            if score_externals:
                for en in ext_order:
                    ed = ext_dfs[en]
                    raw_e = [
                        ext_exp[en]["clogit"], ext_exp[en]["pair_cat"], ext_exp[en]["pair_lgb"],
                        ext_exp[en]["site_lgb"], ext_exp[en]["site_cat"],
                        ed["mpnn_ctx_llr_z_prot"].to_numpy(dtype=np.float64),
                        ed["saprot_llr_z_prot"].to_numpy(dtype=np.float64),
                        ed["esm2_llr_z_prot"].to_numpy(dtype=np.float64),
                        logit(np.clip(ext_gp_no_gn[en], eps, 1 - eps)),
                        logit(np.clip(ext_gp_full[en], eps, 1 - eps)),
                    ]
                    Ze = np.column_stack([(c - m) / s for c, m, s in zip(raw_e, mus, sds)])
                    sw_e = Ze[:, :8] @ w_wg
                    ls_e = Ze[:, :8] @ w_site + b_site
                    ext_wg[en] += expit(aw[0] * sw_e + bw) / 5.0
                    ext_site[en] += expit(ls_e) / 5.0
                    ext_full_nogn[en] += expit(np.column_stack([ls_e, Ze[:, 8]]) @ wf_ng + bf_ng) / 5.0
                    ext_full[en] += expit(np.column_stack([ls_e, Ze[:, 9]]) @ wf_fu + bf_fu) / 5.0

        return {
            "oof_path": oof_path, "oof_wg": oof_wg, "oof_site": oof_site,
            "oof_gp_nogn": oof_gp_no_gn, "oof_gp_full": oof_gp_full,
            "oof_full_nogn": oof_full_nogn, "oof_full": oof_full,
            "oof_exp": oof_exp, "fusion_params": fusion_params,
            "ext_path": ext_path, "ext_wg": ext_wg, "ext_site": ext_site,
            "ext_gp_nogn": ext_gp_no_gn, "ext_gp_full": ext_gp_full,
            "ext_full_nogn": ext_full_nogn, "ext_full": ext_full,
        }

    res_gene = run_full_v3_cv("fold_gene", score_externals=True)
    res_fam = run_full_v3_cv("fold_family", score_externals=False)

    # average learned fusion weights
    def avg_p(k):
        return np.mean([p[k] for p in res_gene["fusion_params"]], axis=0).tolist()

    fusion_avg = {
        "mus": avg_p("mus"), "sds": avg_p("sds"),
        "w_wg": avg_p("w_wg"), "aw": float(np.mean([p["aw"] for p in res_gene["fusion_params"]])), "bw": float(np.mean([p["bw"] for p in res_gene["fusion_params"]])),
        "w_site": avg_p("w_site"), "b_site": float(np.mean([p["b_site"] for p in res_gene["fusion_params"]])),
        "w_full_nogn": avg_p("w_full_nogn"), "b_full_nogn": float(np.mean([p["b_full_nogn"] for p in res_gene["fusion_params"]])),
        "w_full": avg_p("w_full"), "b_full": float(np.mean([p["b_full"] for p in res_gene["fusion_params"]])),
    }
    print("\n=== LEARNED NON-NEGATIVE V3 FUSION WEIGHTS ===", flush=True)
    print(json.dumps({
        "w_wg (clogit, pair_cat, pair_lgb, site_lgb, site_cat, mpnn_z, saprot_z, esm2_z)": [round(x, 3) for x in fusion_avg["w_wg"]],
        "w_site (same 8)": [round(x, 3) for x in fusion_avg["w_site"]],
        "w_full_nogn (site, gp_3d_plm)": [round(x, 3) for x in fusion_avg["w_full_nogn"]],
        "w_full (site, gp_plus_gnomad)": [round(x, 3) for x in fusion_avg["w_full"]],
    }, indent=2), flush=True)

    # =========================================================================
    # COMPREHENSIVE GENE-LEVEL STATISTICAL AUDIT ON GLOF + ALL UNTOUCHED DATA
    # =========================================================================
    audit: Dict[str, dict] = {
        "version": "3.0",
        "ablation_ladder": ablation_rows,
        "fusion_weights": fusion_avg,
    }

    # --- AUDIT 1: GLOF 5-FOLD GENE-DISJOINT & FAMILY-DISJOINT CV (GENE-LEVEL TESTS!) ---
    print("\n=== [AUDIT 1] GLOF 5-FOLD GENE-DISJOINT & FAMILY-DISJOINT (GENE-LEVEL TESTS) ===", flush=True)
    y_dp = y_dir[m_path]
    g_p = genes[m_path]
    glof_models = {
        "ProteinMPNN_ctx_LLR": glof["mpnn_ctx_llr"].to_numpy()[m_path],
        "ThermoMPNN_neg_ddG": -glof["ddg_pred"].to_numpy()[m_path],
        "SaProt_LLR": glof["saprot_llr"].to_numpy()[m_path],
        "ESM2_LLR": glof["esm2_wt_llr"].to_numpy()[m_path],
        "AF2_neg_pLDDT": -glof["plddt"].to_numpy()[m_path],
        "PeSTo_any_x_mild": glof["inter_pesto_any_x_mild_x_ev"].to_numpy()[m_path],
        "SignFold3_CLogit": res_gene["oof_exp"]["clogit"][m_path],
        "SignFold3_WithinGene": res_gene["oof_wg"][m_path],
        "SignFold3_Site": res_gene["oof_site"][m_path],
        "SignFold3_Full_NoGnomAD": res_gene["oof_full_nogn"][m_path],
        "SignFold3_Full": res_gene["oof_full"][m_path],
    }
    glof_tbl = {}
    for k, s in glof_models.items():
        wg = evaluate_within_gene_bidirectional(y_dp, s, g_p)
        glof_tbl[k] = {
            "dir_auroc": round(safe_auc(y_dp, s), 4),
            "dir_auprc": round(safe_auprc(y_dp, s), 4),
            "wg_mean": wg["mean_per_gene_auroc"],
            "wg_ge5": wg["ge5_mean_per_gene_auroc"],
            "wg_dm": wg["within_gene_demeaned_auroc"],
        }
        print(f"  [GLOF] {k:26s} | Dir={glof_tbl[k]['dir_auroc']:.4f} (AUPRC={glof_tbl[k]['dir_auprc']:.4f}) | WG={glof_tbl[k]['wg_mean']:.4f} (ge5={glof_tbl[k]['wg_ge5']:.4f}, dm={glof_tbl[k]['wg_dm']:.4f})", flush=True)

    glof_wg_tests = {}
    for ref in ("ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR", "AF2_neg_pLDDT", "ThermoMPNN_neg_ddG"):
        for mk in (1, 5):
            t = paired_within_gene_comparison(y_dp, glof_models["SignFold3_WithinGene"], glof_models[ref], g_p, min_per_class=mk, n_boot=5000, seed=42)
            glof_wg_tests[f"SF3_WG_vs_{ref}_ge{mk}"] = t
            print(f"  [GLOF WG ge{mk}] SF3_WG vs {ref:20s} | nG={t['n_genes']:2d} | {t['mean_new']:.4f} vs {t['mean_ref']:.4f} | delta={t['delta_mean']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] wilc_p={t['wilcoxon_p']:.4f} | dm_delta={t['demeaned_delta']:+.4f} (p={t['demeaned_p']:.4f})", flush=True)

    # paralog/family-disjoint summary
    fam_sum = {
        "path_auroc": round(safe_auc(y_path, res_fam["oof_path"]), 4),
        "wg_dir": round(safe_auc(y_dp, res_fam["oof_wg"][m_path]), 4),
        "wg_mean": evaluate_within_gene_bidirectional(y_dp, res_fam["oof_wg"][m_path], g_p)["mean_per_gene_auroc"],
        "site_dir": round(safe_auc(y_dp, res_fam["oof_site"][m_path]), 4),
        "full_nogn_dir": round(safe_auc(y_dp, res_fam["oof_full_nogn"][m_path]), 4),
        "full_dir": round(safe_auc(y_dp, res_fam["oof_full"][m_path]), 4),
    }
    print(f"  [GLOF FAMILY-DISJOINT] Path={fam_sum['path_auroc']:.4f} | Full_NoGN={fam_sum['full_nogn_dir']:.4f} | Full={fam_sum['full_dir']:.4f} | WG={fam_sum['wg_mean']:.4f}", flush=True)
    audit["glof_cv"] = {
        "path_auroc_gene_disjoint": round(safe_auc(y_path, res_gene["oof_path"]), 4),
        "models": glof_tbl,
        "within_gene_tests": glof_wg_tests,
        "family_disjoint": fam_sum,
    }

    # --- HELPER TO EVALUATE ANY UNTOUCHED EXTERNAL COHORT WITH GENE-LEVEL TESTS ---
    def attach_v3_preds(en: str, df_in: pd.DataFrame) -> pd.DataFrame:
        out = df_in.copy()
        out["sf3_path"] = res_gene["ext_path"][en]
        out["sf3_wg"] = res_gene["ext_wg"][en]
        out["sf3_site"] = res_gene["ext_site"][en]
        out["sf3_full_nogn"] = res_gene["ext_full_nogn"][en]
        out["sf3_full"] = res_gene["ext_full"][en]
        out["sf3_gp_nogn"] = res_gene["ext_gp_nogn"][en]
        out["sf3_gp_full"] = res_gene["ext_gp_full"][en]
        return out

    hgmd_dir_p = attach_v3_preds("hgmd_dir", hgmd_dir)
    hgmd_path_p = attach_v3_preds("hgmd_path", hgmd_path)
    premode_p = attach_v3_preds("premode", premode)
    dms_p = attach_v3_preds("dms", dms)

    def eval_unseen_direction_cohort(sub: pd.DataFrame, title: str, has_logofunc: bool = False, has_am: bool = True) -> dict:
        y = sub["y_dir"].to_numpy(dtype=int)
        g = sub["gene"].to_numpy()
        models = {
            "Actual_JENNIE": sub["jennie_dir"].to_numpy(dtype=np.float64),
            "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
            "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
            "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
            "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
            "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
            "SignFold3_WithinGene": sub["sf3_wg"].to_numpy(dtype=np.float64),
            "SignFold3_Site": sub["sf3_site"].to_numpy(dtype=np.float64),
            "SignFold3_Full_NoGnomAD": sub["sf3_full_nogn"].to_numpy(dtype=np.float64),
            "SignFold3_Full": sub["sf3_full"].to_numpy(dtype=np.float64),
        }
        if has_am and "am_score" in sub.columns:
            models["AlphaMissense"] = sub["am_score"].to_numpy(dtype=np.float64)
        if has_logofunc and "logofunc_dir" in sub.columns:
            models["Official_LoGoFunc"] = sub["logofunc_dir"].to_numpy(dtype=np.float64)

        scores = {k: {"auroc": round(safe_auc(y, s), 4), "auprc": round(safe_auprc(y, s), 4)} for k, s in models.items()}
        # equal-gene-weighted metrics prevent 2-3 giant genes from dominating pooled unseen cohorts
        g_counts = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(dtype=np.float64)
        w_eq = 1.0 / np.maximum(g_counts, 1.0)
        from sklearn.metrics import average_precision_score as _aps, roc_auc_score as _ras
        for k, s in models.items():
            ok = np.isfinite(s)
            if ok.sum() > 2 and len(np.unique(y[ok])) == 2:
                scores[k]["eq_gene_auroc"] = round(float(_ras(y[ok], s[ok], sample_weight=w_eq[ok])), 4)
                scores[k]["eq_gene_auprc"] = round(float(_aps(y[ok], s[ok], sample_weight=w_eq[ok])), 4)
            else:
                scores[k]["eq_gene_auroc"] = float("nan")
                scores[k]["eq_gene_auprc"] = float("nan")

        print(f"\n  [{title}] n={len(sub)} (GOF={int(y.sum())}, LOF={int((y==0).sum())}), genes={sub['gene'].nunique()}", flush=True)
        for k, v in scores.items():
            print(f"    {k:26s} | AUROC={v['auroc']:.4f} (eqG={v['eq_gene_auroc']:.4f}) | AUPRC={v['auprc']:.4f} (eqG={v['eq_gene_auprc']:.4f})", flush=True)

        tests = {}
        tests_auprc = {}
        tests_eq_auroc = {}
        tests_eq_auprc = {}
        refs = ["Actual_JENNIE", "ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR"]
        if "Official_LoGoFunc" in models:
            refs.insert(1, "Official_LoGoFunc")
        if "AlphaMissense" in models:
            refs.append("AlphaMissense")
        for m1 in ("SignFold3_Full", "SignFold3_Full_NoGnomAD"):
            for m2 in refs:
                if m1 == "SignFold3_Full_NoGnomAD" and m2 not in ("Actual_JENNIE", "Official_LoGoFunc", "ProteinMPNN_ctx_LLR"):
                    continue
                t = paired_gene_cluster_bootstrap_auc_diff(y, models[m1], models[m2], g, n_boot=3000, seed=42)
                t_ap = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=False, n_boot=1500, seed=43)
                t_eq = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auroc", equal_gene_weight=True, n_boot=3000, seed=44)
                t_eqp = paired_gene_cluster_bootstrap_metric_diff(y, models[m1], models[m2], g, metric="auprc", equal_gene_weight=True, n_boot=1500, seed=45)
                tests[f"{m1}_vs_{m2}"] = t
                tests_auprc[f"{m1}_vs_{m2}"] = t_ap
                tests_eq_auroc[f"{m1}_vs_{m2}"] = t_eq
                tests_eq_auprc[f"{m1}_vs_{m2}"] = t_eqp
                print(
                    f"    {m1:24s} vs {m2:20s} | dAUC={t['delta']:+.4f} (p={t['p_value']:.4f}) | "
                    f"eqG_dAUC={t_eq['delta']:+.4f} [{t_eq['ci_low']:+.4f},{t_eq['ci_high']:+.4f}] (p={t_eq['p_value']:.4f}) | "
                    f"eqG_dAP={t_eqp['delta']:+.4f} (p={t_eqp['p_value']:.4f})",
                    flush=True,
                )
        return {
            "n_variants": int(len(sub)), "n_gof": int(y.sum()), "n_genes": int(sub["gene"].nunique()),
            "scores": scores, "gene_cluster_tests": tests, "gene_cluster_auprc_tests": tests_auprc,
            "equal_gene_auroc_tests": tests_eq_auroc, "equal_gene_auprc_tests": tests_eq_auprc,
        }

    def eval_within_gene_cohort(sub: pd.DataFrame, title: str, min_k: int = 1, has_logofunc: bool = False, has_am: bool = True) -> dict:
        y = sub["y_dir"].to_numpy(dtype=int)
        g = sub["gene"].to_numpy()
        models = {
            "Actual_JENNIE": sub["jennie_dir"].to_numpy(dtype=np.float64),
            "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].to_numpy(dtype=np.float64),
            "ThermoMPNN_neg_ddG": -sub["ddg_pred"].to_numpy(dtype=np.float64),
            "SaProt_LLR": sub["saprot_llr"].to_numpy(dtype=np.float64),
            "ESM2_LLR": sub["esm2_wt_llr"].to_numpy(dtype=np.float64),
            "AF2_neg_pLDDT": -sub["plddt"].to_numpy(dtype=np.float64),
            "SignFold3_WithinGene": sub["sf3_wg"].to_numpy(dtype=np.float64),
            "SignFold3_Site": sub["sf3_site"].to_numpy(dtype=np.float64),
            "SignFold3_Full": sub["sf3_full"].to_numpy(dtype=np.float64),
        }
        if has_am and "am_score" in sub.columns:
            models["AlphaMissense"] = sub["am_score"].to_numpy(dtype=np.float64)
        if has_logofunc and "logofunc_dir" in sub.columns:
            models["Official_LoGoFunc"] = sub["logofunc_dir"].to_numpy(dtype=np.float64)

        wgs = {}
        print(f"\n  [WITHIN-GENE: {title}] (min_k={min_k})", flush=True)
        for k, s in models.items():
            ev = evaluate_within_gene_bidirectional(y, s, g, min_per_class=min_k)
            wgs[k] = {
                "n_genes": ev["n_bidir_genes"], "mean": ev["mean_per_gene_auroc"],
                "weighted": ev["weighted_per_gene_auroc"], "demeaned": ev["within_gene_demeaned_auroc"],
            }
            print(f"    {k:26s} | nG={ev['n_bidir_genes']:2d} | mean={ev['mean_per_gene_auroc']:.4f} | wtd={ev['weighted_per_gene_auroc']:.4f} | dm={ev['within_gene_demeaned_auroc']:.4f}", flush=True)

        tests = {}
        refs = ["Actual_JENNIE", "ProteinMPNN_ctx_LLR", "SaProt_LLR", "ESM2_LLR", "AF2_neg_pLDDT"]
        if "Official_LoGoFunc" in models:
            refs.insert(1, "Official_LoGoFunc")
        if "AlphaMissense" in models:
            refs.append("AlphaMissense")
        for ref in refs:
            for cand_name, cand_key in [("SF3_WG", "SignFold3_WithinGene"), ("SF3_Site", "SignFold3_Site")]:
                t = paired_within_gene_comparison(y, models[cand_key], models[ref], g, min_per_class=min_k, n_boot=3000, seed=42)
                tests[f"{cand_name}_vs_{ref}"] = t
                if cand_name == "SF3_Site" or ref in ("Actual_JENNIE", "Official_LoGoFunc", "ProteinMPNN_ctx_LLR", "ESM2_LLR"):
                    print(f"    {cand_name:8s} vs {ref:20s} | nG={t['n_genes']:2d} | delta={t['delta_mean']:+.4f} [{t['ci_low']:+.4f},{t['ci_high']:+.4f}] wilc_p={t['wilcoxon_p']:.4f} | dm_delta={t['demeaned_delta']:+.4f} (p={t['demeaned_p']:.4f})", flush=True)
        return {"within_gene_scores": wgs, "paired_gene_tests": tests}

    # --- AUDIT 2: EXTERNAL GERASIMAVICIUS HGMD ---
    print("\n=== [AUDIT 2] UNTOUCHED EXTERNAL GERASIMAVICIUS HGMD ===", flush=True)
    audit["untouched_hgmd_direction_unseen"] = {
        "all_positions": eval_unseen_direction_cohort(hgmd_dir_p[~hgmd_dir_p["in_glof_gene"]], "HGMD Unseen Genes (all pos)"),
        "pos_le_1020": eval_unseen_direction_cohort(hgmd_dir_p[(~hgmd_dir_p["in_glof_gene"]) & (hgmd_dir_p["pos"] <= 1020)], "HGMD Unseen Genes (pos <= 1020)"),
    }
    audit["untouched_hgmd_within_gene"] = {
        "non_glof_vars_all": eval_within_gene_cohort(hgmd_dir_p[~hgmd_dir_p["in_glof_var"]], "HGMD Non-GLOF Vars (all pos)", min_k=1),
        "non_glof_vars_le1020": eval_within_gene_cohort(hgmd_dir_p[(~hgmd_dir_p["in_glof_var"]) & (hgmd_dir_p["pos"] <= 1020)], "HGMD Non-GLOF Vars (pos<=1020)", min_k=1),
        "all_bidir_ge3": eval_within_gene_cohort(hgmd_dir_p, "HGMD All Bidir (>=3/class)", min_k=3),
    }

    # --- AUDIT 3: EXTERNAL HGMD UNSEEN-GENE PATHOGENICITY ---
    print("\n=== [AUDIT 3] UNTOUCHED EXTERNAL HGMD UNSEEN-GENE PATHOGENICITY ===", flush=True)
    b_path = {}
    for sn, sub in [
        ("all_positions", hgmd_path_p),
        ("pos_le_1020", hgmd_path_p[hgmd_path_p["pos"] <= 1020]),
    ]:
        yp = sub["y_path"].to_numpy(dtype=int)
        gp = sub["gene"].to_numpy()
        pmods = {
            "Actual_JENNIE": sub["jennie_path"].to_numpy(),
            "ProteinMPNN_neg_ctx": -sub["mpnn_ctx_llr"].to_numpy(),
            "SaProt_neg_LLR": -sub["saprot_llr"].to_numpy(),
            "ESM2_neg_LLR": -sub["esm2_wt_llr"].to_numpy(),
            "AlphaMissense": sub["am_score"].to_numpy(),
            "SignFold3_Path": sub["sf3_path"].to_numpy(),
        }
        sc_p = {k: {"auroc": round(safe_auc(yp, s), 4), "auprc": round(safe_auprc(yp, s), 4)} for k, s in pmods.items()}
        ts_p = {f"SF3_Path_vs_{m2}": paired_gene_cluster_bootstrap_auc_diff(yp, pmods["SignFold3_Path"], pmods[m2], gp, n_boot=5000, seed=42) for m2 in ("Actual_JENNIE", "ProteinMPNN_neg_ctx", "SaProt_neg_LLR", "ESM2_neg_LLR", "AlphaMissense")}
        print(f"  [HGMD Path {sn}] n={len(sub)}, genes={sub['gene'].nunique()} | SF3={sc_p['SignFold3_Path']['auroc']:.4f}, AM={sc_p['AlphaMissense']['auroc']:.4f}, SaProt={sc_p['SaProt_neg_LLR']['auroc']:.4f}, JENNIE={sc_p['Actual_JENNIE']['auroc']:.4f}", flush=True)
        for tk, tv in ts_p.items():
            print(f"    {tk:30s} | delta={tv['delta']:+.4f} [{tv['ci_low']:+.4f},{tv['ci_high']:+.4f}] p={tv['p_value']:.4f}", flush=True)
        b_path[sn] = {"scores": sc_p, "gene_cluster_tests": ts_p}
    audit["untouched_hgmd_pathogenicity"] = b_path

    # --- AUDIT 4: UNTOUCHED SOMATIC ONCOLOGY (CKB + CANCER) & ELECTROPHYSIOLOGY (HEYNE) vs LOGOFUNC + JENNIE + MPNN! ---
    print("\n=== [AUDIT 4] UNTOUCHED MULTI-DOMAIN BENCHMARKS (CKB, CANCER, HEYNE) VS ACTUAL JENNIE & OFFICIAL LOGOFUNC ===", flush=True)
    pm_ckb_cancer = premode_p[premode_p["data_source"].isin(["CKB", "Cancer"])].copy()
    pm_heyne = premode_p[premode_p["data_source"] == "Heyne"].copy()
    pm_non_itan = premode_p[~premode_p["data_source"].str.contains("Itan")].copy()

    audit["untouched_oncology_ckb_cancer"] = {
        "unseen_genes_all": eval_unseen_direction_cohort(pm_ckb_cancer[~pm_ckb_cancer["in_glof_gene"]], "CKB+Cancer Unseen Genes (all pos)", has_logofunc=True),
        "unseen_genes_le1020": eval_unseen_direction_cohort(pm_ckb_cancer[(~pm_ckb_cancer["in_glof_gene"]) & (pm_ckb_cancer["pos"] <= 1020)], "CKB+Cancer Unseen Genes (pos<=1020)", has_logofunc=True),
        "all_non_glof_vars_within_gene": eval_within_gene_cohort(pm_ckb_cancer[~pm_ckb_cancer["in_glof_var"]], "CKB+Cancer Non-GLOF Vars Within-Gene", min_k=1, has_logofunc=True),
    }
    audit["untouched_electrophysiology_heyne"] = {
        "all_heyne_direction": eval_unseen_direction_cohort(pm_heyne, "Heyne Electrophysiology (all)", has_logofunc=True),
        "unseen_genes": eval_unseen_direction_cohort(pm_heyne[~pm_heyne["in_glof_gene"]], "Heyne Unseen Genes", has_logofunc=True),
        "within_gene_non_glof": eval_within_gene_cohort(pm_heyne[~pm_heyne["in_glof_var"]], "Heyne Ion Channels Within-Gene", min_k=2, has_logofunc=True),
    }

    # --- AUDIT 5: POOLED HIGH-POWER UNTOUCHED META-BENCHMARK (ALL UNSEEN GENES ACROSS HGMD + CKB + CANCER + HEYNE!) ---
    print("\n=== [AUDIT 5] POOLED UNTOUCHED META-BENCHMARK (>330 COMPLETELY UNSEEN HUMAN GENES!) ===", flush=True)
    common_m = ["gene", "uniprot_id", "ref_aa", "pos", "alt_aa", "y_dir", "jennie_dir", "mpnn_ctx_llr", "ddg_pred", "saprot_llr", "esm2_wt_llr", "plddt", "am_score", "sf3_wg", "sf3_site", "sf3_full_nogn", "sf3_full"]
    pooled_uns = pd.concat([
        hgmd_dir_p[~hgmd_dir_p["in_glof_gene"]][common_m],
        pm_non_itan[~pm_non_itan["in_glof_gene"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)
    pooled_nov = pd.concat([
        hgmd_dir_p[~hgmd_dir_p["in_glof_var"]][common_m],
        pm_non_itan[~pm_non_itan["in_glof_var"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    audit["pooled_untouched_meta"] = {
        "unseen_genes_all": eval_unseen_direction_cohort(pooled_uns, "POOLED UNSEEN GENES (HGMD+CKB+Cancer+Heyne, all)"),
        "unseen_genes_le1020": eval_unseen_direction_cohort(pooled_uns[pooled_uns["pos"] <= 1020], "POOLED UNSEEN GENES (pos<=1020)"),
        "within_gene_non_glof_all": eval_within_gene_cohort(pooled_nov, "POOLED NON-GLOF WITHIN-GENE (HGMD+CKB+Cancer+Heyne)", min_k=1),
        "within_gene_non_glof_le1020": eval_within_gene_cohort(pooled_nov[pooled_nov["pos"] <= 1020], "POOLED NON-GLOF WITHIN-GENE (pos<=1020)", min_k=1),
        "within_gene_non_glof_ge3": eval_within_gene_cohort(pooled_nov, "POOLED NON-GLOF WITHIN-GENE (>=3/class)", min_k=3),
    }

    # --- AUDIT 5B: ITAN UNSEEN-VS-GLOF & FULL ALL-COHORT POOLED (~500 UNSEEN GENES, STRICTLY EXCLUDING LOGOFUNC!) ---
    pm_itan = premode_p[premode_p["data_source"].str.contains("Itan")].copy()
    pooled_all_uns = pd.concat([
        hgmd_dir_p[~hgmd_dir_p["in_glof_gene"]][common_m],
        premode_p[~premode_p["in_glof_gene"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)
    pooled_all_nov = pd.concat([
        hgmd_dir_p[~hgmd_dir_p["in_glof_var"]][common_m],
        premode_p[~premode_p["in_glof_var"]][common_m],
    ], ignore_index=True).drop_duplicates(subset=["uniprot_id", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)

    print("\n=== [AUDIT 5B] HIGH-POWER ALL-UNSEEN-VS-GLOF (~500 UNSEEN GENES, EXCLUDING LOGOFUNC) ===", flush=True)
    audit["pooled_all_unseen_vs_glof"] = {
        "itan_unseen_genes": eval_unseen_direction_cohort(pm_itan[~pm_itan["in_glof_gene"]], "Itan Unseen-vs-GLOF Genes (excl LoGoFunc)", has_logofunc=False),
        "all_unseen_genes_all": eval_unseen_direction_cohort(pooled_all_uns, "ALL UNSEEN-VS-GLOF GENES (HGMD+CKB+Cancer+Heyne+Itan)", has_logofunc=False),
        "all_unseen_genes_le1020": eval_unseen_direction_cohort(pooled_all_uns[pooled_all_uns["pos"] <= 1020], "ALL UNSEEN-VS-GLOF GENES (pos<=1020)", has_logofunc=False),
        "all_non_glof_within_gene": eval_within_gene_cohort(pooled_all_nov, "ALL NON-GLOF WITHIN-GENE (HGMD+PreMode)", min_k=1, has_logofunc=False),
        "all_non_glof_within_gene_ge3": eval_within_gene_cohort(pooled_all_nov, "ALL NON-GLOF WITHIN-GENE (>=3/class)", min_k=3, has_logofunc=False),
    }

    # --- AUDIT 6: WET-LAB PROTEINGYM DMS (ALL ALIGNED HUMAN ASSAYS) ---
    print("\n=== [AUDIT 6] EXPERIMENTAL WET-LAB PROTEINGYM DMS ===", flush=True)
    dms_rep = {}
    for assay, grp in dms_p.groupby("assay", sort=True):
        gene = str(grp["gene"].iloc[0])
        uns = not bool(grp["in_glof_gene"].iloc[0])
        sc = grp["dms_score"].to_numpy(dtype=np.float64)
        q_hi, q_lo = float(np.percentile(sc, 90)), float(np.percentile(sc, 15))
        m_gof, m_lof = (sc >= 1.20, sc <= 0.40) if "HXK4" in assay else (sc >= q_hi, sc <= q_lo)
        me = m_gof | m_lof
        ye = m_gof[me].astype(int)
        yp = (1 - grp["dms_bin"].to_numpy()).astype(int)
        entry = {
            "gene": gene, "unseen_in_glof": uns, "n": int(len(grp)),
            "dir": {
                "Actual_JENNIE": round(safe_auc(ye, grp["jennie_dir"].to_numpy()[me]), 4),
                "ProteinMPNN": round(safe_auc(ye, grp["mpnn_ctx_llr"].to_numpy()[me]), 4),
                "SaProt": round(safe_auc(ye, grp["saprot_llr"].to_numpy()[me]), 4),
                "ESM2_LLR": round(safe_auc(ye, grp["esm2_wt_llr"].to_numpy()[me]), 4),
                "SignFold3_WG": round(safe_auc(ye, grp["sf3_wg"].to_numpy()[me]), 4),
            },
            "path": {
                "Actual_JENNIE": round(safe_auc(yp, grp["jennie_path"].to_numpy()), 4),
                "ProteinMPNN": round(safe_auc(yp, -grp["mpnn_ctx_llr"].to_numpy()), 4),
                "SaProt": round(safe_auc(yp, -grp["saprot_llr"].to_numpy()), 4),
                "ESM2_LLR": round(safe_auc(yp, -grp["esm2_wt_llr"].to_numpy()), 4),
                "SignFold3_Path": round(safe_auc(yp, grp["sf3_path"].to_numpy()), 4),
            },
        }
        dms_rep[assay] = entry
        print(f"  {gene:7s} [{'UNSEEN' if uns else 'inGLOF'}] | DIR: SF3={entry['dir']['SignFold3_WG']:.3f}, JEN={entry['dir']['Actual_JENNIE']:.3f}, MPNN={entry['dir']['ProteinMPNN']:.3f}, SaP={entry['dir']['SaProt']:.3f}, ESM2={entry['dir']['ESM2_LLR']:.3f} | PATH: SF3={entry['path']['SignFold3_Path']:.3f}, JEN={entry['path']['Actual_JENNIE']:.3f}, SaP={entry['path']['SaProt']:.3f}", flush=True)
    audit["proteingym_dms"] = dms_rep

    # --- AUDIT 7: MONDRIAN CONFORMAL CALIBRATION (ON GLOF UNSEEN & POOLED UNTOUCHED UNSEEN) ---
    conf_glof, conf_pool, cal_export = {}, {}, {}
    folds_g = glof["fold_gene"].to_numpy(dtype=np.int32)
    y_pool = pooled_uns["y_dir"].to_numpy(dtype=int)
    p_pool = pooled_uns["sf3_full"].to_numpy(dtype=np.float64)
    for alpha in [0.05, 0.10, 0.15, 0.20]:
        il_all = np.zeros(len(glof), dtype=bool)
        ig_all = np.zeros(len(glof), dtype=bool)
        for f in range(5):
            cm = (folds_g != f) & m_path
            tm = (folds_g == f) & m_path
            cal = MondrianConformalCalibrator.fit(y_dir[cm], res_gene["oof_full"][cm], alpha=alpha)
            il, ig, _ = cal.predict_sets(res_gene["oof_full"][tm])
            il_all[tm], ig_all[tm] = il, ig
        il_p, ig_p = il_all[m_path], ig_all[m_path]
        cov = np.where(y_dp == 1, ig_p, il_p)
        sing = il_p ^ ig_p
        ps = np.where(ig_p, 1, 0)
        conf_glof[f"alpha_{alpha:.2f}"] = {
            "target": round(1.0 - alpha, 2),
            "cov_all": round(float(cov.mean()), 4),
            "cov_lof": round(float(cov[y_dp == 0].mean()), 4),
            "cov_gof": round(float(cov[y_dp == 1].mean()), 4),
            "called": round(float(sing.mean()), 4),
            "sel_acc": round(float((ps[sing] == y_dp[sing]).mean()), 4) if sing.any() else float("nan"),
        }
        cal_full = MondrianConformalCalibrator.fit(y_dp, res_gene["oof_full"][m_path], alpha=alpha)
        cal_export[f"alpha_{alpha:.2f}"] = cal_full.to_dict()
        conf_pool[f"alpha_{alpha:.2f}"] = cal_full.evaluate(y_pool, p_pool)
    audit["conformal_glof"] = conf_glof
    audit["conformal_pooled_unseen"] = conf_pool

    # =========================================================================
    # EXPORT ZERO-PICKLE, ZERO-LIBOMP PORTABLE PRODUCTION MODELS (SIGNFOLD V3.0)
    # =========================================================================
    print("\n=== [EXPORT V3] FITTING FINAL FULL-GLOF PORTABLE ZERO-PICKLE MODELS ===", flush=True)
    _, site_models = fit_within_gene_experts(X_glof[m_path], y_dir[m_path], genes[m_path], rel_idx, [], seed=42)
    _, gp_nogn_m = fit_gene_prior_v3(G_agg_tab, hm_agg, hs_agg, gene_agg["gof_frac"].to_numpy(), tab_3d_cols, [], seed=42)
    _, gp_full_m = fit_gene_prior_v3(G_agg_tab, hm_agg, hs_agg, gene_agg["gof_frac"].to_numpy(), tab_all_cols, [], seed=42)
    _, path_m = fit_pathogenicity_v3(X_glof, y_path, [], seed=42)

    import shutil
    pdir = EXPORT / "portable_v3"
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True, exist_ok=True)
    # native catboost .cbm + gzipped pure json lightgbm (compact ~4-6mb total, zero pickle, zero libomp crash!)
    def _dump_lgb_gz(booster, out_p: Path) -> None:
        with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(booster.dump_model(), f)

    site_models["cb_rank"].save_model(str(pdir / "site_pair_cat.cbm"))
    site_models["cat_site"].save_model(str(pdir / "site_cat.cbm"))
    _dump_lgb_gz(site_models["lgb_pair"].booster_, pdir / "site_pair_lgb.lgb.json.gz")
    _dump_lgb_gz(site_models["lgb_site"].booster_, pdir / "site_lgb.lgb.json.gz")
    path_m["cat"].save_model(str(pdir / "path_cat.cbm"))
    _dump_lgb_gz(path_m["lgb"].booster_, pdir / "path_lgb.lgb.json.gz")
    gp_nogn_m["cat_g"].save_model(str(pdir / "gp_nogn_cat.cbm"))
    gp_full_m["cat_g"].save_model(str(pdir / "gp_full_cat.cbm"))
    # exact same lgb_g used during CV (bit-exact portable zero-pickle JSON export!)
    _dump_lgb_gz(gp_nogn_m["lgb_g"].booster_, pdir / "gp_nogn_lgb.lgb.json.gz")
    _dump_lgb_gz(gp_full_m["lgb_g"].booster_, pdir / "gp_full_lgb.lgb.json.gz")

    # bundle compact gnomAD v4.1 human gene lookup table (~650kb) alongside model manifest
    gnomad_df.reset_index().to_parquet(EXPORT / "gnomad_v4_lookup.parquet", index=False)

    np.savez_compressed(
        pdir / "linear_v3.npz",
        site_sc_mean=site_models["sc"].mean_.astype(np.float32),
        site_sc_scale=site_models["sc"].scale_.astype(np.float32),
        w_clogit=site_models["w_clogit"].astype(np.float32),
        rel_idx=rel_idx.astype(np.int32),
        gp_nogn_medians=gp_nogn_m["medians"].astype(np.float32),
        gp_nogn_sc_mean=gp_nogn_m["sc_t"].mean_.astype(np.float32),
        gp_nogn_sc_scale=gp_nogn_m["sc_t"].scale_.astype(np.float32),
        gp_nogn_svd_comp=gp_nogn_m["svd"].components_.astype(np.float32),
        gp_nogn_lr1_w=gp_nogn_m["lr_strong"].coef_[0].astype(np.float32),
        gp_nogn_lr1_b=np.array([gp_nogn_m["lr_strong"].intercept_[0]], dtype=np.float32),
        gp_nogn_lr2_w=gp_nogn_m["lr_med"].coef_[0].astype(np.float32),
        gp_nogn_lr2_b=np.array([gp_nogn_m["lr_med"].intercept_[0]], dtype=np.float32),
        gp_full_medians=gp_full_m["medians"].astype(np.float32),
        gp_full_sc_mean=gp_full_m["sc_t"].mean_.astype(np.float32),
        gp_full_sc_scale=gp_full_m["sc_t"].scale_.astype(np.float32),
        gp_full_svd_comp=gp_full_m["svd"].components_.astype(np.float32),
        gp_full_lr1_w=gp_full_m["lr_strong"].coef_[0].astype(np.float32),
        gp_full_lr1_b=np.array([gp_full_m["lr_strong"].intercept_[0]], dtype=np.float32),
        gp_full_lr2_w=gp_full_m["lr_med"].coef_[0].astype(np.float32),
        gp_full_lr2_b=np.array([gp_full_m["lr_med"].intercept_[0]], dtype=np.float32),
    )

    manifest = {
        "version": "3.0",
        "portable_dir": "portable_v3",
        "site_cols": site_cols,
        "rel_cols": rel_cols,
        "prot_cols": tab_3d_cols,
        "gnomad_cols": tab_gn_cols,
        "fusion": fusion_avg,
        "conformal_calibrators": cal_export,
    }
    (EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # quick bit-exact parity assertion across all portable JSON forests
    from signfold.predictor import _LGBMJsonForest
    X_chk = np.nan_to_num(X_glof[:25].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    f_site = _LGBMJsonForest(pdir / "site_lgb.lgb.json.gz")
    p_ref = site_models["lgb_site"].predict_proba(X_chk)[:, 1]
    p_json = np.array([f_site.predict_proba_row(X_chk[i:i+1]) for i in range(len(X_chk))])
    max_d = float(np.max(np.abs(p_ref - p_json)))
    print(f"  portable JSON parity check (site_lgb): max_abs_diff = {max_d:.2e}", flush=True)
    assert max_d < 1e-5, f"portable JSON parity mismatch: {max_d}"

    f_pair = _LGBMJsonForest(pdir / "site_pair_lgb.lgb.json.gz")
    p_ref2 = site_models["lgb_pair"].predict_proba(X_chk[:, rel_idx])[:, 1]
    p_json2 = np.array([f_pair.predict_proba_row(X_chk[i:i+1, rel_idx]) for i in range(len(X_chk))])
    max_d2 = float(np.max(np.abs(p_ref2 - p_json2)))
    print(f"  portable JSON parity check (site_pair_lgb): max_abs_diff = {max_d2:.2e}", flush=True)
    assert max_d2 < 1e-5, f"portable JSON pair parity mismatch: {max_d2}"

    # save full audit json + per-variant parquets for independent verification
    (OUT / "v3_full_audit.json").write_text(json.dumps(audit, indent=2))
    glof_oof = glof[["VARIANTKEY", "GENE_SYMBOL", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "LABEL", "y", "is_bidir_gene", "fold_gene", "fold_family", "ddg_pred", "mpnn_ctx_llr", "saprot_llr", "esm2_wt_llr", "plddt", "rsa", "pesto_prot", "pesto_ion", "pesto_lig", "pesto_any_max", "up_dist3d_any_func"]].copy()
    glof_oof["sf3_path"] = res_gene["oof_path"]
    glof_oof["sf3_wg"] = res_gene["oof_wg"]
    glof_oof["sf3_site"] = res_gene["oof_site"]
    glof_oof["sf3_full_nogn"] = res_gene["oof_full_nogn"]
    glof_oof["sf3_full"] = res_gene["oof_full"]
    glof_oof.to_parquet(OUT / "v3_oof_glof.parquet", index=False)
    hgmd_dir_p.to_parquet(OUT / "v3_preds_hgmd_dir.parquet", index=False)
    hgmd_path_p.to_parquet(OUT / "v3_preds_hgmd_path.parquet", index=False)
    premode_p.to_parquet(OUT / "v3_preds_premode.parquet", index=False)
    dms_p.to_parquet(OUT / "v3_preds_dms.parquet", index=False)

    print(f"\nDONE V3.0! saved {OUT / 'v3_full_audit.json'} and portable zero-pickle models in {EXPORT}", flush=True)


if __name__ == "__main__":
    main()
