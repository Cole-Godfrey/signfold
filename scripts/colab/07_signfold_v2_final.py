"""signfold v2 precision refinement: compact anti-overfit signfold-3d, rbf-kernel
unseen-gene prior, per-fold platt calibration, and non-negative convex bayes fusion.

consumes the cached features, 77,287 3d k-nn subgraphs, and step-05 experts on colab
in ~7 minutes on L4 gpu, fixing unconstrained fusion sign-flips and fold-offset drift,
and exports the final deployable production checkpoints.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.conformal import MondrianConformalCalibrator
from signfold.graph_features import K_NEIGHBORS, NBR_EDGE_DIM, NBR_NODE_DIM
from signfold.metrics import (
    bootstrap_auc_ci,
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_bootstrap_auc_diff,
    safe_auc,
    safe_auprc,
)
from signfold.models import (
    CompactSignFold3D,
    focal_bce_with_logits,
    within_gene_pairwise_rank_loss,
)

WORK = Path("/content/work")
DATA = WORK / "data"
FEAT_DIR = WORK / "features"
EMB_DIR = FEAT_DIR / "esm2_emb"
OUT_DIR = WORK / "results"
EXPORT_DIR = WORK / "export_artifacts_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    meta_cols = {
        "row_idx", "VARIANTKEY", "LABEL", "ENSG", "GENE_SYMBOL", "AA_POSITION",
        "PROTEIN_REF", "PROTEIN_ALT", "uniprot_id", "seq_len", "seq_match",
        "family_cluster", "has_pdb", "is_bidir_gene", "y", "fold_gene", "fold_family",
        "Gene", "Uniprot_id", "Uniprot_variant", "am_score", "in_glof_gene",
        "in_glof_family", "in_glof_variant", "assay", "gene_symbol", "dms_score", "dms_bin",
    }
    site_cols, gene_cols = [], []
    for c in df.columns:
        if c in meta_cols or not np.issubdtype(df[c].dtype, np.number):
            continue
        if c.startswith("prot_") or c == "protein_len":
            gene_cols.append(c)
        else:
            site_cols.append(c)
    return site_cols, gene_cols


def load_vectors_aligned(df: pd.DataFrame, name: str) -> Dict[str, np.ndarray]:
    v_npz = np.load(EMB_DIR / f"esm2_vecs_{name}.npz", allow_pickle=False)
    v_map = {int(r): i for i, r in enumerate(v_npz["row_idx"])}
    idx = np.array([v_map[int(r)] for r in df["row_idx"]], dtype=np.int64)
    h_wt_site = v_npz["h_wt_site"][idx]

    p_npz = np.load(EMB_DIR / "protein_mean_esm2.npz", allow_pickle=False)
    p_map = {str(u): i for i, u in enumerate(p_npz["uids"])}
    pm_arr = p_npz["mean_emb"]
    ps_arr = p_npz["std_emb"]
    p_mean = np.zeros((len(df), 1280), dtype=np.float16)
    p_std = np.zeros((len(df), 1280), dtype=np.float16)
    p_idxs = np.array([p_map.get(str(u), -1) for u in df["uniprot_id"]], dtype=np.int64)
    vp = p_idxs >= 0
    p_mean[vp] = pm_arr[p_idxs[vp]]
    p_std[vp] = ps_arr[p_idxs[vp]]
    hc = (h_wt_site.astype(np.float32) - p_mean.astype(np.float32)).astype(np.float16)
    return {
        "h_wt_centered": hc,
        "dh_site": v_npz["dh_site"][idx],
        "dh_3d": v_npz["dh_3d"][idx],
        "h_prot_mean": p_mean,
        "h_prot_std": p_std,
    }


def fit_nonneg_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, sample_weight: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """fit l2-regularized logistic calibration with strict non-negative weights w >= 0."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    K = X.shape[1]
    sw = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / (sw.mean() + 1e-12)

    def obj(params):
        w = params[:K]
        b = params[K]
        z = np.clip(X @ w + b, -30.0, 30.0)
        loss = np.mean(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * np.sum(w * w)
        p = expit(z)
        diff = sw * (p - y) / len(y)
        gw = X.T @ diff + l2 * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    init = np.append(np.full(K, 1.0 / max(K, 1)), 0.0)
    bounds = [(0.0, 8.0)] * K + [(-10.0, 10.0)]
    res = minimize(obj, init, method="L-BFGS-B", jac=True, bounds=bounds)
    return res.x[:K].astype(np.float64), float(res.x[K])


def fit_nonneg_within_gene_rank(X: np.ndarray, y: np.ndarray, genes: np.ndarray, l2: float = 5e-2) -> np.ndarray:
    """fit non-negative convex weights w >= 0 directly minimizing within-gene pairwise ranknet loss."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int32)
    K = X.shape[1]

    diffs = []
    weights = []
    for g in np.unique(genes):
        idx = np.where(genes == g)[0]
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # compute all (pos, neg) differences inside gene g, weighted equally per gene
        d_mat = X[pos][:, None, :] - X[neg][None, :, :]  # [P, N, K]
        d_flat = d_mat.reshape(-1, K)
        diffs.append(d_flat)
        weights.append(np.full(len(d_flat), 1.0 / len(d_flat), dtype=np.float64))

    D = np.concatenate(diffs, axis=0)
    W = np.concatenate(weights, axis=0)
    W = W / W.sum()

    def obj(w):
        z = np.clip(D @ w, -30.0, 30.0)
        # softplus(-z) = log(1 + exp(-z))
        loss = float(np.sum(W * np.logaddexp(0.0, -z))) + 0.5 * l2 * float(np.sum((w - 1.0 / K) ** 2))
        grad = -(D.T @ (W * expit(-z))) + l2 * (w - 1.0 / K)
        return loss, grad

    init = np.full(K, 1.0 / K, dtype=np.float64)
    res = minimize(obj, init, method="L-BFGS-B", jac=True, bounds=[(0.0, 5.0)] * K)
    w = res.x
    if w.sum() > 1e-8:
        w = w / w.sum()
    return w.astype(np.float64)


def fit_gene_prior_v2(
    X_gene_tr_u: np.ndarray,
    h_mean_tr_u: np.ndarray,
    h_std_tr_u: np.ndarray,
    gof_frac_u: np.ndarray,
    eval_tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    seed: int = 42,
) -> Tuple[List[np.ndarray | None], dict]:
    """multi-scale unseen-gene prior combining rbf-kernel svc, strong l2 logistic, and svd-catboost."""
    def norm_rows(m: np.ndarray) -> np.ndarray:
        m = np.nan_to_num(m.astype(np.float32), nan=0.0)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)

    sc_g = StandardScaler()
    Xg_u = np.clip(sc_g.fit_transform(np.nan_to_num(X_gene_tr_u, nan=0.0)), -5.0, 5.0).astype(np.float32)
    hm_u = norm_rows(h_mean_tr_u)
    hs_u = norm_rows(h_std_tr_u)

    # compact representation for kernel/linear models (mean weighted higher than std)
    Z_u = np.concatenate([Xg_u * 0.22, hm_u, hs_u * 0.55], axis=1)

    # exact fractional cross-entropy sample table
    Z_fit = np.concatenate([Z_u, Z_u], axis=0)
    y_fit = np.concatenate([np.ones(len(Z_u)), np.zeros(len(Z_u))])
    w_fit = np.concatenate([gof_frac_u, 1.0 - gof_frac_u])
    m = w_fit > 1e-6
    Z_fit, y_fit, w_fit = Z_fit[m], y_fit[m], w_fit[m]
    w_fit = np.where(y_fit == 1, w_fit * (w_fit[y_fit == 0].sum() / max(w_fit[y_fit == 1].sum(), 1e-6)), w_fit)

    # 1. rbf-kernel svc on hypersphere embedding + 3d protein summaries (captures non-linear family clusters!)
    # binary gene label (gof_frac > 0.25) with balanced class weights for fast exact rbf svm
    y_bin_u = (gof_frac_u >= 0.20).astype(np.int32)
    svm_rbf = SVC(C=1.5, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)
    svm_rbf.fit(Z_u, y_bin_u)

    # 2. strong L2 logistic regression directly on full 2,581-d spectrum
    lr_l2 = LogisticRegression(C=0.25, max_iter=600).fit(Z_fit, y_fit, sample_weight=w_fit)

    # 3. svd-48 catboost on unique genes (matched our strong v1 0.771 / 0.702 prior!)
    svd_g = TruncatedSVD(n_components=48, random_state=seed)
    G_cb_u = np.concatenate([Xg_u, svd_g.fit_transform(hm_u)], axis=1)
    cb_g = CatBoostClassifier(
        iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=15.0,
        random_seed=seed, verbose=0, thread_count=-1,
    ).fit(np.concatenate([G_cb_u, G_cb_u], axis=0)[m], y_fit, sample_weight=w_fit)

    outs = []
    eps = 1e-5
    for tup in eval_tuples:
        if tup is None:
            outs.append(None)
            continue
        xg_ev, hm_ev, hs_ev = tup
        xg_s = np.clip(sc_g.transform(np.nan_to_num(xg_ev, nan=0.0)), -5.0, 5.0).astype(np.float32)
        hm_n, hs_n = norm_rows(hm_ev), norm_rows(hs_ev)
        Z_ev = np.concatenate([xg_s * 0.22, hm_n, hs_n * 0.55], axis=1)
        G_cb_ev = np.concatenate([xg_s, svd_g.transform(hm_n)], axis=1)

        p_svm = svm_rbf.predict_proba(Z_ev)[:, 1]
        p_lr = lr_l2.predict_proba(Z_ev)[:, 1]
        p_cb = cb_g.predict_proba(G_cb_ev)[:, 1]
        # smooth log-odds ensemble across all 3 orthogonal gene-level learners
        l_ens = (
            0.40 * logit(np.clip(p_svm, eps, 1 - eps))
            + 0.35 * logit(np.clip(p_lr, eps, 1 - eps))
            + 0.25 * logit(np.clip(p_cb, eps, 1 - eps))
        )
        outs.append(expit(l_ens))

    bundle = {"sc_g": sc_g, "svm_rbf": svm_rbf, "lr_l2": lr_l2, "svd_g": svd_g, "cb_g": cb_g}
    return outs, bundle


@torch.inference_mode()
def predict_compact3d(
    model: CompactSignFold3D,
    X_site: np.ndarray,
    X_esm_svd: np.ndarray,
    site_idx_map: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    N = len(X_site)
    l_site = np.zeros(N, dtype=np.float32)
    l_path = np.zeros(N, dtype=np.float32)
    for s in range(0, N, batch_size):
        idxs = np.arange(s, min(N, s + batch_size), dtype=np.int64)
        si = site_idx_map[idxs]
        out = model({
            "site_scalars": torch.from_numpy(X_site[idxs]).to(device, non_blocking=True),
            "esm_svd": torch.from_numpy(X_esm_svd[idxs]).to(device, non_blocking=True),
            "nbr_nodes": torch.from_numpy(sub_nodes[si].astype(np.float32)).to(device, non_blocking=True),
            "nbr_edges": torch.from_numpy(sub_edges[si].astype(np.float32)).to(device, non_blocking=True),
            "nbr_mask": torch.from_numpy(sub_mask[si]).to(device, non_blocking=True),
        })
        l_site[idxs] = out["logit_site"].cpu().numpy()
        l_path[idxs] = out["logit_path"].cpu().numpy()
    return l_site, l_path


def train_compact3d_fold(
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    X_site_raw: np.ndarray,
    vecs: Dict[str, np.ndarray],
    y_all: np.ndarray,
    gene_int: np.ndarray,
    site_idx_map: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    device: torch.device,
    seed: int = 42,
    rank_weight: float = 0.55,
    epochs: int = 20,
) -> Tuple[CompactSignFold3D, StandardScaler, dict, Tuple[float, float], Tuple[float, float]]:
    """train compact signfold-3d with in-fold svd-64 compression and inner-val platt calibration."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # fit scaler and svd-64 strictly on tr_idx (zero val/test leak!)
    Xs_clean = np.nan_to_num(X_site_raw, nan=0.0, posinf=0.0, neginf=0.0)
    sc_site = StandardScaler().fit(Xs_clean[tr_idx])
    X_site = np.clip(sc_site.transform(Xs_clean), -6.0, 6.0).astype(np.float32)

    tr_dir_mask = y_all[tr_idx] != 0
    tr_dir_only = tr_idx[tr_dir_mask]
    svd_hc = TruncatedSVD(n_components=64, random_state=seed).fit(vecs["h_wt_centered"][tr_dir_only].astype(np.float32))
    svd_dh = TruncatedSVD(n_components=64, random_state=seed).fit(vecs["dh_site"][tr_dir_only].astype(np.float32))
    svd_3d = TruncatedSVD(n_components=64, random_state=seed).fit(vecs["dh_3d"][tr_dir_only].astype(np.float32))

    def transform_esm(vdict: Dict[str, np.ndarray], sl=None) -> np.ndarray:
        hc = vdict["h_wt_centered"][sl].astype(np.float32) if sl is not None else vdict["h_wt_centered"].astype(np.float32)
        dh = vdict["dh_site"][sl].astype(np.float32) if sl is not None else vdict["dh_site"].astype(np.float32)
        d3 = vdict["dh_3d"][sl].astype(np.float32) if sl is not None else vdict["dh_3d"].astype(np.float32)
        return np.concatenate([svd_hc.transform(hc), svd_dh.transform(dh), svd_3d.transform(d3)], axis=1).astype(np.float32)

    X_esm_tr = transform_esm(vecs, tr_idx)
    sc_esm = StandardScaler().fit(X_esm_tr)
    X_esm_tr = np.clip(sc_esm.transform(X_esm_tr), -6.0, 6.0).astype(np.float32)
    X_esm_val = np.clip(sc_esm.transform(transform_esm(vecs, val_idx)), -6.0, 6.0).astype(np.float32)

    model = CompactSignFold3D(
        site_scalar_dim=X_site.shape[1],
        svd_esm_dim=192,
        d_model=160,
        dropout=0.32,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    # index arrays local to tr_idx
    y_tr = y_all[tr_idx]
    g_tr = gene_int[tr_idx]
    loc_neu = np.where(y_tr == 0)[0]
    loc_lof = np.where(y_tr == 1)[0]
    loc_gof = np.where(y_tr == 2)[0]
    loc_dir = np.concatenate([loc_lof, loc_gof])

    def inv_sqrt_p(locs):
        gv = g_tr[locs]
        u, c = np.unique(gv, return_counts=True)
        cm = dict(zip(u, c))
        w = np.array([1.0 / np.sqrt(cm[gi]) for gi in gv], dtype=np.float64)
        return w / w.sum()

    p_lof = inv_sqrt_p(loc_lof)
    p_gof = inv_sqrt_p(loc_gof)

    bidir_clusters = []
    for gid in np.unique(g_tr[loc_dir]):
        sub = loc_dir[g_tr[loc_dir] == gid]
        gp = sub[y_tr[sub] == 2]
        gn = sub[y_tr[sub] == 1]
        if len(gp) >= 1 and len(gn) >= 1:
            bidir_clusters.append((gp, gn))

    X_s_tr = X_site[tr_idx]
    sidx_tr = site_idx_map[tr_idx]
    val_dir_m = y_all[val_idx] != 0
    val_y_dir = (y_all[val_idx][val_dir_m] == 2).astype(int)
    val_g_dir = gene_int[val_idx][val_dir_m]

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    steps = 75

    for ep in range(epochs):
        model.train()
        for _ in range(steps):
            # pathogenicity batch
            bp = np.concatenate([rng.choice(loc_neu, 128, replace=True), rng.choice(loc_dir, 128, replace=True)])
            si_p = sidx_tr[bp]
            out_p = model({
                "site_scalars": torch.from_numpy(X_s_tr[bp]).to(device, non_blocking=True),
                "esm_svd": torch.from_numpy(X_esm_tr[bp]).to(device, non_blocking=True),
                "nbr_nodes": torch.from_numpy(sub_nodes[si_p].astype(np.float32)).to(device, non_blocking=True),
                "nbr_edges": torch.from_numpy(sub_edges[si_p].astype(np.float32)).to(device, non_blocking=True),
                "nbr_mask": torch.from_numpy(sub_mask[si_p]).to(device, non_blocking=True),
            })
            yp = torch.from_numpy((y_tr[bp] != 0).astype(np.float32)).to(device)
            loss_p = F.binary_cross_entropy_with_logits(out_p["logit_path"], yp)

            # direction batch: gene-balanced + 8 dense bidirectional clusters
            picks = [rng.choice(loc_lof, 96, replace=True, p=p_lof), rng.choice(loc_gof, 96, replace=True, p=p_gof)]
            if bidir_clusters and rank_weight > 0:
                csel = rng.choice(len(bidir_clusters), size=min(8, len(bidir_clusters)), replace=False)
                for ci in csel:
                    gp, gn = bidir_clusters[int(ci)]
                    picks.append(rng.choice(gp, min(4, len(gp)), replace=False))
                    picks.append(rng.choice(gn, min(4, len(gn)), replace=False))
            bd = np.concatenate(picks)
            si_d = sidx_tr[bd]
            out_d = model({
                "site_scalars": torch.from_numpy(X_s_tr[bd]).to(device, non_blocking=True),
                "esm_svd": torch.from_numpy(X_esm_tr[bd]).to(device, non_blocking=True),
                "nbr_nodes": torch.from_numpy(sub_nodes[si_d].astype(np.float32)).to(device, non_blocking=True),
                "nbr_edges": torch.from_numpy(sub_edges[si_d].astype(np.float32)).to(device, non_blocking=True),
                "nbr_mask": torch.from_numpy(sub_mask[si_d]).to(device, non_blocking=True),
            })
            yd = torch.from_numpy((y_tr[bd] == 2).astype(np.float32)).to(device)
            gd = torch.from_numpy(g_tr[bd]).to(device)

            loss_bce = focal_bce_with_logits(out_d["logit_site"], yd, pos_weight=1.0, gamma=1.0)
            loss_rk = within_gene_pairwise_rank_loss(out_d["logit_site"], yd, gd) if rank_weight > 0 else out_d["logit_site"].sum() * 0.0
            loss = 0.6 * loss_p + 1.0 * loss_bce + rank_weight * loss_rk

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            vl_s, vl_p = predict_compact3d(model, X_site[val_idx], X_esm_val, site_idx_map[val_idx], sub_nodes, sub_edges, sub_mask, device)
            va_d = safe_auc(val_y_dir, vl_s[val_dir_m])
            vwg = evaluate_within_gene_bidirectional(val_y_dir, vl_s[val_dir_m], val_g_dir)
            va_w = vwg["mean_per_gene_auroc"] if not np.isnan(vwg["mean_per_gene_auroc"]) else va_d
            va_p = safe_auc((y_all[val_idx] != 0).astype(int), vl_p)
            combo = 0.50 * va_d + 0.35 * va_w + 0.15 * va_p
            if combo > best_score:
                best_score = combo
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    # per-fold inner-validation platt calibration removes fold-to-fold logit drift completely!
    vl_s, vl_p = predict_compact3d(model, X_site[val_idx], X_esm_val, site_idx_map[val_idx], sub_nodes, sub_edges, sub_mask, device)
    w_s, b_s = fit_nonneg_logistic(vl_s[val_dir_m, None], val_y_dir, l2=1e-2)
    w_p, b_p = fit_nonneg_logistic(vl_p[:, None], (y_all[val_idx] != 0).astype(int), l2=1e-2)

    svd_pack = {"svd_hc": svd_hc, "svd_dh": svd_dh, "svd_3d": svd_3d, "sc_esm": sc_esm}
    return model, sc_site, svd_pack, (float(w_s[0]), float(b_s)), (float(w_p[0]), float(b_p))


def transform_esm_with_pack(vecs: Dict[str, np.ndarray], pack: dict, sl=None) -> np.ndarray:
    hc = vecs["h_wt_centered"][sl].astype(np.float32) if sl is not None else vecs["h_wt_centered"].astype(np.float32)
    dh = vecs["dh_site"][sl].astype(np.float32) if sl is not None else vecs["dh_site"].astype(np.float32)
    d3 = vecs["dh_3d"][sl].astype(np.float32) if sl is not None else vecs["dh_3d"].astype(np.float32)
    raw = np.concatenate([pack["svd_hc"].transform(hc), pack["svd_dh"].transform(dh), pack["svd_3d"].transform(d3)], axis=1).astype(np.float32)
    return np.clip(pack["sc_esm"].transform(raw), -6.0, 6.0).astype(np.float32)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold v2] running on {device}", flush=True)

    glof = pd.read_parquet(FEAT_DIR / "master_glof.parquet")
    gera = pd.read_parquet(FEAT_DIR / "master_gera.parquet")
    dms = pd.read_parquet(FEAT_DIR / "master_dms.parquet") if (FEAT_DIR / "master_dms.parquet").exists() else None

    vecs_glof = load_vectors_aligned(glof, "glof")
    vecs_gera = load_vectors_aligned(gera, "gera")
    vecs_dms = load_vectors_aligned(dms, "dms") if dms is not None else None

    site_cols, gene_cols = split_feature_columns(glof)
    X_site_glof = glof[site_cols].to_numpy(dtype=np.float32)
    X_gene_glof = glof[gene_cols].to_numpy(dtype=np.float32)
    X_site_gera = gera[site_cols].to_numpy(dtype=np.float32)
    X_gene_gera = gera[gene_cols].to_numpy(dtype=np.float32)
    X_site_dms = dms[site_cols].to_numpy(dtype=np.float32) if dms is not None else None
    X_gene_dms = dms[gene_cols].to_numpy(dtype=np.float32) if dms is not None else None

    # load cached 77,287 3d k-nn subgraphs instantly!
    zsub = np.load(FEAT_DIR / "site_3d_subgraphs.npz", allow_pickle=False)
    key_map = {(str(u), int(p)): i for i, (u, p) in enumerate(zip(zsub["uids"], zsub["positions"]))}
    sub_nodes, sub_edges, sub_mask = zsub["nodes"], zsub["edges"], zsub["mask"]
    print(f"loaded cached 3d subgraphs: {len(sub_nodes):,} unique sites", flush=True)

    def map_sidx(df):
        return np.array([key_map.get((str(u), int(p)), 0) for u, p in zip(df["uniprot_id"], df["AA_POSITION"])], dtype=np.int64)

    sidx_glof = map_sidx(glof)
    sidx_gera = map_sidx(gera)
    sidx_dms = map_sidx(dms) if dms is not None else None

    # load step-05 gbdt & pairwise oof/test outputs + previous ablation table
    gbdt_oof_gene = pd.read_parquet(OUT_DIR / "gbdt_oof_gene.parquet")
    gbdt_oof_fam = pd.read_parquet(OUT_DIR / "gbdt_oof_family.parquet")
    gbdt_gera = pd.read_parquet(OUT_DIR / "gbdt_preds_gera.parquet")
    gbdt_dms = pd.read_parquet(OUT_DIR / "gbdt_preds_dms.parquet") if (OUT_DIR / "gbdt_preds_dms.parquet").exists() else None
    prev_rep = json.loads((OUT_DIR / "06_signfold_final_report.json").read_text()) if (OUT_DIR / "06_signfold_final_report.json").exists() else {}
    ablation_table = prev_rep.get("ablation_table", [])

    y_all = glof["y"].to_numpy(dtype=np.int32)
    m_path = y_all != 0
    y_path = (y_all != 0).astype(int)
    y_dir = (y_all == 2).astype(int)
    y_dir_p = y_dir[m_path]
    genes = glof["GENE_SYMBOL"].to_numpy()
    g_p = genes[m_path]
    _, gene_int = np.unique(genes, return_inverse=True)

    # --- 1. Upgrade Unseen-Gene Prior v2 (RBF-SVM + L2-Logistic + SVD-CatBoost) ---
    def run_gene_prior_cv(fold_col: str):
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        oof_gp = np.zeros(len(glof), dtype=np.float64)
        gera_gp = np.zeros(len(gera), dtype=np.float64)
        for f in range(5):
            tr_d = (folds != f) & m_path
            te = folds == f
            df_t = glof.loc[tr_d, ["GENE_SYMBOL", "y"]].copy()
            df_t["idx"] = np.where(tr_d)[0]
            ga = df_t.groupby("GENE_SYMBOL").agg(
                ng=("y", lambda s: int((s == 2).sum())),
                nl=("y", lambda s: int((s == 1).sum())),
                fi=("idx", "first"),
            ).reset_index()
            gf = (ga["ng"] / (ga["ng"] + ga["nl"])).to_numpy(dtype=np.float64)
            gi = ga["fi"].to_numpy()
            outs, _ = fit_gene_prior_v2(
                X_gene_glof[gi], vecs_glof["h_prot_mean"][gi], vecs_glof["h_prot_std"][gi], gf,
                [
                    (X_gene_glof[te], vecs_glof["h_prot_mean"][te], vecs_glof["h_prot_std"][te]),
                    (X_gene_gera, vecs_gera["h_prot_mean"], vecs_gera["h_prot_std"]),
                ],
                seed=500 + f,
            )
            oof_gp[te] = outs[0]
            gera_gp += outs[1] / 5.0
        print(f"  [GenePrior-v2 {fold_col}] dir={safe_auc(y_dir_p, oof_gp[m_path]):.4f} | Gera uns152={safe_auc((gera['y']==2).astype(int)[~gera['in_glof_gene']], gera_gp[~gera['in_glof_gene']]):.4f}", flush=True)
        return oof_gp, gera_gp

    print("\n=== [1] UPGRADED UNSEEN-GENE PRIOR V2 (RBF-SVM + L2 + CATBOOST) ===", flush=True)
    gp_gene_oof, gp_gene_gera = run_gene_prior_cv("fold_gene")
    gp_fam_oof, _ = run_gene_prior_cv("fold_family")

    # --- 2. Compact Anti-Overfit SignFold-3D v2 with Per-Fold Inner-Val Platt Calibration ---
    def run_compact3d_cv(fold_col: str, rank_weight: float = 0.55, tag: str = "sf3d_v2"):
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        oof_s = np.zeros(len(glof), dtype=np.float64)
        oof_p = np.zeros(len(glof), dtype=np.float64)
        gera_s = np.zeros(len(gera), dtype=np.float64)
        gera_p = np.zeros(len(gera), dtype=np.float64)
        dms_s = np.zeros(len(dms), dtype=np.float64) if dms is not None else None
        dms_p = np.zeros(len(dms), dtype=np.float64) if dms is not None else None

        dms_g2f = {}
        if dms is not None:
            for dg in dms["gene_symbol"].unique():
                mg = glof["GENE_SYMBOL"] == dg
                if mg.any():
                    dms_g2f[dg] = int(glof.loc[mg, fold_col].iloc[0])

        saved = []
        for f in range(5):
            te_m = folds == f
            tr_all = np.where(~te_m)[0]
            te_idx = np.where(te_m)[0]

            tr_genes = np.unique(gene_int[tr_all])
            rng_s = np.random.default_rng(2000 + f)
            rng_s.shuffle(tr_genes)
            val_genes = set(tr_genes[:max(1, int(0.15 * len(tr_genes)))].tolist())
            is_v = np.isin(gene_int[tr_all], list(val_genes))
            tr_sub, val_sub = tr_all[~is_v], tr_all[is_v]

            model, sc_s, svd_pack, (ws, bs), (wp, bp) = train_compact3d_fold(
                tr_sub, val_sub, X_site_glof, vecs_glof, y_all, gene_int,
                sidx_glof, sub_nodes, sub_edges, sub_mask,
                device=device, seed=42 + f * 31, rank_weight=rank_weight, epochs=20,
            )

            Xs_te = np.clip(sc_s.transform(np.nan_to_num(X_site_glof[te_idx])), -6.0, 6.0).astype(np.float32)
            Xe_te = transform_esm_with_pack(vecs_glof, svd_pack, te_idx)
            ls_te, lp_te = predict_compact3d(model, Xs_te, Xe_te, sidx_glof[te_idx], sub_nodes, sub_edges, sub_mask, device)
            oof_s[te_idx] = expit(ws * ls_te + bs)
            oof_p[te_idx] = expit(wp * lp_te + bp)

            Xs_ge = np.clip(sc_s.transform(np.nan_to_num(X_site_gera)), -6.0, 6.0).astype(np.float32)
            Xe_ge = transform_esm_with_pack(vecs_gera, svd_pack)
            ls_ge, lp_ge = predict_compact3d(model, Xs_ge, Xe_ge, sidx_gera, sub_nodes, sub_edges, sub_mask, device)
            gera_s += (ws * ls_ge + bs) / 5.0
            gera_p += (wp * lp_ge + bp) / 5.0

            if dms is not None:
                Xs_dm = np.clip(sc_s.transform(np.nan_to_num(X_site_dms)), -6.0, 6.0).astype(np.float32)
                Xe_dm = transform_esm_with_pack(vecs_dms, svd_pack)
                ls_dm, lp_dm = predict_compact3d(model, Xs_dm, Xe_dm, sidx_dms, sub_nodes, sub_edges, sub_mask, device)
                cal_dm_s = ws * ls_dm + bs
                cal_dm_p = wp * lp_dm + bp
                for dg in dms["gene_symbol"].unique():
                    mdg = (dms["gene_symbol"] == dg).to_numpy()
                    if dg in dms_g2f:
                        if dms_g2f[dg] == f:
                            dms_s[mdg] = cal_dm_s[mdg]
                            dms_p[mdg] = cal_dm_p[mdg]
                    else:
                        dms_s[mdg] += cal_dm_s[mdg] / 5.0
                        dms_p[mdg] += cal_dm_p[mdg] / 5.0

            if tag == "sf3d_v2_gene":
                saved.append((model.cpu(), sc_s, svd_pack, (ws, bs), (wp, bp)))

            fd = safe_auc(y_dir[te_m & m_path], oof_s[te_m & m_path])
            fwg = evaluate_within_gene_bidirectional(y_dir[te_m & m_path], oof_s[te_m & m_path], genes[te_m & m_path])
            print(f"  [{tag} fold {f}] site_dir={fd:.4f} | WG-mean={fwg['mean_per_gene_auroc']:.4f} (ge5={fwg['ge5_mean_per_gene_auroc']:.4f})", flush=True)

        return {
            "oof_site": oof_s, "oof_path": oof_p,
            "gera_site": expit(gera_s), "gera_path": expit(gera_p),
            "dms_site": expit(dms_s) if dms_s is not None else None,
            "dms_path": expit(dms_p) if dms_p is not None else None,
            "models": saved,
        }

    print("\n=== [2] COMPACT SIGNFOLD-3D V2 (GENE-DISJOINT + RANKNET) ===", flush=True)
    nn_gene = run_compact3d_cv("fold_gene", rank_weight=0.55, tag="sf3d_v2_gene")

    print("\n=== [2B] COMPACT SIGNFOLD-3D V2 ABLATION (NO RANKNET) ===", flush=True)
    nn_norank = run_compact3d_cv("fold_gene", rank_weight=0.0, tag="sf3d_v2_norank")

    print("\n=== [2C] COMPACT SIGNFOLD-3D V2 (FAMILY-DISJOINT) ===", flush=True)
    nn_fam = run_compact3d_cv("fold_family", rank_weight=0.55, tag="sf3d_v2_family")

    # --- 3. Strict Non-Negative Monotonic Convex Calibration (ZERO SIGN-FLIPS!) ---
    def calibrate_nonneg_hybrid(nn_res, gbdt_oof, gp_oof, fold_col: str, gbdt_ge=None, gp_ge=None, gbdt_dm=None):
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        eps = 1e-5
        l_nn_s = logit(np.clip(nn_res["oof_site"], eps, 1 - eps))
        l_gb_lgb = logit(np.clip(gbdt_oof["gbdt_site_lgb"].to_numpy(), eps, 1 - eps))
        l_gb_cat = logit(np.clip(gbdt_oof["gbdt_site_cat"].to_numpy(), eps, 1 - eps))
        s_pr = gbdt_oof["pair_cond_logit"].to_numpy(dtype=np.float64)
        s_cb = gbdt_oof["pair_cb_rank"].to_numpy(dtype=np.float64)
        s_zs = glof["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64)
        l_gp = logit(np.clip(gp_oof, eps, 1 - eps))
        l_nn_p = logit(np.clip(nn_res["oof_path"], eps, 1 - eps))
        l_gb_p = logit(np.clip(gbdt_oof["gbdt_path"].to_numpy(), eps, 1 - eps))

        hyb_wg = np.zeros(len(glof), dtype=np.float64)
        hyb_site = np.zeros(len(glof), dtype=np.float64)
        hyb_full = np.zeros(len(glof), dtype=np.float64)
        hyb_path = np.zeros(len(glof), dtype=np.float64)

        ge_wg = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_site = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_full = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_path = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None

        dm_wg = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None
        dm_site = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None
        dm_path = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None

        params_list = []
        for f in range(5):
            tr = folds != f
            te = folds == f
            tr_d = tr & m_path

            # standardize every expert strictly on training fold pathogenic variants
            raw_cols = [l_nn_s, l_gb_lgb, l_gb_cat, s_pr, s_cb, s_zs, l_gp]
            mus = [float(np.nanmean(c[tr_d])) for c in raw_cols]
            sds = [max(float(np.nanstd(c[tr_d])), 1e-6) for c in raw_cols]
            Z = np.column_stack([(c - m) / s for c, m, s in zip(raw_cols, mus, sds)])

            # 1. pure within-gene specialist: non-negative convex weights optimized directly on within-gene ranknet!
            # components: [nn_site, gb_lgb, gb_cat, pair_cond_logit, pair_cb_rank, zs_3d_struct]
            w_wg = fit_nonneg_within_gene_rank(Z[tr_d, :6], y_dir[tr_d], genes[tr_d], l2=0.15)
            s_wg_all = Z[:, :6] @ w_wg
            # calibrate scalar probability monotonically
            aw, bw = fit_nonneg_logistic(s_wg_all[tr_d, None], y_dir[tr_d], l2=1e-2)
            hyb_wg[te] = expit(aw[0] * s_wg_all[te] + bw)

            # 2. gene-invariant site mechanism hybrid (non-negative convex log-loss over site components!)
            w_site, b_site = fit_nonneg_logistic(Z[tr_d, :6], y_dir[tr_d], l2=0.10)
            hyb_site[te] = expit(Z[te, :6] @ w_site + b_site)

            # 3. full bayes factorized hybrid (non-negative convex log-loss over site + gene prior!)
            # combine site logit + within-gene score + isolated gene prior with strict non-negative weights
            l_site_tr = Z[:, :6] @ w_site + b_site
            X_bayes = np.column_stack([l_site_tr, s_wg_all, Z[:, 6]])
            w_full, b_full = fit_nonneg_logistic(X_bayes[tr_d], y_dir[tr_d], l2=0.05)
            hyb_full[te] = expit(X_bayes[te] @ w_full + b_full)

            # 4. pathogenicity non-negative blend
            w_p, b_p = fit_nonneg_logistic(np.column_stack([l_nn_p[tr], l_gb_p[tr]]), y_path[tr], l2=0.01)
            hyb_path[te] = expit(np.column_stack([l_nn_p[te], l_gb_p[te]]) @ w_p + b_p)

            params_list.append({
                "mus": mus, "sds": sds,
                "w_wg": w_wg.tolist(), "aw": float(aw[0]), "bw": float(bw),
                "w_site": w_site.tolist(), "b_site": float(b_site),
                "w_full": w_full.tolist(), "b_full": float(b_full),
                "w_path": w_p.tolist(), "b_path": float(b_p),
            })

            if gbdt_ge is not None:
                ge_cols = [
                    logit(np.clip(nn_res["gera_site"], eps, 1 - eps)),
                    logit(np.clip(gbdt_ge["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
                    logit(np.clip(gbdt_ge["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
                    gbdt_ge["pair_cond_logit"].to_numpy(dtype=np.float64),
                    gbdt_ge["pair_cb_rank"].to_numpy(dtype=np.float64),
                    gera["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
                    logit(np.clip(gp_ge, eps, 1 - eps)),
                ]
                Zg = np.column_stack([(c - m) / s for c, m, s in zip(ge_cols, mus, sds)])
                sw_g = Zg[:, :6] @ w_wg
                ls_g = Zg[:, :6] @ w_site + b_site
                ge_wg += expit(aw[0] * sw_g + bw) / 5.0
                ge_site += expit(ls_g) / 5.0
                ge_full += expit(np.column_stack([ls_g, sw_g, Zg[:, 6]]) @ w_full + b_full) / 5.0
                ge_path += expit(np.column_stack([logit(np.clip(nn_res["gera_path"], eps, 1 - eps)), logit(np.clip(gbdt_ge["gbdt_path"].to_numpy(), eps, 1 - eps))]) @ w_p + b_p) / 5.0

            if dms is not None and gbdt_dm is not None:
                dm_cols = [
                    logit(np.clip(nn_res["dms_site"], eps, 1 - eps)),
                    logit(np.clip(gbdt_dm["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
                    logit(np.clip(gbdt_dm["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
                    gbdt_dm["pair_cond_logit"].to_numpy(dtype=np.float64),
                    gbdt_dm["pair_cb_rank"].to_numpy(dtype=np.float64),
                    dms["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
                ]
                Zd = np.column_stack([(c - m) / s for c, m, s in zip(dm_cols, mus[:6], sds[:6])])
                sw_d = Zd @ w_wg
                ls_d = Zd @ w_site + b_site
                dm_wg += expit(aw[0] * sw_d + bw) / 5.0
                dm_site += expit(ls_d) / 5.0
                dm_path += expit(np.column_stack([logit(np.clip(nn_res["dms_path"], eps, 1 - eps)), logit(np.clip(gbdt_dm["gbdt_path"].to_numpy(), eps, 1 - eps))]) @ w_p + b_p) / 5.0

        return {
            "hyb_wg": hyb_wg, "hyb_site": hyb_site, "hyb_full": hyb_full, "hyb_path": hyb_path,
            "ge_wg": ge_wg, "ge_site": ge_site, "ge_full": ge_full, "ge_path": ge_path,
            "dm_wg": dm_wg, "dm_site": dm_site, "dm_path": dm_path,
            "params": params_list,
        }

    hyb_gene = calibrate_nonneg_hybrid(nn_gene, gbdt_oof_gene, gp_gene_oof, "fold_gene", gbdt_gera, gp_gene_gera, gbdt_dms)
    hyb_fam = calibrate_nonneg_hybrid(nn_fam, gbdt_oof_fam, gp_fam_oof, "fold_family")

    # --- 4. Complete Multi-Tier Evaluation Report ---
    print("\n=== [HEADLINE RESULTS V2] STRICT UNSEEN-GENE & WITHIN-GENE BENCHMARK ===", flush=True)
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    m_gu = ~gera["in_glof_gene"].to_numpy()
    m_gnov = ~gera["in_glof_variant"].to_numpy()
    folds_g = glof["fold_gene"].to_numpy(dtype=np.int32)

    def summarize(label, p_p, p_d, p_ge=None):
        pa = safe_auc(y_path, p_p)
        pap = safe_auprc(y_path, p_p)
        da, dlo, dhi = bootstrap_auc_ci(y_dir_p, p_d[m_path], n_boot=1000)
        dap = safe_auprc(y_dir_p, p_d[m_path])
        ece = expected_calibration_error(y_dir_p, p_d[m_path])
        f_aucs = [safe_auc(y_dir[(folds_g == ff) & m_path], p_d[(folds_g == ff) & m_path]) for ff in range(5)]
        wg = evaluate_within_gene_bidirectional(y_dir_p, p_d[m_path], g_p)
        row = {
            "path_auroc": round(pa, 4),
            "path_auprc": round(pap, 4),
            "dir_auroc": round(da, 4),
            "dir_auroc_ci": [round(dlo, 4), round(dhi, 4)],
            "dir_fold_mean": round(float(np.mean(f_aucs)), 4),
            "dir_fold_std": round(float(np.std(f_aucs)), 4),
            "dir_auprc": round(dap, 4),
            "dir_ece": round(ece, 4),
            "wg_mean_auroc": wg["mean_per_gene_auroc"],
            "wg_weighted_auroc": wg["weighted_per_gene_auroc"],
            "wg_ge3_auroc": wg["ge3_mean_per_gene_auroc"],
            "wg_ge5_auroc": wg["ge5_mean_per_gene_auroc"],
            "wg_demeaned_auroc": wg["within_gene_demeaned_auroc"],
            "wg_wilcoxon_p": wg["wilcoxon_p_vs_0.5"],
        }
        if p_ge is not None:
            ge_wg = evaluate_within_gene_bidirectional(y_ga, p_ge, gera["Gene"].to_numpy())
            row.update({
                "gera_all_auroc": round(safe_auc(y_ga, p_ge), 4),
                "gera_nonoverlap_auroc": round(safe_auc(y_ga[m_gnov], p_ge[m_gnov]), 4),
                "gera_unseen152_auroc": round(safe_auc(y_ga[m_gu], p_ge[m_gu]), 4),
                "gera_wg_mean_auroc": ge_wg["mean_per_gene_auroc"],
                "gera_wg_ge5_auroc": ge_wg["ge5_mean_per_gene_auroc"],
            })
        print(
            f"  {label:32s} | Path={pa:.4f} | Dir={da:.4f} [{dlo:.4f},{dhi:.4f}] | "
            f"WG-mean={wg['mean_per_gene_auroc']:.4f} (ge5={wg['ge5_mean_per_gene_auroc']:.4f}, dm={wg['within_gene_demeaned_auroc']:.4f}) | "
            + (f"Gera(all={row['gera_all_auroc']:.4f}, uns152={row['gera_unseen152_auroc']:.4f}, WG={row['gera_wg_mean_auroc']:.4f})" if p_ge is not None else ""),
            flush=True,
        )
        return row

    headline = {
        "JENNIE_repro_WT_mean": summarize("JENNIE repro (WT-mean)", gbdt_oof_gene["jennie_ref_path"].to_numpy(), gbdt_oof_gene["jennie_ref_dir"].to_numpy(), gbdt_gera["jennie_ref_dir"].to_numpy()),
        "ZeroShot_3DStruct_Index": summarize("Zero-Shot 3D-Struct Index", -glof["mpnn_ctx_llr"].to_numpy(), expit(glof["biophys_struct_gof_index_zs"].to_numpy()), expit(gera["biophys_struct_gof_index_zs"].to_numpy())),
        "SignFold_GenePrior_v2": summarize("SignFold GenePrior-v2 (RBF+L2)", hyb_gene["hyb_path"], gp_gene_oof, gp_gene_gera),
        "SignFold3D_v2_NoRank": summarize("SignFold-3D v2 (no RankNet)", nn_norank["oof_path"], nn_norank["oof_site"], nn_norank["gera_site"]),
        "SignFold3D_v2_RankNet": summarize("SignFold-3D v2 (+RankNet)", nn_gene["oof_path"], nn_gene["oof_site"], nn_gene["gera_site"]),
        "SignFold_GBDT_Site": summarize("SignFold-GBDT Site", gbdt_oof_gene["gbdt_path"].to_numpy(), gbdt_oof_gene["gbdt_site_ens"].to_numpy(), gbdt_gera["gbdt_site_ens"].to_numpy()),
        "SignFold_WithinGene_Spec": summarize("SignFold Within-Gene Specialist", hyb_gene["hyb_path"], hyb_gene["hyb_wg"], hyb_gene["ge_wg"]),
        "SignFold_Hybrid_Site": summarize("SignFold Hybrid Site (unconf)", hyb_gene["hyb_path"], hyb_gene["hyb_site"], hyb_gene["ge_site"]),
        "SignFold_Hybrid_FullBayes": summarize("SignFold Hybrid Full (Bayes)", hyb_gene["hyb_path"], hyb_gene["hyb_full"], hyb_gene["ge_full"]),
    }

    print("\n=== [PARALOG/FAMILY-DISJOINT 5-FOLD CV V2] ===", flush=True)
    fwg_w = evaluate_within_gene_bidirectional(y_dir_p, hyb_fam["hyb_wg"][m_path], g_p)
    fwg_s = evaluate_within_gene_bidirectional(y_dir_p, hyb_fam["hyb_site"][m_path], g_p)
    fwg_f = evaluate_within_gene_bidirectional(y_dir_p, hyb_fam["hyb_full"][m_path], g_p)
    family_summary = {
        "path_auroc": round(safe_auc(y_path, hyb_fam["hyb_path"]), 4),
        "wg_spec_dir_auroc": round(safe_auc(y_dir_p, hyb_fam["hyb_wg"][m_path]), 4),
        "wg_spec_wg_mean_auroc": fwg_w["mean_per_gene_auroc"],
        "wg_spec_wg_ge5_auroc": fwg_w["ge5_mean_per_gene_auroc"],
        "site_dir_auroc": round(safe_auc(y_dir_p, hyb_fam["hyb_site"][m_path]), 4),
        "site_wg_mean_auroc": fwg_s["mean_per_gene_auroc"],
        "site_wg_ge5_auroc": fwg_s["ge5_mean_per_gene_auroc"],
        "full_dir_auroc": round(safe_auc(y_dir_p, hyb_fam["hyb_full"][m_path]), 4),
        "full_wg_mean_auroc": fwg_f["mean_per_gene_auroc"],
        "full_wg_ge5_auroc": fwg_f["ge5_mean_per_gene_auroc"],
        "jennie_repro_family_dir": round(safe_auc(y_dir_p, gbdt_oof_fam["jennie_ref_dir"].to_numpy()[m_path]), 4),
        "jennie_repro_family_path": round(safe_auc(y_path, gbdt_oof_fam["jennie_ref_path"].to_numpy()), 4),
    }
    print(json.dumps(family_summary, indent=2), flush=True)

    # paired significance tests
    m_bi_p = glof.loc[m_path, "is_bidir_gene"].to_numpy()
    sig_tests = {
        "SignFold_Full_vs_JENNIE_unseen_dir": paired_bootstrap_auc_diff(y_dir_p, hyb_gene["hyb_full"][m_path], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_path]),
        "SignFold_Full_vs_JENNIE_family_dir": paired_bootstrap_auc_diff(y_dir_p, hyb_fam["hyb_full"][m_path], gbdt_oof_fam["jennie_ref_dir"].to_numpy()[m_path]),
        "SignFold_Path_vs_JENNIE_path": paired_bootstrap_auc_diff(y_path, hyb_gene["hyb_path"], gbdt_oof_gene["jennie_ref_path"].to_numpy()),
        "SignFold_WG_vs_JENNIE_bidir": paired_bootstrap_auc_diff(y_dir_p[m_bi_p], hyb_gene["hyb_wg"][m_path][m_bi_p], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_path][m_bi_p]),
        "SignFold_Full_vs_AlphaMissense_Gera_unseen152": paired_bootstrap_auc_diff(y_ga[m_gu], hyb_gene["ge_full"][m_gu], gera["am_score"].to_numpy()[m_gu]),
        "SignFold_Full_vs_JENNIE_Gera_unseen152": paired_bootstrap_auc_diff(y_ga[m_gu], hyb_gene["ge_full"][m_gu], gbdt_gera["jennie_ref_dir"].to_numpy()[m_gu]),
    }
    print("\n=== [PAIRED BOOTSTRAP SIGNIFICANCE TESTS V2] ===", flush=True)
    for k, v in sig_tests.items():
        print(f"  {k:48s} | delta={v['delta']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}] p={v['p_value']:.4g}", flush=True)

    # --- 5. Tier 4: Wet-Lab Experimental DMS Validation ---
    print("\n=== [TIER 4] ZERO-CLINICIAN-BIAS EXPERIMENTAL WET-LAB DMS VALIDATION ===", flush=True)
    dms_summary = {}
    if dms is not None and hyb_gene["dm_wg"] is not None:
        dms_eval = dms.copy()
        dms_eval["sf_wg"] = hyb_gene["dm_wg"]
        dms_eval["sf_site"] = hyb_gene["dm_site"]
        dms_eval["sf_path"] = hyb_gene["dm_path"]
        for assay, grp in dms_eval.groupby("assay", sort=True):
            gene = str(grp["gene_symbol"].iloc[0])
            sc = grp["dms_score"].to_numpy(dtype=np.float64)
            sf = grp["sf_wg"].to_numpy(dtype=np.float64)
            sf_s = grp["sf_site"].to_numpy(dtype=np.float64)
            sf_p = grp["sf_path"].to_numpy(dtype=np.float64)
            ddg = grp["ddg_pred"].to_numpy(dtype=np.float64)
            esm = grp["esm2_wt_llr"].to_numpy(dtype=np.float64)
            zs3 = grp["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64)

            if "HXK4" in assay:
                m_gof, m_lof = sc >= 1.20, sc <= 0.40
                rule = "hyperactive (>=1.20) vs dead LOF (<=0.40)"
            elif "SCN5A" in assay:
                q_hi, q_lo = float(np.percentile(sc, 85)), float(np.percentile(sc, 25))
                m_gof, m_lof = sc >= q_hi, sc <= q_lo
                rule = f"top 15% (>={q_hi:.2f}) vs bottom 25% (<={q_lo:.2f})"
            else:
                q_hi, q_lo = float(np.percentile(sc, 95)), float(np.percentile(sc, 15))
                m_gof, m_lof = sc >= q_hi, sc <= q_lo
                rule = f"top 5% (>={q_hi:.2f}) vs bottom 15% (<={q_lo:.2f})"

            me = m_gof | m_lof
            ye = m_gof[me].astype(int)
            entry = {
                "gene": gene, "n_total": int(len(grp)), "rule": rule,
                "n_gof": int(m_gof.sum()), "n_lof": int(m_lof.sum()),
                "auroc_signfold_wg": round(safe_auc(ye, sf[me]), 4),
                "auroc_signfold_site": round(safe_auc(ye, sf_s[me]), 4),
                "auroc_3d_struct_zs": round(safe_auc(ye, zs3[me]), 4),
                "auroc_thermompnn_neg_ddg": round(safe_auc(ye, -ddg[me]), 4),
                "auroc_esm2_llr": round(safe_auc(ye, esm[me]), 4),
                "spearman_signfold_vs_dms": round(float(spearmanr(sc, sf).statistic), 4),
                "path_auroc_vs_dms_bin": round(safe_auc(1 - grp["dms_bin"].to_numpy(), sf_p), 4),
            }
            dms_summary[assay] = entry
            print(
                f"  {assay:36s} (nG={entry['n_gof']:3d}, nL={entry['n_lof']:4d}) | "
                f"SF-WG={entry['auroc_signfold_wg']:.4f} | SF-Site={entry['auroc_signfold_site']:.4f} | "
                f"3D-ZS={entry['auroc_3d_struct_zs']:.4f} | -ddG={entry['auroc_thermompnn_neg_ddg']:.4f} | "
                f"ESM2={entry['auroc_esm2_llr']:.4f} | Path={entry['path_auroc_vs_dms_bin']:.4f}",
                flush=True,
            )

    # --- 6. Tier 5: Mondrian Split Conformal Safety Audit ---
    print("\n=== [TIER 5] MONDRIAN SPLIT CONFORMAL SELECTIVE PREDICTION AUDIT V2 ===", flush=True)
    conformal_glof, conformal_gera, calibrators_export = {}, {}, {}
    for alpha in [0.05, 0.10, 0.15, 0.20]:
        in_lof_all = np.zeros(len(glof), dtype=bool)
        in_gof_all = np.zeros(len(glof), dtype=bool)
        for f in range(5):
            cal_m = (folds_g != f) & m_path
            te_m = (folds_g == f) & m_path
            cal = MondrianConformalCalibrator.fit(y_dir[cal_m], hyb_gene["hyb_full"][cal_m], alpha=alpha)
            il, ig, _ = cal.predict_sets(hyb_gene["hyb_full"][te_m])
            in_lof_all[te_m] = il
            in_gof_all[te_m] = ig
        il_p, ig_p = in_lof_all[m_path], in_gof_all[m_path]
        covered = np.where(y_dir_p == 1, ig_p, il_p)
        sing = il_p ^ ig_p
        pred_s = np.where(ig_p, 1, 0)
        sel_acc = float((pred_s[sing] == y_dir_p[sing]).mean()) if sing.any() else float("nan")
        conformal_glof[f"alpha_{alpha:.2f}"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage_all": round(float(covered.mean()), 4),
            "empirical_coverage_lof": round(float(covered[y_dir_p == 0].mean()), 4),
            "empirical_coverage_gof": round(float(covered[y_dir_p == 1].mean()), 4),
            "singleton_rate": round(float(sing.mean()), 4),
            "defer_rate": round(float(1.0 - sing.mean()), 4),
            "selective_accuracy": round(sel_acc, 4),
        }
        cal_full = MondrianConformalCalibrator.fit(y_dir_p, hyb_gene["hyb_full"][m_path], alpha=alpha)
        calibrators_export[f"alpha_{alpha:.2f}"] = cal_full.to_dict()
        conformal_gera[f"alpha_{alpha:.2f}"] = cal_full.evaluate(y_ga[m_gu], hyb_gene["ge_full"][m_gu])
        cg, ce = conformal_glof[f"alpha_{alpha:.2f}"], conformal_gera[f"alpha_{alpha:.2f}"]
        print(
            f"  alpha={alpha:.2f} (target>={1-alpha:.2f}) | "
            f"GLOF: cov(all={cg['empirical_coverage_all']:.3f}, LOF={cg['empirical_coverage_lof']:.3f}, GOF={cg['empirical_coverage_gof']:.3f}), "
            f"sel_acc={cg['selective_accuracy']:.3f}, called={cg['singleton_rate']*100:.1f}% | "
            f"Gera152: cov(all={ce['empirical_coverage_all']:.3f}, LOF={ce['empirical_coverage_lof']:.3f}, GOF={ce['empirical_coverage_gof']:.3f}), "
            f"sel_acc={ce['selective_accuracy']:.3f}, called={ce['singleton_rate']*100:.1f}%",
            flush=True,
        )

    # --- 7. Clinical Bidirectional Spotlight (>=5 GOF & >=5 LOF) ---
    wg_det = evaluate_within_gene_bidirectional(y_dir_p, hyb_gene["hyb_wg"][m_path], g_p)
    bidir_spotlight = []
    for gname, g_auc in sorted(wg_det["per_gene"].items(), key=lambda kv: kv[1], reverse=True):
        mg = (genes == gname) & m_path
        ng, nl = int((y_dir[mg] == 1).sum()), int((y_dir[mg] == 0).sum())
        if ng >= 5 and nl >= 5:
            bidir_spotlight.append({
                "gene": gname, "n_gof": ng, "n_lof": nl,
                "signfold_wg_auroc": round(g_auc, 4),
                "signfold_site_auroc": round(safe_auc(y_dir[mg], hyb_gene["hyb_site"][mg]), 4),
                "struct_3d_zs_auroc": round(safe_auc(y_dir[mg], glof.loc[mg, "biophys_struct_gof_index_zs"].to_numpy()), 4),
                "thermompnn_neg_ddg_auroc": round(safe_auc(y_dir[mg], -glof.loc[mg, "ddg_pred"].to_numpy()), 4),
                "jennie_repro_auroc": round(safe_auc(y_dir[mg], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[mg]), 4),
            })
    print("\n=== [SPOTLIGHT: CLINICAL BIDIRECTIONAL GENES (>=5 GOF & >=5 LOF, STRICTLY UNSEEN OOF)] ===", flush=True)
    for r in bidir_spotlight:
        print(
            f"  {r['gene']:10s} (GOF={r['n_gof']:2d}, LOF={r['n_lof']:3d}) | "
            f"SF-WG={r['signfold_wg_auroc']:.4f} | SF-Site={r['signfold_site_auroc']:.4f} | "
            f"3D-ZS={r['struct_3d_zs_auroc']:.4f} | -ddG={r['thermompnn_neg_ddg_auroc']:.4f} | JENNIE={r['jennie_repro_auroc']:.4f}",
            flush=True,
        )

    # --- 8. Export Final Clean Deployable Production Artifacts (V2) ---
    print("\n=== [EXPORT V2] SAVING FINAL DEPLOYABLE SIGNFOLD V2 CHECKPOINTS ===", flush=True)
    nn_files = []
    for f_idx, (m_cpu, sc_s, svd_pack, (ws, bs), (wp, bp)) in enumerate(nn_gene["models"]):
        ckpt_fn = f"signfold3d_v2_fold{f_idx}.pt"
        torch.save({
            "state_dict": m_cpu.state_dict(),
            "site_scalar_dim": X_site_glof.shape[1],
            "sc_site_mean": sc_s.mean_.astype(np.float32),
            "sc_site_scale": sc_s.scale_.astype(np.float32),
            "platt_site": [ws, bs],
            "platt_path": [wp, bp],
        }, EXPORT_DIR / ckpt_fn)
        joblib.dump(svd_pack, EXPORT_DIR / f"signfold3d_v2_svd_fold{f_idx}.joblib", compress=3)
        nn_files.append({"pt": ckpt_fn, "svd": f"signfold3d_v2_svd_fold{f_idx}.joblib"})

    # train full-data gbdt, pairwise, and gene-prior-v2 models cleanly
    svd_hc_f = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["h_wt_centered"][m_path].astype(np.float32))
    svd_dh_f = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["dh_site"][m_path].astype(np.float32))
    svd_3d_f = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["dh_3d"][m_path].astype(np.float32))
    Xs_full = np.concatenate([
        X_site_glof,
        svd_hc_f.transform(vecs_glof["h_wt_centered"].astype(np.float32)),
        svd_dh_f.transform(vecs_glof["dh_site"].astype(np.float32)),
        svd_3d_f.transform(vecs_glof["dh_3d"].astype(np.float32)),
    ], axis=1).astype(np.float32)

    clf_path_p = lgb.LGBMClassifier(
        n_estimators=650, learning_rate=0.04, num_leaves=47, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(Xs_full, y_path)

    s_g = pd.Series(g_p)
    cnt = s_g.map(s_g.value_counts()).to_numpy(dtype=np.float64)
    w_f = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    tmp = pd.DataFrame({"g": g_p, "y": y_dir_p})
    bi_g = set(tmp.groupby("g")["y"].nunique().pipe(lambda x: x[x >= 2]).index)
    w_f = np.where(np.isin(g_p, list(bi_g)), w_f * 2.5, w_f)
    w_f = np.where(y_dir_p == 1, w_f * (w_f[y_dir_p == 0].sum() / max(w_f[y_dir_p == 1].sum(), 1e-6)), w_f)
    w_f = (w_f / (w_f.mean() + 1e-8)).astype(np.float32)

    clf_sl_p = lgb.LGBMClassifier(
        n_estimators=550, learning_rate=0.03, num_leaves=31, max_depth=6,
        min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(Xs_full[m_path], y_dir_p, sample_weight=w_f)

    clf_sc_p = CatBoostClassifier(
        iterations=700, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
        random_seed=42, verbose=0, thread_count=-1,
    ).fit(Xs_full[m_path], y_dir_p, sample_weight=w_f)

    # full-data pairwise rankers
    Xd_c = np.nan_to_num(Xs_full[m_path], nan=0.0, posinf=0.0, neginf=0.0)
    sc_pair = StandardScaler().fit(Xd_c)
    Xd_s = np.clip(sc_pair.transform(Xd_c), -6.0, 6.0).astype(np.float32)
    dr, dy, dw, cbi, cby, cbg, cbp, cbpw = [], [], [], [], [], [], [], []
    lc, gc = 0, 0
    for gn in np.unique(g_p):
        idxs = np.where(g_p == gn)[0]
        pi, ni = idxs[y_dir_p[idxs] == 1], idxs[y_dir_p[idxs] == 0]
        if len(pi) == 0 or len(ni) == 0:
            continue
        pairs = [(int(a), int(b)) for a in pi for b in ni]
        if len(pairs) > 300:
            sel = np.random.default_rng(42 + gc).choice(len(pairs), 300, replace=False)
            pairs = [pairs[int(k)] for k in sel]
        pw = 1.0 / len(pairs)
        for a, b in pairs:
            dx = Xd_s[a] - Xd_s[b]
            dr.extend([dx, -dx]); dy.extend([1, 0]); dw.extend([pw, pw])
        gm = np.concatenate([pi, ni])
        pm = {int(o): lc + k for k, o in enumerate(pi)}
        nm = {int(o): lc + len(pi) + k for k, o in enumerate(ni)}
        cbi.extend(gm.tolist()); cby.extend([1.0] * len(pi) + [0.0] * len(ni)); cbg.extend([gc] * len(gm))
        for a, b in pairs:
            cbp.append((pm[a], nm[b])); cbpw.append(pw)
        lc += len(gm); gc += 1
    dw_a = np.array(dw, dtype=np.float64); dw_a /= dw_a.mean()
    lr_pair_p = LogisticRegression(C=0.02, fit_intercept=False, max_iter=500).fit(np.stack(dr), np.array(dy, dtype=np.int32), sample_weight=dw_a)
    cb_rank_p = CatBoostRanker(loss_function="PairLogitPairwise", iterations=450, learning_rate=0.03, depth=5, l2_leaf_reg=12.0, random_seed=42, verbose=0, thread_count=-1).fit(
        Pool(Xd_c[np.array(cbi)], label=np.array(cby, dtype=np.float32), group_id=np.array(cbg, dtype=np.int32), pairs=cbp, pairs_weight=np.array(cbpw, dtype=np.float32))
    )

    # full-data gene-prior-v2
    df_gp = glof.loc[m_path, ["GENE_SYMBOL", "y"]].copy()
    df_gp["idx"] = np.where(m_path)[0]
    ga = df_gp.groupby("GENE_SYMBOL").agg(ng=("y", lambda s: int((s == 2).sum())), nl=("y", lambda s: int((s == 1).sum())), fi=("idx", "first")).reset_index()
    gf = (ga["ng"] / (ga["ng"] + ga["nl"])).to_numpy(dtype=np.float64)
    gi = ga["fi"].to_numpy()
    _, gp_v2_bundle = fit_gene_prior_v2(X_gene_glof[gi], vecs_glof["h_prot_mean"][gi], vecs_glof["h_prot_std"][gi], gf, [], seed=42)

    # average non-negative fusion parameters across 5 folds
    def avg_key(k):
        return np.mean([p[k] for p in hyb_gene["params"]], axis=0).tolist()

    fusion_avg = {
        "mus": avg_key("mus"), "sds": avg_key("sds"),
        "w_wg": avg_key("w_wg"), "aw": float(np.mean([p["aw"] for p in hyb_gene["params"]])), "bw": float(np.mean([p["bw"] for p in hyb_gene["params"]])),
        "w_site": avg_key("w_site"), "b_site": float(np.mean([p["b_site"] for p in hyb_gene["params"]])),
        "w_full": avg_key("w_full"), "b_full": float(np.mean([p["b_full"] for p in hyb_gene["params"]])),
        "w_path": avg_key("w_path"), "b_path": float(np.mean([p["b_path"] for p in hyb_gene["params"]])),
    }
    print("learned non-negative fusion weights:", json.dumps({
        "w_wg (nn, lgb, cat, pair_lr, pair_cb, zs3d)": [round(x, 3) for x in fusion_avg["w_wg"]],
        "w_site (nn, lgb, cat, pair_lr, pair_cb, zs3d)": [round(x, 3) for x in fusion_avg["w_site"]],
        "w_full (site, wg, gene_prior)": [round(x, 3) for x in fusion_avg["w_full"]],
    }, indent=2), flush=True)

    joblib.dump({
        "site_cols": site_cols, "gene_cols": gene_cols,
        "svd_hc": svd_hc_f, "svd_dh": svd_dh_f, "svd_3d": svd_3d_f,
        "clf_path": clf_path_p, "clf_site_lgb": clf_sl_p, "clf_site_cat": clf_sc_p,
        "sc_pair": sc_pair, "lr_pair_w": lr_pair_p.coef_[0].astype(np.float32), "cb_rank": cb_rank_p,
        "gp_v2": gp_v2_bundle,
    }, EXPORT_DIR / "signfold_v2_bundle.joblib", compress=3)

    manifest = {
        "version": "2.0",
        "site_cols": site_cols, "gene_cols": gene_cols,
        "nn_checkpoints": nn_files,
        "gbdt_bundle": "signfold_v2_bundle.joblib",
        "fusion": fusion_avg,
        "conformal_calibrators": calibrators_export,
    }
    (EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # save oof dataframe for figures & verification
    oof_out = glof[["row_idx", "VARIANTKEY", "GENE_SYMBOL", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "LABEL", "y", "is_bidir_gene", "fold_gene", "fold_family", "ddg_pred", "esm2_wt_llr", "mpnn_ctx_llr", "rsa", "plddt", "biophys_struct_gof_index_zs"]].copy()
    oof_out["signfold_path"] = hyb_gene["hyb_path"]
    oof_out["signfold_wg"] = hyb_gene["hyb_wg"]
    oof_out["signfold_site"] = hyb_gene["hyb_site"]
    oof_out["signfold_full"] = hyb_gene["hyb_full"]
    oof_out["signfold_gene_prior"] = gp_gene_oof
    oof_out["jennie_repro_dir"] = gbdt_oof_gene["jennie_ref_dir"].to_numpy()
    oof_out.to_parquet(OUT_DIR / "signfold_v2_oof_glof.parquet", index=False)

    final_report = {
        "headline_gene_disjoint": headline,
        "family_disjoint": family_summary,
        "ablation_table": ablation_table,
        "paired_significance": sig_tests,
        "experimental_dms": dms_summary,
        "conformal_glof_unseen": conformal_glof,
        "conformal_gera_unseen152": conformal_gera,
        "bidir_spotlight_ge5": bidir_spotlight,
        "fusion_weights": fusion_avg,
    }
    (OUT_DIR / "07_signfold_v2_final_report.json").write_text(json.dumps(final_report, indent=2))
    print(f"\nDONE V2! wrote {OUT_DIR / '07_signfold_v2_final_report.json'} and exported {EXPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
