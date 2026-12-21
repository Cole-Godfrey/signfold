"""signfold v2.1 final non-negative convex bayes calibration, full 5-tier audit,
clean production checkpoint export, and live end-to-end clinical verification.

runs in ~90 seconds on colab L4 using the cached 3d subgraphs, trained 5-fold
SignFoldNet 3d microenvironment models, and step-05 gbdt/pairwise/gene-prior
experts, fixing unconstrained fusion sign-flips without diluting cross-gene
bayes accuracy, and runs live end-to-end predictions on 4 iconic bidirectional
clinical gene pairs (8 variants including positions >1,022 aa).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.conformal import MondrianConformalCalibrator
from signfold.metrics import (
    bootstrap_auc_ci,
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_bootstrap_auc_diff,
    safe_auc,
    safe_auprc,
)
from signfold.models import SignFoldNet
from signfold.predictor import SignFoldPredictor

WORK = Path("/content/work")
DATA = WORK / "data"
FEAT_DIR = WORK / "features"
EMB_DIR = FEAT_DIR / "esm2_emb"
OUT_DIR = WORK / "results"
V1_EXPORT = WORK / "export_artifacts"
FINAL_EXPORT = WORK / "export_artifacts_final"
LIVE_DIR = WORK / "live_reports"
FINAL_EXPORT.mkdir(parents=True, exist_ok=True)
LIVE_DIR.mkdir(parents=True, exist_ok=True)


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
    p_mean = np.zeros((len(df), 1280), dtype=np.float16)
    p_idxs = np.array([p_map.get(str(u), -1) for u in df["uniprot_id"]], dtype=np.int64)
    vp = p_idxs >= 0
    p_mean[vp] = pm_arr[p_idxs[vp]]
    hc = (h_wt_site.astype(np.float32) - p_mean.astype(np.float32)).astype(np.float16)
    return {
        "h_wt_site": hc,
        "dh_site": v_npz["dh_site"][idx],
        "dh_3d": v_npz["dh_3d"][idx],
        "h_prot_mean": p_mean,
    }


def fit_nonneg_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1e-2,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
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


def fit_nonneg_within_gene_rank(X: np.ndarray, y: np.ndarray, genes: np.ndarray, l2: float = 0.15) -> np.ndarray:
    """fit non-negative convex weights w >= 0 directly minimizing within-gene pairwise ranknet loss."""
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
    if w.sum() > 1e-8:
        w = w / w.sum()
    return w.astype(np.float64)


@torch.inference_mode()
def score_signfold_net(
    net: SignFoldNet,
    X_site: np.ndarray,
    X_gene: np.ndarray,
    vecs: Dict[str, np.ndarray],
    sidx: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    idxs: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    net.eval()
    N = len(idxs)
    ls = np.zeros(N, dtype=np.float32)
    lp = np.zeros(N, dtype=np.float32)
    for s in range(0, N, batch_size):
        b = idxs[s:s + batch_size]
        si = sidx[b]
        nd = torch.from_numpy(sub_nodes[si].astype(np.float32)).to(device, non_blocking=True)
        out = net({
            "site_scalars": torch.from_numpy(X_site[b]).to(device, non_blocking=True),
            "gene_scalars": torch.from_numpy(X_gene[b]).to(device, non_blocking=True),
            "h_wt_site": torch.from_numpy(vecs["h_wt_site"][b].astype(np.float32)).to(device, non_blocking=True),
            "dh_site": torch.from_numpy(vecs["dh_site"][b].astype(np.float32)).to(device, non_blocking=True),
            "dh_3d": torch.from_numpy(vecs["dh_3d"][b].astype(np.float32)).to(device, non_blocking=True),
            "h_prot_mean": torch.from_numpy(vecs["h_prot_mean"][b].astype(np.float32)).to(device, non_blocking=True),
            "nbr_nodes": nd,
            "nbr_edges": torch.from_numpy(sub_edges[si].astype(np.float32)).to(device, non_blocking=True),
            "nbr_mask": torch.from_numpy(sub_mask[si]).to(device, non_blocking=True),
            "mpnn_site": nd[:, 0, :128],
        })
        ls[s:s + len(b)] = out["logit_site"].cpu().numpy()
        lp[s:s + len(b)] = out["logit_path"].cpu().numpy()
    return ls, lp


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold v2.1 final] running on {device}", flush=True)

    glof = pd.read_parquet(FEAT_DIR / "master_glof.parquet")
    gera = pd.read_parquet(FEAT_DIR / "master_gera.parquet")
    dms = pd.read_parquet(FEAT_DIR / "master_dms.parquet")
    site_cols, gene_cols = split_feature_columns(glof)

    X_site_glof = np.nan_to_num(glof[site_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_gene_glof = np.nan_to_num(glof[gene_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_site_gera = np.nan_to_num(gera[site_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_gene_gera = np.nan_to_num(gera[gene_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_site_dms = np.nan_to_num(dms[site_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_gene_dms = np.nan_to_num(dms[gene_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    vecs_glof = load_vectors_aligned(glof, "glof")
    vecs_gera = load_vectors_aligned(gera, "gera")
    vecs_dms = load_vectors_aligned(dms, "dms")

    zsub = np.load(FEAT_DIR / "site_3d_subgraphs.npz", allow_pickle=False)
    key_map = {(str(u), int(p)): i for i, (u, p) in enumerate(zip(zsub["uids"], zsub["positions"]))}
    sub_nodes, sub_edges, sub_mask = zsub["nodes"], zsub["edges"], zsub["mask"]
    sidx_glof = np.array([key_map.get((str(u), int(p)), 0) for u, p in zip(glof["uniprot_id"], glof["AA_POSITION"])], dtype=np.int64)
    sidx_gera = np.array([key_map.get((str(u), int(p)), 0) for u, p in zip(gera["uniprot_id"], gera["AA_POSITION"])], dtype=np.int64)
    sidx_dms = np.array([key_map.get((str(u), int(p)), 0) for u, p in zip(dms["uniprot_id"], dms["AA_POSITION"])], dtype=np.int64)

    # 1. score saved 5-fold SignFoldNet 3d models strictly out-of-fold (~10s on L4)
    folds_g = glof["fold_gene"].to_numpy(dtype=np.int32)
    nn_oof_ls = np.zeros(len(glof), dtype=np.float64)
    nn_oof_lp = np.zeros(len(glof), dtype=np.float64)
    nn_gera_ls = np.zeros(len(gera), dtype=np.float64)
    nn_gera_lp = np.zeros(len(gera), dtype=np.float64)
    nn_dms_ls = np.zeros(len(dms), dtype=np.float64)
    nn_dms_lp = np.zeros(len(dms), dtype=np.float64)

    dms_g2f = {}
    for dg in dms["gene_symbol"].unique():
        mg = glof["GENE_SYMBOL"] == dg
        if mg.any():
            dms_g2f[dg] = int(glof.loc[mg, "fold_gene"].iloc[0])

    for f in range(5):
        ckpt = torch.load(V1_EXPORT / f"signfold3d_fold{f}.pt", map_location="cpu", weights_only=False)
        net = SignFoldNet(
            site_scalar_dim=int(ckpt["site_scalar_dim"]),
            gene_scalar_dim=int(ckpt["gene_scalar_dim"]),
            use_3d_graph=True,
            use_esm_vecs=True,
            d_model=192,
            dropout=0.30,
        )
        net.load_state_dict(ckpt["state_dict"])
        net.to(device).eval()

        sm, ss = ckpt["sc_site_mean"], np.where(ckpt["sc_site_scale"] > 1e-8, ckpt["sc_site_scale"], 1.0)
        gm, gs = ckpt["sc_gene_mean"], np.where(ckpt["sc_gene_scale"] > 1e-8, ckpt["sc_gene_scale"], 1.0)

        Xs_g = np.clip((X_site_glof - sm) / ss, -6.0, 6.0).astype(np.float32)
        Xg_g = np.clip((X_gene_glof - gm) / gs, -6.0, 6.0).astype(np.float32)
        te_idx = np.where(folds_g == f)[0]
        ls_te, lp_te = score_signfold_net(net, Xs_g, Xg_g, vecs_glof, sidx_glof, sub_nodes, sub_edges, sub_mask, te_idx, device)
        nn_oof_ls[te_idx] = ls_te
        nn_oof_lp[te_idx] = lp_te

        Xs_ge = np.clip((X_site_gera - sm) / ss, -6.0, 6.0).astype(np.float32)
        Xg_ge = np.clip((X_gene_gera - gm) / gs, -6.0, 6.0).astype(np.float32)
        ls_ge, lp_ge = score_signfold_net(net, Xs_ge, Xg_ge, vecs_gera, sidx_gera, sub_nodes, sub_edges, sub_mask, np.arange(len(gera)), device)
        nn_gera_ls += ls_ge / 5.0
        nn_gera_lp += lp_ge / 5.0

        Xs_dm = np.clip((X_site_dms - sm) / ss, -6.0, 6.0).astype(np.float32)
        Xg_dm = np.clip((X_gene_dms - gm) / gs, -6.0, 6.0).astype(np.float32)
        ls_dm, lp_dm = score_signfold_net(net, Xs_dm, Xg_dm, vecs_dms, sidx_dms, sub_nodes, sub_edges, sub_mask, np.arange(len(dms)), device)
        for dg in dms["gene_symbol"].unique():
            mdg = (dms["gene_symbol"] == dg).to_numpy()
            if dg in dms_g2f:
                if dms_g2f[dg] == f:
                    nn_dms_ls[mdg] = ls_dm[mdg]
                    nn_dms_lp[mdg] = lp_dm[mdg]
            else:
                nn_dms_ls[mdg] += ls_dm[mdg] / 5.0
                nn_dms_lp[mdg] += lp_dm[mdg] / 5.0

    print("scored 5-fold SignFoldNet 3D models cleanly.", flush=True)

    # 2. load step-05 gbdt, pairwise, and 2,581-d gene-prior oofs + ablation table
    gbdt_oof_gene = pd.read_parquet(OUT_DIR / "gbdt_oof_gene.parquet")
    gbdt_oof_fam = pd.read_parquet(OUT_DIR / "gbdt_oof_family.parquet")
    gbdt_gera = pd.read_parquet(OUT_DIR / "gbdt_preds_gera.parquet")
    gbdt_dms = pd.read_parquet(OUT_DIR / "gbdt_preds_dms.parquet")
    prev_rep = json.loads((OUT_DIR / "06_signfold_final_report.json").read_text())
    ablation_table = prev_rep.get("ablation_table", [])

    y_all = glof["y"].to_numpy(dtype=np.int32)
    m_path = y_all != 0
    y_path = (y_all != 0).astype(int)
    y_dir = (y_all == 2).astype(int)
    y_dir_p = y_dir[m_path]
    genes = glof["GENE_SYMBOL"].to_numpy()
    g_p = genes[m_path]

    # 3. strict non-negative convex bayes calibration on fold_gene (zero sign-flips, zero dilution!)
    eps = 1e-5
    raw_g = [
        nn_oof_ls,
        logit(np.clip(gbdt_oof_gene["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
        logit(np.clip(gbdt_oof_gene["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
        gbdt_oof_gene["pair_cond_logit"].to_numpy(dtype=np.float64),
        gbdt_oof_gene["pair_cb_rank"].to_numpy(dtype=np.float64),
        glof["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
        logit(np.clip(gbdt_oof_gene["gbdt_gene_prior"].to_numpy(), eps, 1 - eps)),
    ]
    l_gb_p_g = logit(np.clip(gbdt_oof_gene["gbdt_path"].to_numpy(), eps, 1 - eps))

    raw_ge = [
        nn_gera_ls,
        logit(np.clip(gbdt_gera["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
        logit(np.clip(gbdt_gera["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
        gbdt_gera["pair_cond_logit"].to_numpy(dtype=np.float64),
        gbdt_gera["pair_cb_rank"].to_numpy(dtype=np.float64),
        gera["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
        logit(np.clip(gbdt_gera["gbdt_gene_prior"].to_numpy(), eps, 1 - eps)),
    ]
    l_gb_p_ge = logit(np.clip(gbdt_gera["gbdt_path"].to_numpy(), eps, 1 - eps))

    raw_dm = [
        nn_dms_ls,
        logit(np.clip(gbdt_dms["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
        logit(np.clip(gbdt_dms["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
        gbdt_dms["pair_cond_logit"].to_numpy(dtype=np.float64),
        gbdt_dms["pair_cb_rank"].to_numpy(dtype=np.float64),
        dms["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
    ]
    l_gb_p_dm = logit(np.clip(gbdt_dms["gbdt_path"].to_numpy(), eps, 1 - eps))

    hyb_wg = np.zeros(len(glof), dtype=np.float64)
    hyb_site = np.zeros(len(glof), dtype=np.float64)
    hyb_full = np.zeros(len(glof), dtype=np.float64)
    hyb_path = np.zeros(len(glof), dtype=np.float64)

    ge_wg = np.zeros(len(gera), dtype=np.float64)
    ge_site = np.zeros(len(gera), dtype=np.float64)
    ge_full = np.zeros(len(gera), dtype=np.float64)
    ge_path = np.zeros(len(gera), dtype=np.float64)

    dm_wg = np.zeros(len(dms), dtype=np.float64)
    dm_site = np.zeros(len(dms), dtype=np.float64)
    dm_path = np.zeros(len(dms), dtype=np.float64)

    params_list = []
    for f in range(5):
        tr = folds_g != f
        te = folds_g == f
        tr_d = tr & m_path

        mus = [float(np.nanmean(c[tr_d])) for c in raw_g]
        sds = [max(float(np.nanstd(c[tr_d])), 1e-6) for c in raw_g]
        Z = np.column_stack([(c - m) / s for c, m, s in zip(raw_g, mus, sds)])

        # 1. pure within-gene specialist (zero gene features!)
        w_wg = fit_nonneg_within_gene_rank(Z[tr_d, :6], y_dir[tr_d], genes[tr_d], l2=0.15)
        s_wg = Z[:, :6] @ w_wg
        aw, bw = fit_nonneg_logistic(s_wg[tr_d, None], y_dir[tr_d], l2=1e-2)
        hyb_wg[te] = expit(aw[0] * s_wg[te] + bw)

        # 2. gene-invariant site hybrid (zero gene features!)
        w_site, b_site = fit_nonneg_logistic(Z[tr_d, :6], y_dir[tr_d], l2=0.10)
        l_site = Z[:, :6] @ w_site + b_site
        hyb_site[te] = expit(l_site[te])

        # 3. clean 2-term factorized bayes posterior: site mechanism likelihood + isolated unseen-gene prior
        X_bayes = np.column_stack([l_site, Z[:, 6]])
        w_full, b_full = fit_nonneg_logistic(X_bayes[tr_d], y_dir[tr_d], l2=0.05)
        hyb_full[te] = expit(X_bayes[te] @ w_full + b_full)

        # 4. pathogenicity non-negative blend (SignFold-3D + GBDT)
        Xp = np.column_stack([nn_oof_lp, l_gb_p_g])
        w_p, b_p = fit_nonneg_logistic(Xp[tr], y_path[tr], l2=0.01)
        hyb_path[te] = expit(Xp[te] @ w_p + b_p)

        params_list.append({
            "mus": mus, "sds": sds,
            "w_wg": w_wg.tolist(), "aw": float(aw[0]), "bw": float(bw),
            "w_site": w_site.tolist(), "b_site": float(b_site),
            "w_full": w_full.tolist(), "b_full": float(b_full),
            "w_path": w_p.tolist(), "b_path": float(b_p),
        })

        # apply exact same fold parameters to external gera & dms
        Zg = np.column_stack([(c - m) / s for c, m, s in zip(raw_ge, mus, sds)])
        sw_g = Zg[:, :6] @ w_wg
        ls_g = Zg[:, :6] @ w_site + b_site
        ge_wg += expit(aw[0] * sw_g + bw) / 5.0
        ge_site += expit(ls_g) / 5.0
        ge_full += expit(np.column_stack([ls_g, Zg[:, 6]]) @ w_full + b_full) / 5.0
        ge_path += expit(np.column_stack([nn_gera_lp, l_gb_p_ge]) @ w_p + b_p) / 5.0

        Zd = np.column_stack([(c - m) / s for c, m, s in zip(raw_dm, mus[:6], sds[:6])])
        sw_d = Zd @ w_wg
        ls_d = Zd @ w_site + b_site
        dm_wg += expit(aw[0] * sw_d + bw) / 5.0
        dm_site += expit(ls_d) / 5.0
        dm_path += expit(np.column_stack([nn_dms_lp, l_gb_p_dm]) @ w_p + b_p) / 5.0

    # 4. exact same strict non-negative convex calibration on paralog/family-disjoint CV
    folds_f = glof["fold_family"].to_numpy(dtype=np.int32)
    raw_f = [
        logit(np.clip(gbdt_oof_fam["gbdt_site_lgb"].to_numpy(), eps, 1 - eps)),
        logit(np.clip(gbdt_oof_fam["gbdt_site_cat"].to_numpy(), eps, 1 - eps)),
        gbdt_oof_fam["pair_cond_logit"].to_numpy(dtype=np.float64),
        gbdt_oof_fam["pair_cb_rank"].to_numpy(dtype=np.float64),
        glof["biophys_struct_gof_index_zs"].to_numpy(dtype=np.float64),
        logit(np.clip(gbdt_oof_fam["gbdt_gene_prior"].to_numpy(), eps, 1 - eps)),
    ]
    fam_wg = np.zeros(len(glof), dtype=np.float64)
    fam_site = np.zeros(len(glof), dtype=np.float64)
    fam_full = np.zeros(len(glof), dtype=np.float64)
    fam_path = gbdt_oof_fam["gbdt_path"].to_numpy(dtype=np.float64)

    for f in range(5):
        tr_d = (folds_f != f) & m_path
        te = folds_f == f
        mus_f = [float(np.nanmean(c[tr_d])) for c in raw_f]
        sds_f = [max(float(np.nanstd(c[tr_d])), 1e-6) for c in raw_f]
        Zf = np.column_stack([(c - m) / s for c, m, s in zip(raw_f, mus_f, sds_f)])

        ww_f = fit_nonneg_within_gene_rank(Zf[tr_d, :5], y_dir[tr_d], genes[tr_d], l2=0.15)
        sw_f = Zf[:, :5] @ ww_f
        aw_f, bw_f = fit_nonneg_logistic(sw_f[tr_d, None], y_dir[tr_d], l2=1e-2)
        fam_wg[te] = expit(aw_f[0] * sw_f[te] + bw_f)

        ws_f, bs_f = fit_nonneg_logistic(Zf[tr_d, :5], y_dir[tr_d], l2=0.10)
        ls_f = Zf[:, :5] @ ws_f + bs_f
        fam_site[te] = expit(ls_f[te])

        Xbf = np.column_stack([ls_f, Zf[:, 5]])
        wf_f, bf_f = fit_nonneg_logistic(Xbf[tr_d], y_dir[tr_d], l2=0.05)
        fam_full[te] = expit(Xbf[te] @ wf_f + bf_f)

    # 5. headline benchmark summary
    print("\n=== [HEADLINE RESULTS V2.1 FINAL] STRICT UNSEEN-GENE & WITHIN-GENE BENCHMARK ===", flush=True)
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    m_gu = ~gera["in_glof_gene"].to_numpy()
    m_gnov = ~gera["in_glof_variant"].to_numpy()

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
        "SignFold_GenePrior_2581d": summarize("SignFold GenePrior (2581-d)", hyb_path, gbdt_oof_gene["gbdt_gene_prior"].to_numpy(), gbdt_gera["gbdt_gene_prior"].to_numpy()),
        "SignFold3D_Graph_Site": summarize("SignFold-3D Graph (Site)", expit(nn_oof_lp), expit(nn_oof_ls), expit(nn_gera_ls)),
        "SignFold_GBDT_Site": summarize("SignFold-GBDT Site", gbdt_oof_gene["gbdt_path"].to_numpy(), gbdt_oof_gene["gbdt_site_ens"].to_numpy(), gbdt_gera["gbdt_site_ens"].to_numpy()),
        "SignFold_WithinGene_Spec": summarize("SignFold Within-Gene Specialist", hyb_path, hyb_wg, ge_wg),
        "SignFold_Hybrid_Site": summarize("SignFold Hybrid Site (unconf)", hyb_path, hyb_site, ge_site),
        "SignFold_Hybrid_FullBayes": summarize("SignFold Hybrid Full (Bayes)", hyb_path, hyb_full, ge_full),
    }

    print("\n=== [TIER 2] PARALOG/FAMILY-DISJOINT 5-FOLD CV ===", flush=True)
    fwg_w = evaluate_within_gene_bidirectional(y_dir_p, fam_wg[m_path], g_p)
    fwg_s = evaluate_within_gene_bidirectional(y_dir_p, fam_site[m_path], g_p)
    fwg_f = evaluate_within_gene_bidirectional(y_dir_p, fam_full[m_path], g_p)
    fam_f_aucs = [safe_auc(y_dir[(folds_f == ff) & m_path], fam_full[(folds_f == ff) & m_path]) for ff in range(5)]
    family_summary = {
        "path_auroc": round(safe_auc(y_path, fam_path), 4),
        "wg_spec_dir_auroc": round(safe_auc(y_dir_p, fam_wg[m_path]), 4),
        "wg_spec_wg_mean_auroc": fwg_w["mean_per_gene_auroc"],
        "wg_spec_wg_ge5_auroc": fwg_w["ge5_mean_per_gene_auroc"],
        "site_dir_auroc": round(safe_auc(y_dir_p, fam_site[m_path]), 4),
        "site_wg_mean_auroc": fwg_s["mean_per_gene_auroc"],
        "site_wg_ge5_auroc": fwg_s["ge5_mean_per_gene_auroc"],
        "full_dir_auroc": round(safe_auc(y_dir_p, fam_full[m_path]), 4),
        "full_dir_fold_mean": round(float(np.mean(fam_f_aucs)), 4),
        "full_dir_fold_std": round(float(np.std(fam_f_aucs)), 4),
        "full_wg_mean_auroc": fwg_f["mean_per_gene_auroc"],
        "full_wg_ge5_auroc": fwg_f["ge5_mean_per_gene_auroc"],
        "jennie_repro_family_dir": round(safe_auc(y_dir_p, gbdt_oof_fam["jennie_ref_dir"].to_numpy()[m_path]), 4),
        "jennie_repro_family_path": round(safe_auc(y_path, gbdt_oof_fam["jennie_ref_path"].to_numpy()), 4),
    }
    print(json.dumps(family_summary, indent=2), flush=True)

    # paired significance tests
    sig_tests = {
        "SignFold_Full_vs_JENNIE_unseen_dir": paired_bootstrap_auc_diff(y_dir_p, hyb_full[m_path], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_path]),
        "SignFold_Full_vs_JENNIE_family_dir": paired_bootstrap_auc_diff(y_dir_p, fam_full[m_path], gbdt_oof_fam["jennie_ref_dir"].to_numpy()[m_path]),
        "SignFold_Path_vs_JENNIE_path": paired_bootstrap_auc_diff(y_path, hyb_path, gbdt_oof_gene["jennie_ref_path"].to_numpy()),
        "SignFold_Full_vs_AlphaMissense_Gera_unseen152": paired_bootstrap_auc_diff(y_ga[m_gu], ge_full[m_gu], gera["am_score"].to_numpy()[m_gu]),
        "SignFold_Full_vs_JENNIE_Gera_unseen152": paired_bootstrap_auc_diff(y_ga[m_gu], ge_full[m_gu], gbdt_gera["jennie_ref_dir"].to_numpy()[m_gu]),
    }
    print("\n=== [PAIRED BOOTSTRAP SIGNIFICANCE TESTS] ===", flush=True)
    for k, v in sig_tests.items():
        print(f"  {k:48s} | delta={v['delta']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}] p={v['p_value']:.4g}", flush=True)

    # tier 4: experimental wet-lab dms
    print("\n=== [TIER 4] ZERO-CLINICIAN-BIAS EXPERIMENTAL WET-LAB DMS VALIDATION ===", flush=True)
    dms_summary = {}
    dms_eval = dms.copy()
    dms_eval["sf_wg"] = dm_wg
    dms_eval["sf_site"] = dm_site
    dms_eval["sf_path"] = dm_path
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

    # tier 5: mondrian split conformal
    print("\n=== [TIER 5] MONDRIAN SPLIT CONFORMAL SELECTIVE PREDICTION AUDIT ===", flush=True)
    conformal_glof, conformal_gera, calibrators_export = {}, {}, {}
    for alpha in [0.05, 0.10, 0.15, 0.20]:
        in_lof_all = np.zeros(len(glof), dtype=bool)
        in_gof_all = np.zeros(len(glof), dtype=bool)
        for f in range(5):
            cal_m = (folds_g != f) & m_path
            te_m = (folds_g == f) & m_path
            cal = MondrianConformalCalibrator.fit(y_dir[cal_m], hyb_full[cal_m], alpha=alpha)
            il, ig, _ = cal.predict_sets(hyb_full[te_m])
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
        cal_full = MondrianConformalCalibrator.fit(y_dir_p, hyb_full[m_path], alpha=alpha)
        calibrators_export[f"alpha_{alpha:.2f}"] = cal_full.to_dict()
        conformal_gera[f"alpha_{alpha:.2f}"] = cal_full.evaluate(y_ga[m_gu], ge_full[m_gu])
        cg, ce = conformal_glof[f"alpha_{alpha:.2f}"], conformal_gera[f"alpha_{alpha:.2f}"]
        print(
            f"  alpha={alpha:.2f} (target>={1-alpha:.2f}) | "
            f"GLOF: cov(all={cg['empirical_coverage_all']:.3f}, LOF={cg['empirical_coverage_lof']:.3f}, GOF={cg['empirical_coverage_gof']:.3f}), "
            f"sel_acc={cg['selective_accuracy']:.3f}, called={cg['singleton_rate']*100:.1f}% | "
            f"Gera152: cov(all={ce['empirical_coverage_all']:.3f}, LOF={ce['empirical_coverage_lof']:.3f}, GOF={ce['empirical_coverage_gof']:.3f}), "
            f"sel_acc={ce['selective_accuracy']:.3f}, called={ce['singleton_rate']*100:.1f}%",
            flush=True,
        )

    # clinical bidirectional spotlight
    wg_det = evaluate_within_gene_bidirectional(y_dir_p, hyb_wg[m_path], g_p)
    bidir_spotlight = []
    for gname, g_auc in sorted(wg_det["per_gene"].items(), key=lambda kv: kv[1], reverse=True):
        mg = (genes == gname) & m_path
        ng, nl = int((y_dir[mg] == 1).sum()), int((y_dir[mg] == 0).sum())
        if ng >= 5 and nl >= 5:
            bidir_spotlight.append({
                "gene": gname, "n_gof": ng, "n_lof": nl,
                "signfold_wg_auroc": round(g_auc, 4),
                "signfold_site_auroc": round(safe_auc(y_dir[mg], hyb_site[mg]), 4),
                "struct_3d_zs_auroc": round(safe_auc(y_dir[mg], glof.loc[mg, "biophys_struct_gof_index_zs"].to_numpy()), 4),
                "thermompnn_neg_ddg_auroc": round(safe_auc(y_dir[mg], -glof.loc[mg, "ddg_pred"].to_numpy()), 4),
                "jennie_repro_auroc": round(safe_auc(y_dir[mg], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[mg]), 4),
            })

    # 6. export final clean production bundle (v2.1, ~36 mb total, zero slow rbf-svm!)
    def avg_key(k):
        return np.mean([p[k] for p in params_list], axis=0).tolist()

    fusion_avg = {
        "mus": avg_key("mus"), "sds": avg_key("sds"),
        "w_wg": avg_key("w_wg"), "aw": float(np.mean([p["aw"] for p in params_list])), "bw": float(np.mean([p["bw"] for p in params_list])),
        "w_site": avg_key("w_site"), "b_site": float(np.mean([p["b_site"] for p in params_list])),
        "w_full": avg_key("w_full"), "b_full": float(np.mean([p["b_full"] for p in params_list])),
        "w_path": avg_key("w_path"), "b_path": float(np.mean([p["b_path"] for p in params_list])),
    }
    print("\nlearned non-negative v2.1 fusion weights:", json.dumps({
        "w_wg (sf3d, lgb, cat, pair_lr, pair_cb, zs3d)": [round(x, 3) for x in fusion_avg["w_wg"]],
        "w_site (sf3d, lgb, cat, pair_lr, pair_cb, zs3d)": [round(x, 3) for x in fusion_avg["w_site"]],
        "w_full (site, gene_prior_2581d)": [round(x, 3) for x in fusion_avg["w_full"]],
        "w_path (sf3d, gbdt)": [round(x, 3) for x in fusion_avg["w_path"]],
    }, indent=2), flush=True)

    nn_ckpts = []
    for f in range(5):
        fn = f"signfold3d_fold{f}.pt"
        shutil.copy2(V1_EXPORT / fn, FINAL_EXPORT / fn)
        nn_ckpts.append(fn)
    shutil.copy2(V1_EXPORT / "signfold_gbdt_bundle.joblib", FINAL_EXPORT / "signfold_gbdt_bundle.joblib")

    manifest = {
        "version": "2.1",
        "site_cols": site_cols,
        "gene_cols": gene_cols,
        "nn_checkpoints": nn_ckpts,
        "gbdt_bundle": "signfold_gbdt_bundle.joblib",
        "fusion": fusion_avg,
        "conformal_calibrators": calibrators_export,
    }
    (FINAL_EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # save final oof dataframe + report json
    oof_out = glof[["row_idx", "VARIANTKEY", "GENE_SYMBOL", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "LABEL", "y", "is_bidir_gene", "fold_gene", "fold_family", "ddg_pred", "esm2_wt_llr", "mpnn_ctx_llr", "rsa", "plddt", "biophys_struct_gof_index_zs"]].copy()
    oof_out["signfold_path"] = hyb_path
    oof_out["signfold_wg"] = hyb_wg
    oof_out["signfold_site"] = hyb_site
    oof_out["signfold_full"] = hyb_full
    oof_out["signfold_gene_prior"] = gbdt_oof_gene["gbdt_gene_prior"].to_numpy()
    oof_out["jennie_repro_dir"] = gbdt_oof_gene["jennie_ref_dir"].to_numpy()
    oof_out.to_parquet(OUT_DIR / "signfold_v2_oof_glof.parquet", index=False)

    final_report = {
        "version": "2.1",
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

    # 7. LIVE END-TO-END PRODUCTION VERIFICATION ON 4 ICONIC BIDIRECTIONAL CLINICAL PAIRS (8 VARIANTS!)
    print("\n=== [LIVE END-TO-END VERIFICATION] FRESH PDB + THERMOMPNN + FULL-LENGTH ESM2 + SIGNFOLD V2.1 ===", flush=True)
    prots = pd.read_parquet(DATA / "proteins.parquet").set_index("uniprot_id")["sequence"].to_dict()
    predictor = SignFoldPredictor(artifact_dir=FINAL_EXPORT, thermompnn_dir="/content/ThermoMPNN", device=str(device))

    clinical_cases = [
        ("KCNJ11", "Q14654", "R50P", "GOF", "neonatal diabetes (sulfonylurea responsive)"),
        ("KCNJ11", "Q14654", "P254L", "LOF", "congenital hyperinsulinism"),
        ("CASR", "P41180", "C131W", "GOF", "autosomal dominant hypocalcemia (len 1078 aa)"),
        ("CASR", "P41180", "G509R", "LOF", "familial hypocalciuric hypercalcemia (len 1078 aa)"),
        ("GCK", "P35557", "E442K", "GOF", "hyperinsulinemic hypoglycemia (allosteric activator)"),
        ("GCK", "P35557", "F260S", "LOF", "mody2 diabetes (destabilized core)"),
        ("ABCC8", "Q09428", "R1379L", "GOF", "neonatal diabetes (pos 1379 >1022 aa truncation!)"),
        ("ABCC8", "Q09428", "R1214W", "LOF", "congenital hyperinsulinism (pos 1214 >1022 aa truncation!)"),
    ]

    live_results = []
    for gene, uid, var, truth, clinical_note in clinical_cases:
        pdb_p = DATA / "af2_pdb" / f"AF-{uid}-F1-model_v6.pdb"
        html_p = LIVE_DIR / f"{gene}_{var}_{truth.lower()}.html"
        res = predictor.predict_variant(
            variant=var,
            gene=gene,
            uniprot_id=uid,
            pdb_path=pdb_p,
            sequence=prots[uid],
            alpha=0.10,
            html_out=html_p,
        )
        res["ground_truth"] = truth
        res["clinical_note"] = clinical_note
        res["html_file"] = html_p.name
        live_results.append(res)
        print(
            f"  {gene:7s} {var:7s} (truth={truth}) | P(path)={res['p_pathogenic']:.3f} | "
            f"P(GOF|WG)={res['p_gof_within_gene']:.3f} | P(GOF|Site)={res['p_gof_site']:.3f} | "
            f"P(GOF|Full)={res['p_gof_full']:.3f} | Call={res['conformal_call']:15s} | "
            f"ddG={res['biophysics']['ddg_pred']:+.2f}, mpnn={res['biophysics']['mpnn_ctx_llr']:+.2f}",
            flush=True,
        )

    # verify every bidirectional pair ranks the true GOF strictly above the true LOF!
    pairs_ok = 0
    for i in range(0, len(live_results), 2):
        gof_r, lof_r = live_results[i], live_results[i + 1]
        ok_wg = gof_r["p_gof_within_gene"] > lof_r["p_gof_within_gene"]
        ok_full = gof_r["p_gof_full"] > lof_r["p_gof_full"]
        pairs_ok += int(ok_wg and ok_full)
        print(f"  PAIR CHECK {gof_r['gene']:7s}: GOF({gof_r['variant']})={gof_r['p_gof_within_gene']:.3f} > LOF({lof_r['variant']})={lof_r['p_gof_within_gene']:.3f} -> {'PASS' if ok_wg and ok_full else 'FAIL'}", flush=True)

    (OUT_DIR / "live_clinical_verification.json").write_text(json.dumps({
        "pairs_passed": pairs_ok,
        "pairs_total": len(clinical_cases) // 2,
        "cases": live_results,
    }, indent=2))
    print(f"\nALL DONE! {pairs_ok}/{len(clinical_cases)//2} bidirectional pairs passed live end-to-end verification.", flush=True)


if __name__ == "__main__":
    main()
