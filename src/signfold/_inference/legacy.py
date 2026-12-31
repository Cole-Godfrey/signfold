"""compatibility with archived v1 and v2 checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.special import expit, logit

from signfold._inference.backends import FeatureExtractor, normalized_structure
from signfold.biophysics import (
    AA_TO_IDX,
    compute_aa_substitution_features,
    within_protein_normalize,
)
from signfold.graph_features import (
    K_NEIGHBORS,
    assemble_protein_node_matrix,
    extract_knn_subgraph,
)
from signfold.report import build_biophysical_rationale

if TYPE_CHECKING:
    from signfold.predictor import SignFoldPredictor


def predict_from_features(
    predictor: SignFoldPredictor,
    site_feat_dict: dict[str, float],
    gene_feat_dict: dict[str, float],
    h_wt_site: np.ndarray,
    dh_site: np.ndarray,
    dh_3d: np.ndarray,
    h_prot_mean: np.ndarray,
    nbr_nodes: np.ndarray,
    nbr_edges: np.ndarray,
    nbr_mask: np.ndarray,
    ref_aa: str,
    pos: int,
    alt_aa: str,
    gene: str = "",
    uniprot_id: str = "",
    alpha: float = 0.10,
    h_prot_std: np.ndarray | None = None,
) -> dict[str, Any]:
    """score a precomputed packet using the original ensemble for its version."""
    x_site_raw = np.array([[float(site_feat_dict.get(c, 0.0)) for c in predictor.site_cols]], dtype=np.float32)
    x_gene_raw = np.array([[float(gene_feat_dict.get(c, 0.0)) for c in predictor.gene_cols]], dtype=np.float32)
    x_site_raw = np.nan_to_num(x_site_raw, nan=0.0, posinf=0.0, neginf=0.0)
    x_gene_raw = np.nan_to_num(x_gene_raw, nan=0.0, posinf=0.0, neginf=0.0)

    hp = np.asarray(h_prot_mean, dtype=np.float32).reshape(1, -1)
    hs = np.asarray(h_prot_std, dtype=np.float32).reshape(1, -1) if h_prot_std is not None else np.zeros_like(hp)
    # protein-centered site embedding eliminates global protein-family shortcuts
    hw = np.asarray(h_wt_site, dtype=np.float32).reshape(1, -1) - hp
    dh = np.asarray(dh_site, dtype=np.float32).reshape(1, -1)
    d3 = np.asarray(dh_3d, dtype=np.float32).reshape(1, -1)

    # 1. gbdt, pairwise within-gene rankers, and gene prior
    eps = 1e-5
    if predictor.version == "2.1":
        # v2.1: full SignFoldNet 3d k-nn transformer + 2,581-d full-spectrum gene prior + strict non-negative convex bayes fusion
        if predictor.gbdt.get("portable"):
            xs_gb = np.concatenate(
                [
                    x_site_raw,
                    hw @ predictor.gbdt["svd_wt_comp"].T,
                    dh @ predictor.gbdt["svd_dh_comp"].T,
                    d3 @ predictor.gbdt["svd_3d_comp"].T,
                ],
                axis=1,
            ).astype(np.float32)

            p_path_gb = predictor.gbdt["clf_path_forest"].predict_proba_row(xs_gb)
            p_sl = predictor.gbdt["clf_site_lgb_forest"].predict_proba_row(xs_gb)
            l_path_gb = float(logit(np.clip(p_path_gb, eps, 1 - eps)))
            l_sl = float(logit(np.clip(p_sl, eps, 1 - eps)))
            l_sc = float(
                logit(
                    np.clip(predictor.gbdt["clf_site_cat"].predict_proba(xs_gb, thread_count=1)[0, 1], eps, 1 - eps)
                )
            )

            ps = np.where(predictor.gbdt["sc_pair_scale"] > 1e-8, predictor.gbdt["sc_pair_scale"], 1.0)
            xs_pair_s = np.clip((xs_gb - predictor.gbdt["sc_pair_mean"]) / ps, -6.0, 6.0).astype(np.float32)
            s_pr = float((xs_pair_s @ predictor.gbdt["lr_pair_w"])[0])
            s_cb = float(predictor.gbdt["cb_rank"].predict(xs_gb, thread_count=1)[0])
            s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

            gs_scale = np.where(predictor.gbdt["sc_gp_scale"] > 1e-8, predictor.gbdt["sc_gp_scale"], 1.0)
            xg_s = np.clip((x_gene_raw - predictor.gbdt["sc_gp_mean"]) / gs_scale, -5.0, 5.0).astype(np.float32)
            hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
            hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
            z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
            g_cb = np.concatenate(
                [xg_s, np.concatenate([hp_n, hs_n], axis=1) @ predictor.gbdt["svd_gp_comp"].T], axis=1
            )
            p1 = float(expit((z_gp @ predictor.gbdt["lr_gp_strong_w"])[0] + predictor.gbdt["lr_gp_strong_b"][0]))
            p2 = float(expit((z_gp @ predictor.gbdt["lr_gp_med_w"])[0] + predictor.gbdt["lr_gp_med_b"][0]))
            p3 = float(predictor.gbdt["cat_gp"].predict_proba(g_cb, thread_count=1)[0, 1])
        else:
            xs_gb = np.concatenate(
                [
                    x_site_raw,
                    predictor.gbdt["svd_wt"].transform(hw),
                    predictor.gbdt["svd_dh"].transform(dh),
                    predictor.gbdt["svd_3d"].transform(d3),
                ],
                axis=1,
            ).astype(np.float32)

            l_path_gb = float(logit(np.clip(predictor.gbdt["clf_path"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
            l_sl = float(logit(np.clip(predictor.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
            l_sc = float(logit(np.clip(predictor.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))

            xs_pair_s = np.clip(predictor.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
            s_pr = float((xs_pair_s @ predictor.gbdt["lr_pair_w"])[0])
            s_cb = float(predictor.gbdt["cb_rank"].predict(xs_gb)[0])
            s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

            xg_s = np.clip(predictor.gbdt["sc_gp"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
            hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
            hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
            z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
            g_cb = np.concatenate(
                [xg_s, predictor.gbdt["svd_gp"].transform(np.concatenate([hp_n, hs_n], axis=1))], axis=1
            )
            p1 = float(predictor.gbdt["lr_gp_strong"].predict_proba(z_gp)[0, 1])
            p2 = float(predictor.gbdt["lr_gp_med"].predict_proba(z_gp)[0, 1])
            p3 = float(predictor.gbdt["cat_gp"].predict_proba(g_cb)[0, 1])
        l_gp = (
            0.40 * float(logit(np.clip(p1, eps, 1 - eps)))
            + 0.35 * float(logit(np.clip(p2, eps, 1 - eps)))
            + 0.25 * float(logit(np.clip(p3, eps, 1 - eps)))
        )
        p_gof_gene_prior = float(expit(l_gp))

        # 5-fold SignFoldNet 3d microenvironment neural ensemble
        t_hw = torch.from_numpy(hw).to(predictor.device)
        t_dh = torch.from_numpy(dh).to(predictor.device)
        t_d3 = torch.from_numpy(d3).to(predictor.device)
        t_hp = torch.from_numpy(hp).to(predictor.device)
        t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(predictor.device)
        t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(predictor.device)
        t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(predictor.device)
        t_mp = t_nd[:, 0, :128]

        ls_nn_list, lp_nn_list = [], []
        with torch.inference_mode():
            for rec in predictor.nn_models:
                sm, ss, gm, gs = (
                    rec["sc_site_mean"],
                    rec["sc_site_scale"],
                    rec["sc_gene_mean"],
                    rec["sc_gene_scale"],
                )
                xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                xg_n = np.clip((x_gene_raw - gm) / np.where(gs > 1e-8, gs, 1.0), -6.0, 6.0).astype(np.float32)
                out = rec["net"](
                    {
                        "site_scalars": torch.from_numpy(xs_n).to(predictor.device),
                        "gene_scalars": torch.from_numpy(xg_n).to(predictor.device),
                        "h_wt_site": t_hw,
                        "dh_site": t_dh,
                        "dh_3d": t_d3,
                        "h_prot_mean": t_hp,
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                        "mpnn_site": t_mp,
                    }
                )
                ls_nn_list.append(float(out["logit_site"].item()))
                lp_nn_list.append(float(out["logit_path"].item()))

        l_nn_s = float(np.mean(ls_nn_list))
        l_nn_p = float(np.mean(lp_nn_list))

        # strict non-negative convex hybrid fusion (zero negative sign-flips)
        raw_vec = np.array([l_nn_s, l_sl, l_sc, s_pr, s_cb, s_zs, l_gp], dtype=np.float64)
        mus = np.asarray(predictor.fusion["mus"], dtype=np.float64)
        sds = np.asarray(predictor.fusion["sds"], dtype=np.float64)
        z_vec = (raw_vec - mus) / np.maximum(sds, 1e-6)

        w_wg = np.asarray(predictor.fusion["w_wg"], dtype=np.float64)
        w_site = np.asarray(predictor.fusion["w_site"], dtype=np.float64)
        w_full = np.asarray(predictor.fusion["w_full"], dtype=np.float64)
        w_path = np.asarray(predictor.fusion["w_path"], dtype=np.float64)

        s_wg = float(z_vec[:6] @ w_wg)
        p_gof_wg = float(expit(float(predictor.fusion["aw"]) * s_wg + float(predictor.fusion["bw"])))
        l_site = float(z_vec[:6] @ w_site + float(predictor.fusion["b_site"]))
        p_gof_site = float(expit(l_site))
        p_gof_full = float(expit(float(np.array([l_site, z_vec[6]]) @ w_full + float(predictor.fusion["b_full"]))))
        p_path = float(expit(float(np.array([l_nn_p, l_path_gb]) @ w_path + float(predictor.fusion["b_path"]))))
    elif predictor.version.startswith("2"):
        xs_gb = np.concatenate(
            [
                x_site_raw,
                predictor.gbdt["svd_hc"].transform(hw),
                predictor.gbdt["svd_dh"].transform(dh),
                predictor.gbdt["svd_3d"].transform(d3),
            ],
            axis=1,
        ).astype(np.float32)

        p_path_gb = float(predictor.gbdt["clf_path"].predict_proba(xs_gb)[0, 1])
        l_path_gb = float(logit(np.clip(p_path_gb, eps, 1 - eps)))
        l_sl = float(logit(np.clip(predictor.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))
        l_sc = float(logit(np.clip(predictor.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1], eps, 1 - eps)))

        xs_pair_s = np.clip(predictor.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
        s_pr = float((xs_pair_s @ predictor.gbdt["lr_pair_w"])[0])
        s_cb = float(predictor.gbdt["cb_rank"].predict(xs_gb)[0])
        s_zs = float(site_feat_dict.get("biophys_struct_gof_index_zs", 0.0))

        # upgraded v2 multi-scale unseen-gene prior (rbf-svc + l2-logistic + svd-catboost)
        gp = predictor.gbdt["gp_v2"]
        xg_s = np.clip(gp["sc_g"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
        hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
        hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
        z_gp = np.concatenate([xg_s * 0.22, hp_n, hs_n * 0.55], axis=1)
        g_cb = np.concatenate([xg_s, gp["svd_g"].transform(hp_n)], axis=1)
        p_svm = float(gp["svm_rbf"].predict_proba(z_gp)[0, 1])
        p_lr = float(gp["lr_l2"].predict_proba(z_gp)[0, 1])
        p_cb = float(gp["cb_g"].predict_proba(g_cb)[0, 1])
        l_gp = (
            0.40 * float(logit(np.clip(p_svm, eps, 1 - eps)))
            + 0.35 * float(logit(np.clip(p_lr, eps, 1 - eps)))
            + 0.25 * float(logit(np.clip(p_cb, eps, 1 - eps)))
        )
        p_gof_gene_prior = float(expit(l_gp))

        # 2. compact signfold-3d v2 5-fold ensemble with per-fold platt calibration
        t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(predictor.device)
        t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(predictor.device)
        t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(predictor.device)
        ls_nn_cal, lp_nn_cal = [], []
        with torch.inference_mode():
            for rec in predictor.nn_models:
                sm, ss = rec["sc_site_mean"], rec["sc_site_scale"]
                xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                pk = rec["svd_pack"]
                esm_raw = np.concatenate(
                    [
                        pk["svd_hc"].transform(hw),
                        pk["svd_dh"].transform(dh),
                        pk["svd_3d"].transform(d3),
                    ],
                    axis=1,
                ).astype(np.float32)
                esm_n = np.clip(pk["sc_esm"].transform(esm_raw), -6.0, 6.0).astype(np.float32)
                out = rec["net"](
                    {
                        "site_scalars": torch.from_numpy(xs_n).to(predictor.device),
                        "esm_svd": torch.from_numpy(esm_n).to(predictor.device),
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                    }
                )
                ws, bs = rec["platt_site"]
                wp, bp = rec["platt_path"]
                ls_nn_cal.append(float(ws * out["logit_site"].item() + bs))
                lp_nn_cal.append(float(wp * out["logit_path"].item() + bp))

        l_nn_s = float(np.mean(ls_nn_cal))
        l_nn_p = float(np.mean(lp_nn_cal))

        # 3. strict non-negative convex hybrid fusion (zero sign-flips)
        raw_vec = np.array([l_nn_s, l_sl, l_sc, s_pr, s_cb, s_zs, l_gp], dtype=np.float64)
        mus = np.asarray(predictor.fusion["mus"], dtype=np.float64)
        sds = np.asarray(predictor.fusion["sds"], dtype=np.float64)
        z_vec = (raw_vec - mus) / np.maximum(sds, 1e-6)

        w_wg = np.asarray(predictor.fusion["w_wg"], dtype=np.float64)
        w_site = np.asarray(predictor.fusion["w_site"], dtype=np.float64)
        w_full = np.asarray(predictor.fusion["w_full"], dtype=np.float64)
        w_path = np.asarray(predictor.fusion["w_path"], dtype=np.float64)

        s_wg = float(z_vec[:6] @ w_wg)
        p_gof_wg = float(expit(float(predictor.fusion["aw"]) * s_wg + float(predictor.fusion["bw"])))
        l_site = float(z_vec[:6] @ w_site + float(predictor.fusion["b_site"]))
        p_gof_site = float(expit(l_site))
        p_gof_full = float(
            expit(float(np.array([l_site, s_wg, z_vec[6]]) @ w_full + float(predictor.fusion["b_full"])))
        )
        p_path = float(expit(float(np.array([l_nn_p, l_path_gb]) @ w_path + float(predictor.fusion["b_path"]))))
    else:
        xs_gb = np.concatenate(
            [
                x_site_raw,
                predictor.gbdt["svd_wt"].transform(hw),
                predictor.gbdt["svd_dh"].transform(dh),
                predictor.gbdt["svd_3d"].transform(d3),
            ],
            axis=1,
        ).astype(np.float32)

        p_path_gb = float(predictor.gbdt["clf_path"].predict_proba(xs_gb)[0, 1])
        p_sl = float(predictor.gbdt["clf_site_lgb"].predict_proba(xs_gb)[0, 1])
        p_sc = float(predictor.gbdt["clf_site_cat"].predict_proba(xs_gb)[0, 1])
        l_sl = float(logit(np.clip(p_sl, eps, 1 - eps)))
        l_sc = float(logit(np.clip(p_sc, eps, 1 - eps)))

        xs_pair_s = np.clip(predictor.gbdt["sc_pair"].transform(xs_gb), -6.0, 6.0).astype(np.float32)
        s_pr = float((xs_pair_s @ predictor.gbdt["lr_pair_w"])[0])
        s_cb = float(predictor.gbdt["cb_rank"].predict(xs_gb)[0])
        s_zs = float(site_feat_dict.get("biophys_gof_index_zs", 0.0))
        pn = predictor.gbdt["pair_norm"]
        z_pr = (s_pr - pn["mu_pr"]) / pn["sd_pr"]
        z_cb = (s_cb - pn["mu_cb"]) / pn["sd_cb"]
        z_zs = (s_zs - pn["mu_zs"]) / pn["sd_zs"]

        p_pw = float(predictor.gbdt["cal_pw"].predict_proba(np.array([[z_pr, z_cb, z_zs]]))[0, 1])
        p_se = float(predictor.gbdt["cal_se"].predict_proba(np.array([[l_sl, l_sc, z_pr, z_cb, z_zs]]))[0, 1])
        l_pw_gb = float(logit(np.clip(p_pw, eps, 1 - eps)))
        l_site_gb = float(logit(np.clip(p_se, eps, 1 - eps)))

        xg_s = np.clip(predictor.gbdt["sc_gp"].transform(x_gene_raw), -5.0, 5.0).astype(np.float32)
        hp_n = hp / np.maximum(np.linalg.norm(hp, axis=1, keepdims=True), 1e-6)
        hs_n = hs / np.maximum(np.linalg.norm(hs, axis=1, keepdims=True), 1e-6)
        z_gp = np.concatenate([xg_s * 0.25, hp_n, hs_n], axis=1)
        g_cb = np.concatenate(
            [xg_s, predictor.gbdt["svd_gp"].transform(np.concatenate([hp_n, hs_n], axis=1))], axis=1
        )
        p1 = float(predictor.gbdt["lr_gp_strong"].predict_proba(z_gp)[0, 1])
        p2 = float(predictor.gbdt["lr_gp_med"].predict_proba(z_gp)[0, 1])
        p3 = float(predictor.gbdt["cat_gp"].predict_proba(g_cb)[0, 1])
        l_gene_gb = (
            0.40 * float(logit(np.clip(p1, eps, 1 - eps)))
            + 0.35 * float(logit(np.clip(p2, eps, 1 - eps)))
            + 0.25 * float(logit(np.clip(p3, eps, 1 - eps)))
        )

        p_path_nn_list, l_site_nn_list, l_gene_nn_list = [], [], []
        t_hw = torch.from_numpy(hw).to(predictor.device)
        t_dh = torch.from_numpy(dh).to(predictor.device)
        t_d3 = torch.from_numpy(d3).to(predictor.device)
        t_hp = torch.from_numpy(hp).to(predictor.device)
        t_nd = torch.from_numpy(np.asarray(nbr_nodes, dtype=np.float32)[None, ...]).to(predictor.device)
        t_ed = torch.from_numpy(np.asarray(nbr_edges, dtype=np.float32)[None, ...]).to(predictor.device)
        t_mk = torch.from_numpy(np.asarray(nbr_mask, dtype=bool)[None, ...]).to(predictor.device)
        t_mp = t_nd[:, 0, :128]

        with torch.inference_mode():
            for rec in predictor.nn_models:
                sm, ss, gm, gs = (
                    rec["sc_site_mean"],
                    rec["sc_site_scale"],
                    rec["sc_gene_mean"],
                    rec["sc_gene_scale"],
                )
                xs_n = np.clip((x_site_raw - sm) / np.where(ss > 1e-8, ss, 1.0), -6.0, 6.0).astype(np.float32)
                xg_n = np.clip((x_gene_raw - gm) / np.where(gs > 1e-8, gs, 1.0), -6.0, 6.0).astype(np.float32)
                out = rec["net"](
                    {
                        "site_scalars": torch.from_numpy(xs_n).to(predictor.device),
                        "gene_scalars": torch.from_numpy(xg_n).to(predictor.device),
                        "h_wt_site": t_hw,
                        "dh_site": t_dh,
                        "dh_3d": t_d3,
                        "h_prot_mean": t_hp,
                        "nbr_nodes": t_nd,
                        "nbr_edges": t_ed,
                        "nbr_mask": t_mk,
                        "mpnn_site": t_mp,
                    }
                )
                p_path_nn_list.append(float(torch.sigmoid(out["logit_path"]).item()))
                l_site_nn_list.append(float(out["logit_site"].item()))
                l_gene_nn_list.append(float(out["logit_gene"].item()))

        p_path_nn = float(np.mean(p_path_nn_list))
        l_site_nn = float(np.mean(l_site_nn_list))
        l_gene_nn = float(np.mean(l_gene_nn_list))

        wc, wi = predictor.fusion["wg_coef"], predictor.fusion["wg_intercept"]
        sc, si = predictor.fusion["site_coef"], predictor.fusion["site_intercept"]
        fc, fi = predictor.fusion["full_coef"], predictor.fusion["full_intercept"]

        p_path = float(
            expit(0.5 * logit(np.clip(p_path_nn, eps, 1 - eps)) + 0.5 * logit(np.clip(p_path_gb, eps, 1 - eps)))
        )
        p_gof_wg = float(expit(wc[0] * l_site_nn + wc[1] * l_pw_gb + wi))
        p_gof_site = float(expit(sc[0] * l_site_nn + sc[1] * l_site_gb + sc[2] * l_pw_gb + si))
        p_gof_full = float(
            expit(
                fc[0] * l_site_nn + fc[1] * l_site_gb + fc[2] * l_pw_gb + fc[3] * l_gene_nn + fc[4] * l_gene_gb + fi
            )
        )
        p_gof_gene_prior = float(expit(0.5 * l_gene_nn + 0.5 * l_gene_gb))

    # 4. mondrian conformal clinical safety decision
    cal_key = f"alpha_{alpha:.2f}"
    if cal_key not in predictor.calibrators:
        cal_key = sorted(predictor.calibrators.keys())[0]
    cal = predictor.calibrators[cal_key]
    if p_path < 0.35:
        call = "NEUTRAL"
    else:
        _, _, calls = cal.predict_sets(np.array([p_gof_full]))
        call = calls[0]

    p_neu = 1.0 - p_path
    p_gof = p_path * p_gof_full
    p_lof = p_path * (1.0 - p_gof_full)

    rationale = build_biophysical_rationale(site_feat_dict, ref_aa, alt_aa, pos)

    return {
        "gene": gene,
        "uniprot_id": uniprot_id,
        "variant": f"{ref_aa}{pos}{alt_aa}",
        "position": int(pos),
        "ref_aa": ref_aa,
        "alt_aa": alt_aa,
        "p_pathogenic": round(p_path, 4),
        "p_gof_within_gene": round(p_gof_wg, 4),
        "p_gof_site": round(p_gof_site, 4),
        "p_gof_full": round(p_gof_full, 4),
        "p_gof_gene_prior": round(p_gof_gene_prior, 4),
        "p_neutral": round(p_neu, 4),
        "p_lof": round(p_lof, 4),
        "p_gof": round(p_gof, 4),
        "conformal_alpha": float(cal.alpha),
        "conformal_call": call,
        "rationale": rationale,
        "biophysics": {
            k: round(float(site_feat_dict.get(k, 0.0)), 4)
            for k in [
                "ddg_pred",
                "esm2_wt_llr",
                "resid_evol_minus_ddg_z",
                "rsa",
                "plddt",
                "cn8",
                "gnm_hinge_strain_pct",
                "gnm_prs_eff_pct",
                "pocket_concavity_pct",
                "allo_dh_distal",
                "allo_kl_distal",
                "mpnn_ctx_llr",
            ]
        },
    }


def extract_legacy_features(
    models: FeatureExtractor,
    pdb_file: Path,
    sequence: str,
    ref_aa: str,
    pos: int,
    alt_aa: str,
) -> dict[str, Any]:
    """assemble the additional graph and embedding inputs for older checkpoints."""
    d3d = normalized_structure(pdb_file)
    r_map = {int(r): i for i, r in enumerate(d3d["resnums"])}
    if pos not in r_map:
        raise ValueError(f"residue {pos} not present in pdb '{pdb_file}'")
    ridx = r_map[pos]
    profile = models._protein_profile(pdb_file)
    mpnn_map, wt_i_arr = profile.alphabet, profile.indices
    ddg_mat, logp_bb, logp_ctx = profile.ddg, profile.backbone, profile.context
    L_pdb = len(wt_i_arr)
    mpnn_node_emb = profile.nodes.float().cpu().numpy()
    ddg_site_mean = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).mean() for i in range(L_pdb)], dtype=np.float32)
    ddg_site_std = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).std() for i in range(L_pdb)], dtype=np.float32)
    ddg_site_max = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).max() for i in range(L_pdb)], dtype=np.float32)
    ddg_site_min = np.array([np.delete(ddg_mat[i], wt_i_arr[i]).min() for i in range(L_pdb)], dtype=np.float32)
    ddg_site_fd = np.array(
        [(np.delete(ddg_mat[i], wt_i_arr[i]) > 1.0).mean() for i in range(L_pdb)], dtype=np.float32
    )
    ddg_site_fs = np.array(
        [(np.delete(ddg_mat[i], wt_i_arr[i]) < -0.5).mean() for i in range(L_pdb)], dtype=np.float32
    )

    p_bb = np.exp(logp_bb - np.logaddexp.reduce(logp_bb, axis=1, keepdims=True))
    p_ctx = np.exp(logp_ctx - np.logaddexp.reduce(logp_ctx, axis=1, keepdims=True))
    bb_ent = -(p_bb * np.log(np.clip(p_bb, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    ctx_ent = -(p_ctx * np.log(np.clip(p_ctx, 1e-12, 1.0))).sum(axis=1).astype(np.float32)
    bb_wt_lp = logp_bb[np.arange(L_pdb), wt_i_arr].astype(np.float32)
    ctx_wt_lp = logp_ctx[np.arange(L_pdb), wt_i_arr].astype(np.float32)

    ddg_shell8 = ddg_site_mean.copy()
    tree_ca = cKDTree(d3d["CA"])
    for i, js in enumerate(tree_ca.query_ball_tree(tree_ca, r=8.0)):
        other = [j for j in js if j != i and j < L_pdb]
        if other and i < L_pdb:
            ddg_shell8[i] = float(ddg_site_mean[other].mean())

    dsm_z, dsm_pct = within_protein_normalize(ddg_site_mean)
    ds8_z, ds8_pct = within_protein_normalize(ddg_shell8)
    bbe_z, bbe_pct = within_protein_normalize(bb_ent)
    ctxe_z, ctxe_pct = within_protein_normalize(ctx_ent)

    dstab = {
        "resnums": d3d["resnums"][:L_pdb],
        "mpnn_emb": mpnn_node_emb,
        "ddg_site_mean": ddg_site_mean,
        "ddg_site_frac_destab": ddg_site_fd,
        "bb_entropy": bb_ent,
        "ctx_entropy": ctx_ent,
    }
    r3, ca3, cb3, frames3, node_feats3 = assemble_protein_node_matrix(d3d, dstab)
    nbr_nodes, nbr_edges, nbr_mask = extract_knn_subgraph(
        ridx, r3, ca3, cb3, frames3, node_feats3, cKDTree(cb3), k=K_NEIGHBORS
    )

    # 3. run full-length esm-2 wt profile (zero 1022-aa truncation) + matched-context mutant alloperturb-3d
    L_seq = len(sequence)
    w0 = 0 if L_seq <= 512 else max(0, min(L_seq - 512, int(round((pos - 1 - 256) / 256) * 256)))
    w1 = min(L_seq, w0 + 512)
    wt_sub = sequence[w0:w1]
    lp_i = pos - 1 - w0
    mut_sub = wt_sub[:lp_i] + alt_aa + wt_sub[lp_i + 1 :]

    with torch.inference_mode():
        enc = models._esm_tok([wt_sub, mut_sub], return_tensors="pt", padding=True, add_special_tokens=True)
        enc = {k: v.to(models.device) for k, v in enc.items()}
        out = models._esm_model(**enc, output_hidden_states=True)
        Lw = len(wt_sub)
        h_wt = out.hidden_states[-1][0, 1 : 1 + Lw].float()
        h_mut = out.hidden_states[-1][1, 1 : 1 + Lw].float()
        lp_wt = F.log_softmax(out.logits[0, 1 : 1 + Lw].index_select(-1, models._esm_aa_ids).float(), dim=-1)
        lp_mut = F.log_softmax(out.logits[1, 1 : 1 + Lw].index_select(-1, models._esm_aa_ids).float(), dim=-1)

        # tile full sequence for long proteins (>512 aa) so global protein embeddings match training
        if L_seq <= 512:
            h_prot_mean = h_wt.mean(dim=0).cpu().numpy()
            h_prot_std = h_wt.std(dim=0).cpu().numpy()
        else:
            tiles = [sequence[s : min(L_seq, s + 512)] for s in range(0, L_seq, 512)]
            h_chunks = []
            for t_seq in tiles:
                te = models._esm_tok([t_seq], return_tensors="pt", add_special_tokens=True)
                te = {k: v.to(models.device) for k, v in te.items()}
                to = models._esm_model(**te, output_hidden_states=True)
                h_chunks.append(to.hidden_states[-1][0, 1 : 1 + len(t_seq)].float())
            h_full = torch.cat(h_chunks, dim=0)
            h_prot_mean = h_full.mean(dim=0).cpu().numpy()
            h_prot_std = h_full.std(dim=0).cpu().numpy()

    p_wt = torch.exp(lp_wt)
    dh = h_mut - h_wt
    dh_norms = torch.linalg.norm(dh, dim=-1)
    kl_vec = (p_wt * (lp_wt - lp_mut)).sum(dim=-1).clamp(min=0.0)

    ri_e, ai_e = AA_TO_IDX[ref_aa], AA_TO_IDX[alt_aa]
    wt_ids_w = torch.tensor([AA_TO_IDX.get(a, 0) for a in wt_sub], device=models.device)
    wt_lp_self = lp_wt[torch.arange(Lw, device=models.device), wt_ids_w]
    site_mean_llr_all = ((lp_wt.sum(dim=-1) - wt_lp_self) / 19.0) - wt_lp_self
    ent_wt = -(p_wt * lp_wt).sum(dim=-1)

    all_llr_mat = lp_wt - wt_lp_self.unsqueeze(-1)
    win_llr_med = float(all_llr_mat.median().item())
    win_llr_std = max(float(all_llr_mat.std().item()), 0.1)
    sm_np = site_mean_llr_all.cpu().numpy()
    en_np = ent_wt.cpu().numpy()
    sm_z, sm_pct = within_protein_normalize(sm_np)
    en_z, en_pct = within_protein_normalize(en_np)

    # 3d distance matrix inside window
    ca_map = {int(r): xyz for r, xyz in zip(d3d["resnums"], d3d["CA"])}
    coords = np.full((Lw, 3), np.nan, dtype=np.float32)
    for k in range(Lw):
        if (w0 + k + 1) in ca_map:
            coords[k] = ca_map[w0 + k + 1]
    vc = torch.tensor(~np.isnan(coords[:, 0]), device=models.device)
    ct = torch.tensor(np.nan_to_num(coords), device=models.device)
    dmat = torch.where(
        vc.unsqueeze(0) & vc.unsqueeze(1), torch.cdist(ct, ct), torch.full((Lw, Lw), 1e6, device=models.device)
    )
    d_row = dmat[lp_i]
    s_sep = (torch.arange(Lw, device=models.device) - lp_i).abs()

    def smean(t, m):
        return float(t[m].mean().item()) if bool(m.any().item()) else 0.0

    def smax(t, m):
        return float(t[m].max().item()) if bool(m.any().item()) else 0.0

    m_sl = (s_sep >= 1) & (s_sep <= 5)
    m_3d8 = (d_row < 8.0) & (s_sep > 5)
    m_3d10 = (d_row < 10.0) & (s_sep >= 1)
    m_3d16 = (d_row >= 8.0) & (d_row < 16.0) & (s_sep >= 1)
    m_dist = (d_row >= 16.0) & (d_row < 1e5)

    dh_site_norm = float(dh_norms[lp_i].item())
    dh_seq_local = smean(dh_norms, m_sl)
    dh_3d8 = smean(dh_norms, m_3d8)
    dh_distal = smean(dh_norms, m_dist)
    kl_seq_local = smean(kl_vec, m_sl)
    kl_distal = smean(kl_vec, m_dist)
    dh_3d_vec = (dh[m_3d10].mean(dim=0) if bool(m_3d10.any().item()) else dh[lp_i]).cpu().numpy()

    # assemble full site & gene feature dicts matching training schema
    site_feat: dict[str, float] = {}
    for k, arr in d3d.items():
        if (
            isinstance(arr, np.ndarray)
            and arr.ndim == 1
            and len(arr) == len(d3d["resnums"])
            and np.issubdtype(arr.dtype, np.number)
        ):
            site_feat[k] = float(arr[ridx])
    aa_f = compute_aa_substitution_features(ref_aa, alt_aa)
    site_feat.update(aa_f)

    rsa_v, cn8_v = site_feat["rsa"], site_feat["cn8"]
    site_feat["inter_steric_clash"] = aa_f["aa_vol_delta"] * cn8_v
    site_feat["inter_core_to_polar"] = float(rsa_v < 0.15) * max(0.0, -aa_f["aa_hydro_delta"])
    site_feat["inter_core_charge_gain"] = float(rsa_v < 0.15) * aa_f["aa_charge_gain"]
    site_feat["inter_surface_charge_rev"] = float(rsa_v > 0.25) * aa_f["aa_charge_reversal"]
    site_feat["inter_pro_in_helix"] = aa_f["aa_to_pro"] * site_feat["is_helix"]
    site_feat["inter_gly_in_helix"] = aa_f["aa_to_gly"] * site_feat["is_helix"]
    site_feat["inter_surf_cys_change"] = float(rsa_v > 0.20) * (aa_f["aa_to_cys"] + aa_f["aa_from_cys"])
    site_feat["inter_hinge_charge_change"] = site_feat["gnm_hinge_strain_pct"] * aa_f["aa_charge_abs_delta"]
    site_feat["inter_pocket_vol_change"] = site_feat["pocket_concavity_pct"] * aa_f["aa_vol_abs_delta"]

    # stability features
    ai_m, ri_m = mpnn_map[alt_aa], mpnn_map[ref_aa]
    ddg_v = float(ddg_mat[ridx, ai_m])
    all_ddg = ddg_mat.ravel()
    p_med = float(np.median(all_ddg))
    q75, q25 = np.percentile(all_ddg, [75, 25])
    p_sc = max((q75 - q25) / 1.349, float(np.std(all_ddg)), 0.1)
    ctx_llr_flat = (logp_ctx - ctx_wt_lp[:, None]).ravel()
    bb_llr = float(logp_bb[ridx, ai_m] - logp_bb[ridx, ri_m])
    ctx_llr = float(logp_ctx[ridx, ai_m] - logp_ctx[ridx, ri_m])

    site_feat.update(
        {
            "ddg_pred": ddg_v,
            "ddg_abs": abs(ddg_v),
            "ddg_is_destab": float(ddg_v > 1.0),
            "ddg_is_mild": float(abs(ddg_v) <= 0.75),
            "ddg_rel_site": ddg_v - float(ddg_site_mean[ridx]),
            "ddg_rank_site": float((ddg_mat[ridx] < ddg_v).mean()),
            "ddg_z_prot": float(np.clip((ddg_v - p_med) / p_sc, -6.0, 6.0)),
            "mpnn_bb_llr": bb_llr,
            "mpnn_ctx_llr": ctx_llr,
            "mpnn_ctx_llr_z_prot": float(
                np.clip(
                    (ctx_llr - float(np.median(ctx_llr_flat))) / max(float(np.std(ctx_llr_flat)), 0.1), -6.0, 6.0
                )
            ),
            "mpnn_bb_alt_prob": float(np.exp(logp_bb[ridx, ai_m])),
            "mpnn_ctx_alt_prob": float(np.exp(logp_ctx[ridx, ai_m])),
            "mpnn_ctx_minus_bb_llr": ctx_llr - bb_llr,
            "ddg_site_mean": float(ddg_site_mean[ridx]),
            "ddg_site_std": float(ddg_site_std[ridx]),
            "ddg_site_max": float(ddg_site_max[ridx]),
            "ddg_site_min": float(ddg_site_min[ridx]),
            "ddg_site_frac_destab": float(ddg_site_fd[ridx]),
            "ddg_site_frac_stab": float(ddg_site_fs[ridx]),
            "ddg_shell8_mean": float(ddg_shell8[ridx]),
            "ddg_site_mean_z": float(dsm_z[ridx]),
            "ddg_site_mean_pct": float(dsm_pct[ridx]),
            "ddg_shell8_z": float(ds8_z[ridx]),
            "ddg_shell8_pct": float(ds8_pct[ridx]),
            "bb_wt_logp": float(bb_wt_lp[ridx]),
            "bb_entropy": float(bb_ent[ridx]),
            "bb_ent_z": float(bbe_z[ridx]),
            "bb_ent_pct": float(bbe_pct[ridx]),
            "ctx_wt_logp": float(ctx_wt_lp[ridx]),
            "ctx_entropy": float(ctx_ent[ridx]),
            "ctx_ent_z": float(ctxe_z[ridx]),
            "ctx_ent_pct": float(ctxe_pct[ridx]),
        }
    )

    wt_llr = float((lp_wt[lp_i, ai_e] - lp_wt[lp_i, ri_e]).item())
    mut_ctx_llr = float((lp_mut[lp_i, ai_e] - lp_mut[lp_i, ri_e]).item())
    wt_rank = float((lp_wt[lp_i] > lp_wt[lp_i, ri_e]).sum().item() + 1)
    alt_rank = float((lp_wt[lp_i] > lp_wt[lp_i, ai_e]).sum().item() + 1)
    evol_sh8 = smean(site_mean_llr_all, (d_row < 8.0) & (s_sep >= 1))

    site_feat.update(
        {
            "esm2_wt_llr": wt_llr,
            "esm2_mut_ctx_llr": mut_ctx_llr,
            "esm2_llr_asym": mut_ctx_llr - wt_llr,
            "esm2_wt_logp": float(lp_wt[lp_i, ri_e].item()),
            "esm2_alt_logp": float(lp_wt[lp_i, ai_e].item()),
            "esm2_wt_prob": float(p_wt[lp_i, ri_e].item()),
            "esm2_alt_prob": float(p_wt[lp_i, ai_e].item()),
            "esm2_top1_prob": float(p_wt[lp_i].max().item()),
            "esm2_wt_rank": wt_rank,
            "esm2_alt_rank": alt_rank,
            "esm2_is_wt_consensus": float(wt_rank == 1.0),
            "esm2_to_consensus": float(alt_rank == 1.0),
            "esm2_entropy": float(en_np[lp_i]),
            "esm2_ent_z": float(en_z[lp_i]),
            "esm2_ent_pct": float(en_pct[lp_i]),
            "esm2_site_mean_llr": float(sm_np[lp_i]),
            "esm2_site_mean_z": float(sm_z[lp_i]),
            "esm2_site_mean_pct": float(sm_pct[lp_i]),
            "esm2_llr_rel_site": wt_llr - float(sm_np[lp_i]),
            "esm2_llr_z_prot": float(np.clip((wt_llr - win_llr_med) / win_llr_std, -6.0, 6.0)),
            "esm2_evol_shell8_mean": evol_sh8,
            "esm2_ent_shell8_mean": smean(ent_wt, (d_row < 8.0) & (s_sep >= 1)),
            "esm2_evol_site_minus_shell": float(sm_np[lp_i]) - evol_sh8,
            "allo_dh_site_norm": dh_site_norm,
            "allo_dh_site_rel": dh_site_norm / max(float(torch.linalg.norm(h_wt[lp_i]).item()), 1e-6),
            "allo_site_cos": float(F.cosine_similarity(h_wt[lp_i].unsqueeze(0), h_mut[lp_i].unsqueeze(0)).item()),
            "allo_dh_seq_local": dh_seq_local,
            "allo_dh_3d8": dh_3d8,
            "allo_dh_3d8_max": smax(dh_norms, m_3d8),
            "allo_dh_3d16": smean(dh_norms, m_3d16),
            "allo_dh_distal": dh_distal,
            "allo_dh_distal_max": smax(dh_norms, m_dist),
            "allo_dh_win_mean": float(dh_norms.mean().item()),
            "allo_prop_3d8_vs_site": dh_3d8 / (dh_site_norm + 1e-6),
            "allo_prop_distal_vs_site": dh_distal / (dh_site_norm + 1e-6),
            "allo_prop_3d8_vs_seq": dh_3d8 / (dh_seq_local + 1e-6),
            "allo_prop_distal_vs_seq": dh_distal / (dh_seq_local + 1e-6),
            "allo_kl_site": float(kl_vec[lp_i].item()),
            "allo_kl_seq_local": kl_seq_local,
            "allo_kl_3d8": smean(kl_vec, m_3d8),
            "allo_kl_3d16": smean(kl_vec, m_3d16),
            "allo_kl_distal": kl_distal,
            "allo_kl_total_other": float((kl_vec.sum() - kl_vec[lp_i]).item()),
            "allo_kl_distal_ratio": kl_distal / (kl_seq_local + 1e-6),
        }
    )

    # aligned zero-shot biophysical indices + 3d shell contrasts + orthogonal residuals
    ev_v = -wt_llr
    ev_vz = -site_feat["esm2_llr_z_prot"]
    ev_sz = -site_feat["esm2_site_mean_z"]
    ddg_z = site_feat["ddg_z_prot"]
    mild = float(np.exp(-0.5 * (max(ddg_v, 0.0) / 1.2) ** 2))
    site_feat.update(
        {
            "biophys_gof_index_zs": (
                0.25 * site_feat["mpnn_ctx_llr_z_prot"]
                - 0.20 * ddg_z
                - 0.15 * site_feat["ddg_site_mean_z"]
                - 0.20 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"]
                + 0.10 * site_feat["esm2_llr_z_prot"]
            ),
            "biophys_struct_gof_index_zs": (
                0.30 * site_feat["mpnn_ctx_llr_z_prot"]
                - 0.25 * ddg_z
                - 0.25 * site_feat["plddt_z"]
                + 0.10 * site_feat["rsa_z"]
                - 0.10 * site_feat["cn8_z"]
                + 0.10 * site_feat["bb_ent_z"]
            ),
            "contrast_plddt_minus_shell8": site_feat["plddt"] - site_feat["plddt_shell8_mean"],
            "contrast_rsa_minus_shell8": site_feat["rsa"] - site_feat["rsa_shell8_mean"],
            "contrast_ddg_site_minus_shell8": site_feat["ddg_site_mean"] - site_feat["ddg_shell8_mean"],
            "contrast_plddt_minus_w15": site_feat["plddt"] - site_feat["plddt_w15"],
            "resid_evol_minus_ddg_z": ev_vz - ddg_z,
            "resid_site_evol_minus_stab_z": ev_sz - site_feat["ddg_site_mean_z"],
            "resid_evol_minus_mpnn_z": ev_vz - (-site_feat["mpnn_ctx_llr_z_prot"]),
            "resid_evol_minus_burial_z": ev_sz - site_feat["cn8_z"],
            "resid_evol_plus_rsa_z": ev_sz + site_feat["rsa_z"],
            "resid_evol_minus_plddt_z": ev_sz - site_feat["plddt_z"],
            "resid_evol_x_mild_ddg": ev_v * mild,
            "resid_evol_over_ddg": ev_v / (max(ddg_v, 0.0) + 1.0),
            "resid_allo_distal_minus_ddg": float(np.log1p(dh_distal)) - 0.5 * ddg_z,
            "resid_kl_distal_minus_ddg": float(np.log1p(kl_distal * 100.0)) - 0.5 * ddg_z,
            "resid_hinge_x_evol": site_feat["gnm_hinge_strain_pct"] * ev_v,
            "resid_prs_x_mild_ddg": site_feat["gnm_prs_eff_pct"] * mild,
            "resid_pocket_x_evol": site_feat["pocket_concavity_pct"] * ev_v,
            "resid_betweenness_x_mild_ddg": site_feat["graph_betweenness_pct"] * mild,
            "resid_surf_cys_x_evol": site_feat["inter_surf_cys_change"] * ev_v,
            "resid_charge_rev_x_mild": site_feat["aa_charge_reversal"] * mild,
        }
    )

    gene_feat = {
        "protein_len": float(L_seq),
        "prot_len": float(L_seq),
        "prot_plddt_mean": float(np.mean(d3d["plddt"])),
        "prot_plddt_std": float(np.std(d3d["plddt"])),
        "prot_frac_disordered": float(np.mean(d3d["plddt"] < 50.0)),
        "prot_frac_high_conf": float(np.mean(d3d["plddt"] > 90.0)),
        "prot_rsa_mean": float(np.mean(d3d["rsa"])),
        "prot_frac_buried": float(np.mean(d3d["rsa"] < 0.15)),
        "prot_cn8_mean": float(np.mean(d3d["cn8"])),
        "prot_helix_frac": float(np.mean(d3d["is_helix"])),
        "prot_sheet_frac": float(np.mean(d3d["is_sheet"])),
        "prot_coil_frac": float(np.mean(d3d["is_coil"])),
        "prot_gnm_msf_mean": float(np.mean(d3d["gnm_msf_slow"])),
        "prot_gnm_hinge_std": float(np.std(d3d["gnm_hinge_strain"])),
        "prot_betweenness_max": float(np.max(d3d["graph_betweenness"])),
        "prot_long_range_mean": float(np.mean(d3d["graph_long_range_ratio"])),
        "prot_ddg_mean": float(ddg_site_mean.mean()),
        "prot_ddg_frac_destab": float(ddg_site_fd.mean()),
        "prot_bb_ent_mean": float(bb_ent.mean()),
        "prot_esm2_ent_mean": float(en_np.mean()),
        "prot_esm2_llr_mean": float(sm_np.mean()),
    }

    return {
        "site_feat_dict": site_feat,
        "gene_feat_dict": gene_feat,
        "h_wt_site": h_wt[lp_i].cpu().numpy(),
        "dh_site": dh[lp_i].cpu().numpy(),
        "dh_3d": dh_3d_vec,
        "h_prot_mean": h_prot_mean,
        "h_prot_std": h_prot_std,
        "nbr_nodes": nbr_nodes,
        "nbr_edges": nbr_edges,
        "nbr_mask": nbr_mask,
    }
