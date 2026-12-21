"""train signfold-3d geometric graph transformer, hybrid ensemble, ablations, dms validation, and conformal audit.

runs on colab gpu after scripts 01-05:
  1. constructs se(3)-invariant 3d k-nn structural microenvironments for all sites
  2. trains 5-fold gene-disjoint & family-disjoint signfold-3d with bidirectional-aware
     batch sampling and within-gene pairwise ranknet loss
  3. runs controlled component ablation table (sequence -> +3d -> +thermompnn -> +alloperturb -> +3d graph + ranknet)
  4. builds calibrated hybrid signfold ensemble (signfold-3d + signfold-gbdt)
  5. evaluates zero-shot on external gerasimavicius hgmd (all, unseen 152 genes, 76 bidirectional genes)
  6. evaluates zero-shot on wet-lab experimental proteingym dms (gck, mapk1, src, pten, scn5a)
  7. audits mondrian split conformal selective prediction coverage at alpha = 0.05, 0.10, 0.15, 0.20
  8. exports final deployable checkpoints for the standalone signfold cli & 3d report tool
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.conformal import MondrianConformalCalibrator
from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_EDGE_DIM,
    NBR_NODE_DIM,
    assemble_protein_node_matrix,
    extract_knn_subgraph,
)
from signfold.metrics import (
    bootstrap_auc_ci,
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_bootstrap_auc_diff,
    safe_auc,
    safe_auprc,
)
from signfold.models import (
    SignFoldNet,
    focal_bce_with_logits,
    within_gene_pairwise_rank_loss,
)

WORK = Path("/content/work")
DATA = WORK / "data"
FEAT_DIR = WORK / "features"
PROT_3D_DIR = FEAT_DIR / "prot_3d"
PROT_STAB_DIR = FEAT_DIR / "prot_stab"
EMB_DIR = FEAT_DIR / "esm2_emb"
OUT_DIR = WORK / "results"
EXPORT_DIR = WORK / "export_artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def split_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """strictly separate gene-invariant site cols from isolated protein summary cols."""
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
    """load float16 esm2 local/3d perturbation vectors and protein-mean embeddings."""
    v_npz = np.load(EMB_DIR / f"esm2_vecs_{name}.npz", allow_pickle=False)
    v_map = {int(r): i for i, r in enumerate(v_npz["row_idx"])}
    idx = np.array([v_map[int(r)] for r in df["row_idx"]], dtype=np.int64)

    h_wt_site = v_npz["h_wt_site"][idx]
    p_npz = np.load(EMB_DIR / "protein_mean_esm2.npz", allow_pickle=False)
    p_map = {str(u): i for i, u in enumerate(p_npz["uids"])}
    p_mean_arr = p_npz["mean_emb"]
    p_std_arr = p_npz["std_emb"]
    p_mean = np.zeros((len(df), 1280), dtype=np.float16)
    p_std = np.zeros((len(df), 1280), dtype=np.float16)
    p_idxs = np.array([p_map.get(str(u), -1) for u in df["uniprot_id"]], dtype=np.int64)
    valid_p = p_idxs >= 0
    p_mean[valid_p] = p_mean_arr[p_idxs[valid_p]]
    p_std[valid_p] = p_std_arr[p_idxs[valid_p]]

    # protein-centered site embedding purges global protein-family identity from site branch!
    h_wt_centered = (h_wt_site.astype(np.float32) - p_mean.astype(np.float32)).astype(np.float16)

    return {
        "h_wt_site": h_wt_centered,
        "dh_site": v_npz["dh_site"][idx],
        "dh_3d": v_npz["dh_3d"][idx],
        "h_prot_mean": p_mean,
        "h_prot_std": p_std,
    }


def build_unique_site_subgraphs(dfs: List[pd.DataFrame]) -> Tuple[Dict[Tuple[str, int], int], np.ndarray, np.ndarray, np.ndarray]:
    """extract se(3)-invariant k-nn 3d structural subgraphs for every unique (uniprot, pos)."""
    cache_path = FEAT_DIR / "site_3d_subgraphs.npz"
    if cache_path.exists():
        print("loading cached 3d k-nn subgraphs...", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        keys = [(str(u), int(p)) for u, p in zip(z["uids"], z["positions"])]
        key_map = {k: i for i, k in enumerate(keys)}
        return key_map, z["nodes"], z["edges"], z["mask"]

    # collect all unique (uniprot_id, aa_position) pairs across all datasets
    by_uid: Dict[str, set] = {}
    for df in dfs:
        if df is None:
            continue
        for u, p in zip(df["uniprot_id"], df["AA_POSITION"]):
            by_uid.setdefault(str(u), set()).add(int(p))

    total_sites = sum(len(s) for s in by_uid.values())
    print(f"building se(3)-invariant 3d k-nn subgraphs for {total_sites:,} unique sites across {len(by_uid):,} proteins...", flush=True)

    uids_out: List[str] = []
    pos_out: List[int] = []
    nodes_arr = np.zeros((total_sites, K_NEIGHBORS, NBR_NODE_DIM), dtype=np.float16)
    edges_arr = np.zeros((total_sites, K_NEIGHBORS, NBR_EDGE_DIM), dtype=np.float16)
    mask_arr = np.zeros((total_sites, K_NEIGHBORS), dtype=bool)

    cursor = 0
    for uid, pos_set in tqdm(by_uid.items(), desc="3D k-NN subgraphs"):
        p3 = PROT_3D_DIR / f"{uid}.npz"
        ps = PROT_STAB_DIR / f"{uid}.npz"
        if not p3.exists() or not ps.exists():
            continue
        d3d = np.load(p3, allow_pickle=False)
        dstab = np.load(ps, allow_pickle=False)
        resnums, ca, cb, frames, node_feats = assemble_protein_node_matrix(d3d, dstab)
        if len(resnums) == 0:
            continue
        r_map = {int(r): i for i, r in enumerate(resnums)}
        tree_cb = cKDTree(cb)

        for pos in sorted(pos_set):
            cidx = r_map.get(pos)
            if cidx is None:
                continue
            nd, ed, mk = extract_knn_subgraph(cidx, resnums, ca, cb, frames, node_feats, tree_cb, k=K_NEIGHBORS)
            nodes_arr[cursor] = nd.astype(np.float16)
            edges_arr[cursor] = ed.astype(np.float16)
            mask_arr[cursor] = mk
            uids_out.append(uid)
            pos_out.append(pos)
            cursor += 1

    nodes_arr = nodes_arr[:cursor]
    edges_arr = edges_arr[:cursor]
    mask_arr = mask_arr[:cursor]
    np.savez(
        cache_path,
        uids=np.array(uids_out),
        positions=np.array(pos_out, dtype=np.int32),
        nodes=nodes_arr,
        edges=edges_arr,
        mask=mask_arr,
    )
    key_map = {(u, p): i for i, (u, p) in enumerate(zip(uids_out, pos_out))}
    print(f"  built {cursor:,} 3d subgraphs ({nodes_arr.nbytes / 1e6:.1f} MB)", flush=True)
    return key_map, nodes_arr, edges_arr, mask_arr


def map_site_indices(df: pd.DataFrame, key_map: Dict[Tuple[str, int], int]) -> np.ndarray:
    """map dataframe rows onto unique 3d subgraph table index."""
    return np.array([key_map.get((str(u), int(p)), 0) for u, p in zip(df["uniprot_id"], df["AA_POSITION"])], dtype=np.int64)


def make_batch_tensors(
    idxs: np.ndarray,
    X_site: np.ndarray,
    X_gene: np.ndarray,
    vecs: Dict[str, np.ndarray],
    site_idx_map: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """assemble a gpu minibatch dictionary without extra copies."""
    s_i = site_idx_map[idxs]
    return {
        "site_scalars": torch.from_numpy(X_site[idxs]).to(device, non_blocking=True),
        "gene_scalars": torch.from_numpy(X_gene[idxs]).to(device, non_blocking=True),
        "h_wt_site": torch.from_numpy(vecs["h_wt_site"][idxs].astype(np.float32)).to(device, non_blocking=True),
        "dh_site": torch.from_numpy(vecs["dh_site"][idxs].astype(np.float32)).to(device, non_blocking=True),
        "dh_3d": torch.from_numpy(vecs["dh_3d"][idxs].astype(np.float32)).to(device, non_blocking=True),
        "h_prot_mean": torch.from_numpy(vecs["h_prot_mean"][idxs].astype(np.float32)).to(device, non_blocking=True),
        "nbr_nodes": torch.from_numpy(sub_nodes[s_i].astype(np.float32)).to(device, non_blocking=True),
        "nbr_edges": torch.from_numpy(sub_edges[s_i].astype(np.float32)).to(device, non_blocking=True),
        "nbr_mask": torch.from_numpy(sub_mask[s_i]).to(device, non_blocking=True),
        "mpnn_site": torch.from_numpy(sub_nodes[s_i, 0, :128].astype(np.float32)).to(device, non_blocking=True),
    }


@torch.inference_mode()
def predict_signfold3d(
    model: SignFoldNet,
    X_site: np.ndarray,
    X_gene: np.ndarray,
    vecs: Dict[str, np.ndarray],
    site_idx_map: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """run inference across an entire dataset and return probabilities for all three heads."""
    model.eval()
    N = len(X_site)
    p_path = np.zeros(N, dtype=np.float32)
    l_site = np.zeros(N, dtype=np.float32)
    l_gene = np.zeros(N, dtype=np.float32)
    l_full = np.zeros(N, dtype=np.float32)

    for start in range(0, N, batch_size):
        idxs = np.arange(start, min(N, start + batch_size), dtype=np.int64)
        batch = make_batch_tensors(idxs, X_site, X_gene, vecs, site_idx_map, sub_nodes, sub_edges, sub_mask, device)
        out = model(batch)
        p_path[idxs] = torch.sigmoid(out["logit_path"]).cpu().numpy()
        l_site[idxs] = out["logit_site"].cpu().numpy()
        l_gene[idxs] = out["logit_gene"].cpu().numpy()
        l_full[idxs] = out["logit_full"].cpu().numpy()

    return {
        "p_path": p_path,
        "p_site": expit(l_site),
        "p_gene": expit(l_gene),
        "p_full": expit(l_full),
        "logit_site": l_site,
        "logit_gene": l_gene,
    }


def train_one_signfold3d_fold(
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    X_site_raw: np.ndarray,
    X_gene_raw: np.ndarray,
    y_all: np.ndarray,
    gene_int: np.ndarray,
    vecs: Dict[str, np.ndarray],
    site_idx_map: np.ndarray,
    sub_nodes: np.ndarray,
    sub_edges: np.ndarray,
    sub_mask: np.ndarray,
    device: torch.device,
    seed: int = 42,
    use_rank_loss: bool = True,
    use_3d_graph: bool = True,
    epochs: int = 24,
) -> Tuple[SignFoldNet, StandardScaler, StandardScaler]:
    """train signfold-3d on one training split with bidirectional-aware batching and inner val early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # strictly fit scalers on training split only
    sc_site = StandardScaler()
    sc_gene = StandardScaler()
    Xs_clean = np.nan_to_num(X_site_raw, nan=0.0, posinf=0.0, neginf=0.0)
    Xg_clean = np.nan_to_num(X_gene_raw, nan=0.0, posinf=0.0, neginf=0.0)
    sc_site.fit(Xs_clean[tr_idx])
    sc_gene.fit(Xg_clean[tr_idx])

    X_site = np.clip(sc_site.transform(Xs_clean), -6.0, 6.0).astype(np.float32)
    X_gene = np.clip(sc_gene.transform(Xg_clean), -6.0, 6.0).astype(np.float32)

    model = SignFoldNet(
        site_scalar_dim=X_site.shape[1],
        gene_scalar_dim=X_gene.shape[1],
        use_3d_graph=use_3d_graph,
        use_esm_vecs=True,
        d_model=192,
        dropout=0.30,
    ).to(device)

    # separate weight decay so gene-prior head stays strongly regularized against memorizing ~2k genes
    gene_params = list(model.gene_enc.parameters())
    gene_ids_set = {id(p) for p in gene_params}
    other_params = [p for p in model.parameters() if id(p) not in gene_ids_set]

    opt = torch.optim.AdamW([
        {"params": other_params, "lr": 6e-4, "weight_decay": 2e-3},
        {"params": gene_params, "lr": 4e-4, "weight_decay": 2e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    # prepare training index pools
    tr_neu = tr_idx[y_all[tr_idx] == 0]
    tr_lof = tr_idx[y_all[tr_idx] == 1]
    tr_gof = tr_idx[y_all[tr_idx] == 2]
    tr_dir = np.concatenate([tr_lof, tr_gof])

    # inverse-sqrt gene-size sampling probabilities for balanced lof and gof pools
    def inv_sqrt_probs(idxs: np.ndarray) -> np.ndarray:
        g = gene_int[idxs]
        vals, cnts = np.unique(g, return_counts=True)
        cmap = dict(zip(vals, cnts))
        w = np.array([1.0 / np.sqrt(cmap[gi]) for gi in g], dtype=np.float64)
        return w / w.sum()

    p_lof = inv_sqrt_probs(tr_lof)
    p_gof = inv_sqrt_probs(tr_gof)

    # build bidirectional gene clusters strictly inside training split for pairwise ranknet batches
    bidir_clusters: List[Tuple[np.ndarray, np.ndarray]] = []
    for gid in np.unique(gene_int[tr_dir]):
        m = gene_int[tr_dir] == gid
        sub = tr_dir[m]
        g_pos = sub[y_all[sub] == 2]
        g_neg = sub[y_all[sub] == 1]
        if len(g_pos) >= 1 and len(g_neg) >= 1:
            bidir_clusters.append((g_pos, g_neg))

    # unique gene-level table for isolated gene-prior branch (1 representative per training gene!)
    unique_g_idxs = []
    unique_g_targets = []
    unique_g_weights = []
    for gid in np.unique(gene_int[tr_dir]):
        sub = tr_dir[gene_int[tr_dir] == gid]
        n_g = int((y_all[sub] == 2).sum())
        n_l = int((y_all[sub] == 1).sum())
        frac = n_g / (n_g + n_l)
        unique_g_idxs.append(int(sub[0]))
        unique_g_targets.append(float(frac))
        unique_g_weights.append(1.0)
    unique_g_idxs = np.array(unique_g_idxs, dtype=np.int64)
    unique_g_targets = np.array(unique_g_targets, dtype=np.float32)
    pos_mass = unique_g_targets.sum()
    neg_mass = (1.0 - unique_g_targets).sum()
    g_pos_w = float(neg_mass / max(pos_mass, 1.0))

    # validation subsets
    val_dir_mask = y_all[val_idx] != 0
    val_y_dir = (y_all[val_idx][val_dir_mask] == 2).astype(int)
    val_g_dir = gene_int[val_idx][val_dir_mask]

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    steps_per_epoch = 85

    for ep in range(epochs):
        model.train()
        for _ in range(steps_per_epoch):
            # 1. pathogenicity minibatch (128 neutral + 128 pathogenic)
            b_neu = rng.choice(tr_neu, size=128, replace=True)
            b_pat = rng.choice(tr_dir, size=128, replace=True)
            b_path = np.concatenate([b_neu, b_pat])
            batch_p = make_batch_tensors(b_path, X_site, X_gene, vecs, site_idx_map, sub_nodes, sub_edges, sub_mask, device)
            y_p = torch.from_numpy((y_all[b_path] != 0).astype(np.float32)).to(device)
            out_p = model(batch_p)
            loss_path = F.binary_cross_entropy_with_logits(out_p["logit_path"], y_p)

            # 2. direction minibatch: gene-balanced gof + lof PLUS 8 dense bidirectional clusters!
            b_l = rng.choice(tr_lof, size=96, replace=True, p=p_lof)
            b_g = rng.choice(tr_gof, size=96, replace=True, p=p_gof)
            bi_picks = []
            if bidir_clusters:
                chosen_c = rng.choice(len(bidir_clusters), size=min(8, len(bidir_clusters)), replace=False)
                for ci in chosen_c:
                    gp, gn = bidir_clusters[int(ci)]
                    bi_picks.append(rng.choice(gp, size=min(4, len(gp)), replace=False))
                    bi_picks.append(rng.choice(gn, size=min(4, len(gn)), replace=False))
            b_dir = np.concatenate([b_l, b_g] + bi_picks)
            batch_d = make_batch_tensors(b_dir, X_site, X_gene, vecs, site_idx_map, sub_nodes, sub_edges, sub_mask, device)
            y_d = torch.from_numpy((y_all[b_dir] == 2).astype(np.float32)).to(device)
            g_d = torch.from_numpy(gene_int[b_dir]).to(device)

            out_d = model(batch_d)
            loss_site_bce = focal_bce_with_logits(out_d["logit_site"], y_d, pos_weight=1.0, gamma=1.0)
            if use_rank_loss:
                loss_rank = within_gene_pairwise_rank_loss(out_d["logit_site"], y_d, g_d, margin_scale=1.0)
            else:
                loss_rank = out_d["logit_site"].sum() * 0.0

            # 3. isolated gene-level prior update (unique genes only!)
            sel_g = rng.choice(len(unique_g_idxs), size=min(128, len(unique_g_idxs)), replace=False)
            b_ug = unique_g_idxs[sel_g]
            batch_g = make_batch_tensors(b_ug, X_site, X_gene, vecs, site_idx_map, sub_nodes, sub_edges, sub_mask, device)
            y_ug = torch.from_numpy(unique_g_targets[sel_g]).to(device)
            out_g = model(batch_g)
            # soft fractional cross-entropy balanced between gof-bearing and lof-only genes
            w_ug = y_ug * g_pos_w + (1.0 - y_ug)
            loss_gene = (F.binary_cross_entropy_with_logits(out_g["logit_gene"], y_ug, reduction="none") * w_ug).mean()

            # 4. fusion calibration loss (branches detached inside forward so zero gradient leak!)
            loss_fuse = F.binary_cross_entropy_with_logits(out_d["logit_full"], y_d)

            loss = 0.6 * loss_path + 0.85 * loss_site_bce + 1.45 * loss_rank + 0.5 * loss_gene + 0.25 * loss_fuse

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        # evaluate on inner unseen-gene validation split every 2 epochs
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            vp = predict_signfold3d(
                model, X_site[val_idx], X_gene[val_idx],
                {k: v[val_idx] for k, v in vecs.items()},
                site_idx_map[val_idx], sub_nodes, sub_edges, sub_mask, device,
            )
            val_dir_auc = safe_auc(val_y_dir, vp["p_site"][val_dir_mask])
            val_wg = evaluate_within_gene_bidirectional(val_y_dir, vp["p_site"][val_dir_mask], val_g_dir)
            val_wg_auc = val_wg["mean_per_gene_auroc"] if not np.isnan(val_wg["mean_per_gene_auroc"]) else val_dir_auc
            val_path_auc = safe_auc((y_all[val_idx] != 0).astype(int), vp["p_path"])
            # model selection criterion rewards BOTH unseen-gene & within-gene biophysical accuracy
            combo = 0.45 * val_dir_auc + 0.40 * val_wg_auc + 0.15 * val_path_auc
            if combo > best_score:
                best_score = combo
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, sc_site, sc_gene


def run_component_ablations(glof: pd.DataFrame, vecs_glof: Dict[str, np.ndarray]) -> List[dict]:
    """controlled 5-fold gene-disjoint ablation table proving each biophysical component's contribution."""
    print("\n=== [ABLATIONS] STRICT 5-FOLD GENE-DISJOINT COMPONENT ABLATION ===", flush=True)
    site_cols, gene_cols = split_feature_columns(glof)

    # cleanly partition site features by scientific modality
    aa_cols = [c for c in site_cols if c.startswith("aa_")]
    esm_seq_cols = [c for c in site_cols if c.startswith("esm2_")]
    allo_cols = [c for c in site_cols if c.startswith("allo_")]
    struct3d_cols = [
        c for c in site_cols
        if any(c.startswith(p) for p in ("plddt", "sasa", "rsa", "cn", "hse", "dir_occ", "depth", "dist_", "pocket", "phi_", "psi_", "is_", "rel_pos", "gnm_", "graph_", "inter_"))
    ]
    stab_cols = [c for c in site_cols if c.startswith("ddg_") or c.startswith("mpnn_") or c.startswith("bb_") or c.startswith("ctx_")]
    resid_cols = [c for c in site_cols if c.startswith("resid_")]

    configs = [
        ("1. Sequence-Only (ESM2 LLR + AA chemistry)", esm_seq_cols + aa_cols, False),
        ("2. + 3D Geometry, RSA, GNM Dynamics & Contact Graph", esm_seq_cols + aa_cols + struct3d_cols, False),
        ("3. + ThermoMPNN ddG & ProteinMPNN Inverse Folding", esm_seq_cols + aa_cols + struct3d_cols + stab_cols, False),
        ("4. + Orthogonal Fold-vs-Function Residuals", esm_seq_cols + aa_cols + struct3d_cols + stab_cols + resid_cols, False),
        ("5. + AlloPerturb-3D (3D-Shell Perturb + Epistatic KL)", esm_seq_cols + aa_cols + struct3d_cols + stab_cols + resid_cols + allo_cols, False),
        ("6. + Local/3D ESM2 Perturbation Vectors (SVD)", site_cols, True),
    ]

    y_all = glof["y"].to_numpy(dtype=np.int32)
    m_path = y_all != 0
    y_dir = (y_all == 2).astype(np.int32)
    folds = glof["fold_gene"].to_numpy(dtype=np.int32)
    genes = glof["GENE_SYMBOL"].to_numpy()

    def gene_weights(g_arr, yd_arr):
        s = pd.Series(g_arr)
        cnt = s.map(s.value_counts()).to_numpy(dtype=np.float64)
        w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
        tmp = pd.DataFrame({"g": g_arr, "y": yd_arr})
        bi = set(tmp.groupby("g")["y"].nunique().pipe(lambda x: x[x >= 2]).index)
        w = np.where(np.isin(g_arr, list(bi)), w * 2.5, w)
        w = np.where(yd_arr == 1, w * (w[yd_arr == 0].sum() / max(w[yd_arr == 1].sum(), 1e-6)), w)
        return (w / (w.mean() + 1e-8)).astype(np.float32)

    h_wt = vecs_glof["h_wt_site"].astype(np.float32)
    dh_s = vecs_glof["dh_site"].astype(np.float32)
    dh_3 = vecs_glof["dh_3d"].astype(np.float32)

    ablation_rows = []
    for label, cols, use_vecs in configs:
        cols = sorted(set(cols))
        X_base = glof[cols].to_numpy(dtype=np.float32)
        oof_s = np.full(len(glof), np.nan)
        for f in range(5):
            tr_d = (folds != f) & m_path
            te_d = (folds == f) & m_path
            if use_vecs:
                s1 = TruncatedSVD(n_components=32, random_state=42 + f).fit(h_wt[tr_d])
                s2 = TruncatedSVD(n_components=32, random_state=42 + f).fit(dh_s[tr_d])
                s3 = TruncatedSVD(n_components=32, random_state=42 + f).fit(dh_3[tr_d])
                Xtr = np.concatenate([X_base[tr_d], s1.transform(h_wt[tr_d]), s2.transform(dh_s[tr_d]), s3.transform(dh_3[tr_d])], axis=1)
                Xte = np.concatenate([X_base[te_d], s1.transform(h_wt[te_d]), s2.transform(dh_s[te_d]), s3.transform(dh_3[te_d])], axis=1)
            else:
                Xtr, Xte = X_base[tr_d], X_base[te_d]
            clf = lgb.LGBMClassifier(
                n_estimators=500, learning_rate=0.03, num_leaves=31, max_depth=6,
                min_child_samples=35, subsample=0.75, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=5.0, random_state=42 + f, n_jobs=-1, verbose=-1,
            )
            clf.fit(Xtr, y_dir[tr_d], sample_weight=gene_weights(genes[tr_d], y_dir[tr_d]))
            oof_s[te_d] = clf.predict_proba(Xte)[:, 1]

        d_auc = safe_auc(y_dir[m_path], oof_s[m_path])
        d_ap = safe_auprc(y_dir[m_path], oof_s[m_path])
        wg = evaluate_within_gene_bidirectional(y_dir[m_path], oof_s[m_path], genes[m_path])
        row = {
            "ablation": label,
            "n_features": len(cols) + (96 if use_vecs else 0),
            "dir_auroc_unseen_genes": round(d_auc, 4),
            "dir_auprc_unseen_genes": round(d_ap, 4),
            "within_gene_mean_auroc": wg["mean_per_gene_auroc"],
            "within_gene_ge5_auroc": wg["ge5_mean_per_gene_auroc"],
            "within_gene_demeaned_auroc": wg["within_gene_demeaned_auroc"],
        }
        ablation_rows.append(row)
        print(
            f"  {label:54s} | dir={d_auc:.4f} | WG-mean={wg['mean_per_gene_auroc']:.4f} "
            f"(ge5={wg['ge5_mean_per_gene_auroc']:.4f}, dm={wg['within_gene_demeaned_auroc']:.4f})",
            flush=True,
        )
    return ablation_rows


def evaluate_experimental_dms(
    dms: pd.DataFrame,
    dms_site_score: np.ndarray,
    dms_path_score: np.ndarray,
    glof: pd.DataFrame,
) -> Dict[str, dict]:
    """zero-clinician-bias wet-lab experimental dms validation on gck, mapk1, src, pten, scn5a."""
    print("\n=== [TIER 4] ZERO-CLINICIAN-BIAS EXPERIMENTAL WET-LAB DMS VALIDATION ===", flush=True)
    dms = dms.copy()
    dms["signfold_site"] = dms_site_score
    dms["signfold_path"] = dms_path_score

    res = {}
    for assay, grp in dms.groupby("assay", sort=True):
        gene = str(grp["gene_symbol"].iloc[0])
        sc = grp["dms_score"].to_numpy(dtype=np.float64)
        sf = grp["signfold_site"].to_numpy(dtype=np.float64)
        sf_p = grp["signfold_path"].to_numpy(dtype=np.float64)
        ddg = grp["ddg_pred"].to_numpy(dtype=np.float64)
        esm = grp["esm2_wt_llr"].to_numpy(dtype=np.float64)
        resid = grp["resid_evol_minus_ddg_z"].to_numpy(dtype=np.float64)

        # define wet-lab experimental hyperactive/gof vs hypomorphic/lof extremes cleanly per assay!
        # in proteingym: higher dms_score = higher activity/fitness; lower = dead/lof
        # for gck (gersing 2022): wt=1.0, hyperactive gof > 1.25 (congenital hyperinsulinism), lof < 0.5
        if "HXK4" in assay:
            m_gof = sc >= 1.20
            m_lof = sc <= 0.40
            rule = "hyperactive (score>=1.20) vs dead LOF (score<=0.40)"
        elif "MK01" in assay:
            # brenan et al. mapk1: positive high tail = gof activating mutants, bottom tail = lof dead
            q_hi = float(np.percentile(sc, 95))
            q_lo = float(np.percentile(sc, 15))
            m_gof = sc >= q_hi
            m_lof = sc <= q_lo
            rule = f"top 5% activating GOF (>={q_hi:.2f}) vs bottom 15% LOF (<={q_lo:.2f})"
        elif "SRC" in assay:
            q_hi = float(np.percentile(sc, 95))
            q_lo = float(np.percentile(sc, 15))
            m_gof = sc >= q_hi
            m_lof = sc <= q_lo
            rule = f"top 5% hyperactive GOF (>={q_hi:.2f}) vs bottom 15% LOF (<={q_lo:.2f})"
        elif "SCN5A" in assay:
            q_hi = float(np.percentile(sc, 85))
            q_lo = float(np.percentile(sc, 25))
            m_gof = sc >= q_hi
            m_lof = sc <= q_lo
            rule = f"top 15% (>={q_hi:.2f}) vs bottom 25% LOF (<={q_lo:.2f})"
        else:
            q_hi = float(np.percentile(sc, 90))
            q_lo = float(np.percentile(sc, 15))
            m_gof = sc >= q_hi
            m_lof = sc <= q_lo
            rule = f"top 10% (>={q_hi:.2f}) vs bottom 15% (<={q_lo:.2f})"

        m_eval = m_gof | m_lof
        y_exp = m_gof[m_eval].astype(int)

        rho_sf = float(spearmanr(sc, sf).statistic)
        rho_ddg = float(spearmanr(sc, -ddg).statistic)
        rho_esm = float(spearmanr(sc, esm).statistic)

        entry = {
            "gene": gene,
            "n_total": int(len(grp)),
            "rule": rule,
            "n_gof": int(m_gof.sum()),
            "n_lof": int(m_lof.sum()),
            "auroc_signfold_site": round(safe_auc(y_exp, sf[m_eval]), 4),
            "auroc_foldfunc_resid_zs": round(safe_auc(y_exp, resid[m_eval]), 4),
            "auroc_thermompnn_neg_ddg": round(safe_auc(y_exp, -ddg[m_eval]), 4),
            "auroc_esm2_llr": round(safe_auc(y_exp, esm[m_eval]), 4),
            "spearman_signfold_vs_dms": round(rho_sf, 4),
            "spearman_neg_ddg_vs_dms": round(rho_ddg, 4),
            "spearman_esm2_vs_dms": round(rho_esm, 4),
            "path_auroc_vs_dms_bin": round(safe_auc(1 - grp["dms_bin"].to_numpy(), sf_p), 4),
        }
        res[assay] = entry
        print(
            f"  {assay:36s} (nG={entry['n_gof']:3d}, nL={entry['n_lof']:4d}) | "
            f"SignFold-Site={entry['auroc_signfold_site']:.4f} | "
            f"Resid-ZS={entry['auroc_foldfunc_resid_zs']:.4f} | "
            f"-ddG={entry['auroc_thermompnn_neg_ddg']:.4f} | ESM2={entry['auroc_esm2_llr']:.4f} | "
            f"Path={entry['path_auroc_vs_dms_bin']:.4f}",
            flush=True,
        )
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[signfold-3d] running on {device}", flush=True)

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

    key_map, sub_nodes, sub_edges, sub_mask = build_unique_site_subgraphs([glof, gera, dms])
    sidx_glof = map_site_indices(glof, key_map)
    sidx_gera = map_site_indices(gera, key_map)
    sidx_dms = map_site_indices(dms, key_map) if dms is not None else None

    # load gbdt oof & external predictions from step 05
    gbdt_oof_gene = pd.read_parquet(OUT_DIR / "gbdt_oof_gene.parquet")
    gbdt_oof_fam = pd.read_parquet(OUT_DIR / "gbdt_oof_family.parquet")
    gbdt_gera = pd.read_parquet(OUT_DIR / "gbdt_preds_gera.parquet")
    gbdt_dms = pd.read_parquet(OUT_DIR / "gbdt_preds_dms.parquet") if (OUT_DIR / "gbdt_preds_dms.parquet").exists() else None

    y_all = glof["y"].to_numpy(dtype=np.int32)
    m_path = y_all != 0
    y_path = (y_all != 0).astype(int)
    y_dir = (y_all == 2).astype(int)
    genes = glof["GENE_SYMBOL"].to_numpy()
    _, gene_int = np.unique(genes, return_inverse=True)

    # --- 1. Component Ablations ---
    ablation_table = run_component_ablations(glof, vecs_glof)

    # --- 2. Train 5-Fold Gene-Disjoint SignFold-3D (with and without Within-Gene RankNet ablation!) ---
    def run_nn_cv(fold_col: str, use_rank_loss: bool = True, n_seeds: int = 2, tag: str = "signfold3d"):
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        oof_p = np.zeros(len(glof), dtype=np.float64)
        oof_s = np.zeros(len(glof), dtype=np.float64)
        oof_g = np.zeros(len(glof), dtype=np.float64)
        gera_p = np.zeros(len(gera), dtype=np.float64)
        gera_s = np.zeros(len(gera), dtype=np.float64)
        gera_g = np.zeros(len(gera), dtype=np.float64)
        dms_p = np.zeros(len(dms), dtype=np.float64) if dms is not None else None
        dms_s = np.zeros(len(dms), dtype=np.float64) if dms is not None else None

        # map each dms gene to a strictly unseen fold so dms validation has zero gene overlap!
        dms_gene_to_fold = {}
        if dms is not None:
            for dg in dms["gene_symbol"].unique():
                m_g = glof["GENE_SYMBOL"] == dg
                if m_g.any():
                    dms_gene_to_fold[dg] = int(glof.loc[m_g, fold_col].iloc[0])

        saved_fold_models = []
        for f in range(5):
            te_mask = folds == f
            tr_all_idx = np.where(~te_mask)[0]
            te_idx = np.where(te_mask)[0]

            # inner unseen-gene validation split (15% of training genes) for early stopping
            tr_genes = np.unique(gene_int[tr_all_idx])
            rng_sp = np.random.default_rng(1000 + f)
            rng_sp.shuffle(tr_genes)
            n_val_g = max(1, int(0.15 * len(tr_genes)))
            val_genes = set(tr_genes[:n_val_g].tolist())
            is_val = np.isin(gene_int[tr_all_idx], list(val_genes))
            tr_sub = tr_all_idx[~is_val]
            val_sub = tr_all_idx[is_val]

            te_p_acc = np.zeros(len(te_idx), dtype=np.float64)
            te_s_acc = np.zeros(len(te_idx), dtype=np.float64)
            te_g_acc = np.zeros(len(te_idx), dtype=np.float64)

            for sd in range(n_seeds):
                model, sc_site, sc_gene = train_one_signfold3d_fold(
                    tr_sub, val_sub, X_site_glof, X_gene_glof, y_all, gene_int,
                    vecs_glof, sidx_glof, sub_nodes, sub_edges, sub_mask,
                    device=device, seed=42 + f * 17 + sd * 101, use_rank_loss=use_rank_loss,
                    use_3d_graph=True, epochs=24,
                )

                # predict on held-out outer fold f
                Xs_te = np.clip(sc_site.transform(np.nan_to_num(X_site_glof[te_idx])), -6.0, 6.0).astype(np.float32)
                Xg_te = np.clip(sc_gene.transform(np.nan_to_num(X_gene_glof[te_idx])), -6.0, 6.0).astype(np.float32)
                pr = predict_signfold3d(
                    model, Xs_te, Xg_te, {k: v[te_idx] for k, v in vecs_glof.items()},
                    sidx_glof[te_idx], sub_nodes, sub_edges, sub_mask, device,
                )
                te_p_acc += pr["p_path"] / n_seeds
                te_s_acc += pr["logit_site"] / n_seeds
                te_g_acc += pr["logit_gene"] / n_seeds

                # external gerasimavicius
                Xs_ge = np.clip(sc_site.transform(np.nan_to_num(X_site_gera)), -6.0, 6.0).astype(np.float32)
                Xg_ge = np.clip(sc_gene.transform(np.nan_to_num(X_gene_gera)), -6.0, 6.0).astype(np.float32)
                pg = predict_signfold3d(
                    model, Xs_ge, Xg_ge, vecs_gera, sidx_gera, sub_nodes, sub_edges, sub_mask, device,
                )
                gera_p += pg["p_path"] / (5 * n_seeds)
                gera_s += pg["logit_site"] / (5 * n_seeds)
                gera_g += pg["logit_gene"] / (5 * n_seeds)

                # external dms (for genes present in glof, ONLY use the fold where that gene was held out!)
                if dms is not None:
                    Xs_dm = np.clip(sc_site.transform(np.nan_to_num(X_site_dms)), -6.0, 6.0).astype(np.float32)
                    Xg_dm = np.clip(sc_gene.transform(np.nan_to_num(X_gene_dms)), -6.0, 6.0).astype(np.float32)
                    pd_out = predict_signfold3d(
                        model, Xs_dm, Xg_dm, vecs_dms, sidx_dms, sub_nodes, sub_edges, sub_mask, device,
                    )
                    for dg in dms["gene_symbol"].unique():
                        m_dg = (dms["gene_symbol"] == dg).to_numpy()
                        if dg in dms_gene_to_fold:
                            if dms_gene_to_fold[dg] == f:
                                dms_p[m_dg] += pd_out["p_path"][m_dg] / n_seeds
                                dms_s[m_dg] += pd_out["logit_site"][m_dg] / n_seeds
                        else:
                            # completely unseen gene in glof -> average across all 5 folds
                            dms_p[m_dg] += pd_out["p_path"][m_dg] / (5 * n_seeds)
                            dms_s[m_dg] += pd_out["logit_site"][m_dg] / (5 * n_seeds)

                if sd == 0 and tag == "signfold3d_gene":
                    saved_fold_models.append((model.cpu(), sc_site, sc_gene))

            oof_p[te_idx] = te_p_acc
            oof_s[te_idx] = expit(te_s_acc)
            oof_g[te_idx] = expit(te_g_acc)
            fold_d = safe_auc(y_dir[te_mask & m_path], oof_s[te_mask & m_path])
            fold_wg = evaluate_within_gene_bidirectional(y_dir[te_mask & m_path], oof_s[te_mask & m_path], genes[te_mask & m_path])
            print(f"  [{tag} fold {f}] site_dir={fold_d:.4f} | WG-mean={fold_wg['mean_per_gene_auroc']:.4f}", flush=True)

        return {
            "oof_path": oof_p, "oof_site": oof_s, "oof_gene": oof_g,
            "gera_path": gera_p, "gera_site": expit(gera_s), "gera_gene": expit(gera_g),
            "dms_path": dms_p, "dms_site": expit(dms_s) if dms_s is not None else None,
            "models": saved_fold_models,
        }

    print("\n=== [SIGNFOLD-3D] 5-FOLD GENE-DISJOINT CV (WITH WITHIN-GENE RANKNET) ===", flush=True)
    nn_gene = run_nn_cv("fold_gene", use_rank_loss=True, n_seeds=2, tag="signfold3d_gene")

    print("\n=== [ABLATION: NO RANKNET] 5-FOLD GENE-DISJOINT CV ===", flush=True)
    nn_norank = run_nn_cv("fold_gene", use_rank_loss=False, n_seeds=1, tag="signfold3d_norank")

    print("\n=== [SIGNFOLD-3D] 5-FOLD FAMILY/PARALOG-DISJOINT CV ===", flush=True)
    nn_fam = run_nn_cv("fold_family", use_rank_loss=True, n_seeds=1, tag="signfold3d_family")

    # --- 3. Build Calibrated Hybrid SignFold Ensemble (SignFold-3D + SignFold-GBDT) ---
    def calibrate_hybrid(nn_res, gbdt_oof, fold_col: str, gbdt_ge=None, gbdt_dm=None):
        folds = glof[fold_col].to_numpy(dtype=np.int32)
        eps = 1e-5
        l_nn_s = logit(np.clip(nn_res["oof_site"], eps, 1 - eps))
        l_gb_s = logit(np.clip(gbdt_oof["gbdt_site_ens"].to_numpy(), eps, 1 - eps))
        l_pw_s = logit(np.clip(gbdt_oof["gbdt_site_pure_wg"].to_numpy(), eps, 1 - eps))
        l_nn_g = logit(np.clip(nn_res["oof_gene"], eps, 1 - eps))
        l_gb_g = logit(np.clip(gbdt_oof["gbdt_gene_prior"].to_numpy(), eps, 1 - eps))
        l_nn_p = logit(np.clip(nn_res["oof_path"], eps, 1 - eps))
        l_gb_p = logit(np.clip(gbdt_oof["gbdt_path"].to_numpy(), eps, 1 - eps))

        hyb_site = np.zeros(len(glof), dtype=np.float64)
        hyb_wg = np.zeros(len(glof), dtype=np.float64)
        hyb_full = np.zeros(len(glof), dtype=np.float64)
        hyb_path = np.zeros(len(glof), dtype=np.float64)

        ge_site = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_wg = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_full = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None
        ge_path = np.zeros(len(gera), dtype=np.float64) if gbdt_ge is not None else None

        dm_site = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None
        dm_wg = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None
        dm_path = np.zeros(len(dms), dtype=np.float64) if (dms is not None and gbdt_dm is not None) else None

        fuse_coefs = []
        for f in range(5):
            tr = folds != f
            te = folds == f
            tr_d = tr & m_path
            tr_bi = tr_d & glof["is_bidir_gene"].to_numpy()

            # pure within-gene calibrated specialist (3d-nn + pairwise conditional/catboost rankers)
            cal_wg = LogisticRegression(C=0.5).fit(np.column_stack([l_nn_s[tr_bi], l_pw_s[tr_bi]]), y_dir[tr_bi])
            hyb_wg[te] = cal_wg.predict_proba(np.column_stack([l_nn_s[te], l_pw_s[te]]))[:, 1]

            # gene-invariant site mechanism hybrid (3d-nn + centered gbdt + pairwise rankers)
            cal_s = LogisticRegression(C=0.5).fit(np.column_stack([l_nn_s[tr_d], l_gb_s[tr_d], l_pw_s[tr_d]]), y_dir[tr_d])
            hyb_site[te] = cal_s.predict_proba(np.column_stack([l_nn_s[te], l_gb_s[te], l_pw_s[te]]))[:, 1]

            # full bayes factorized hybrid (site + pairwise + full-spectrum 2581d & neural gene priors)
            cal_f = LogisticRegression(C=0.5).fit(
                np.column_stack([l_nn_s[tr_d], l_gb_s[tr_d], l_pw_s[tr_d], l_nn_g[tr_d], l_gb_g[tr_d]]), y_dir[tr_d]
            )
            hyb_full[te] = cal_f.predict_proba(
                np.column_stack([l_nn_s[te], l_gb_s[te], l_pw_s[te], l_nn_g[te], l_gb_g[te]])
            )[:, 1]
            fuse_coefs.append({
                "wg_coef": cal_wg.coef_[0].tolist(), "wg_intercept": float(cal_wg.intercept_[0]),
                "site_coef": cal_s.coef_[0].tolist(), "site_intercept": float(cal_s.intercept_[0]),
                "full_coef": cal_f.coef_[0].tolist(), "full_intercept": float(cal_f.intercept_[0]),
            })

            # pathogenicity hybrid
            cal_p = LogisticRegression(C=1.0).fit(np.column_stack([l_nn_p[tr], l_gb_p[tr]]), y_path[tr])
            hyb_path[te] = cal_p.predict_proba(np.column_stack([l_nn_p[te], l_gb_p[te]]))[:, 1]

            if gbdt_ge is not None:
                l_ge_ns = logit(np.clip(nn_res["gera_site"], eps, 1 - eps))
                l_ge_gs = logit(np.clip(gbdt_ge["gbdt_site_ens"].to_numpy(), eps, 1 - eps))
                l_ge_pw = logit(np.clip(gbdt_ge["gbdt_site_pure_wg"].to_numpy(), eps, 1 - eps))
                l_ge_ng = logit(np.clip(nn_res["gera_gene"], eps, 1 - eps))
                l_ge_gg = logit(np.clip(gbdt_ge["gbdt_gene_prior"].to_numpy(), eps, 1 - eps))
                l_ge_np = logit(np.clip(nn_res["gera_path"], eps, 1 - eps))
                l_ge_gp = logit(np.clip(gbdt_ge["gbdt_path"].to_numpy(), eps, 1 - eps))
                ge_wg += cal_wg.predict_proba(np.column_stack([l_ge_ns, l_ge_pw]))[:, 1] / 5.0
                ge_site += cal_s.predict_proba(np.column_stack([l_ge_ns, l_ge_gs, l_ge_pw]))[:, 1] / 5.0
                ge_full += cal_f.predict_proba(np.column_stack([l_ge_ns, l_ge_gs, l_ge_pw, l_ge_ng, l_ge_gg]))[:, 1] / 5.0
                ge_path += cal_p.predict_proba(np.column_stack([l_ge_np, l_ge_gp]))[:, 1] / 5.0

            if dms is not None and gbdt_dm is not None:
                l_dm_ns = logit(np.clip(nn_res["dms_site"], eps, 1 - eps))
                l_dm_gs = logit(np.clip(gbdt_dm["gbdt_site_ens"].to_numpy(), eps, 1 - eps))
                l_dm_pw = logit(np.clip(gbdt_dm["gbdt_site_pure_wg"].to_numpy(), eps, 1 - eps))
                l_dm_np = logit(np.clip(nn_res["dms_path"], eps, 1 - eps))
                l_dm_gp = logit(np.clip(gbdt_dm["gbdt_path"].to_numpy(), eps, 1 - eps))
                dm_wg += cal_wg.predict_proba(np.column_stack([l_dm_ns, l_dm_pw]))[:, 1] / 5.0
                dm_site += cal_s.predict_proba(np.column_stack([l_dm_ns, l_dm_gs, l_dm_pw]))[:, 1] / 5.0
                dm_path += cal_p.predict_proba(np.column_stack([l_dm_np, l_dm_gp]))[:, 1] / 5.0

        return {
            "hyb_path": hyb_path, "hyb_wg": hyb_wg, "hyb_site": hyb_site, "hyb_full": hyb_full,
            "ge_path": ge_path, "ge_wg": ge_wg, "ge_site": ge_site, "ge_full": ge_full,
            "dm_path": dm_path, "dm_wg": dm_wg, "dm_site": dm_site,
            "fuse_coefs": fuse_coefs,
        }

    hyb_gene = calibrate_hybrid(nn_gene, gbdt_oof_gene, "fold_gene", gbdt_gera, gbdt_dms)
    hyb_fam = calibrate_hybrid(nn_fam, gbdt_oof_fam, "fold_family")

    # --- 4. Comprehensive Multi-Tier Evaluation Report ---
    print("\n=== [HEADLINE RESULTS] STRICT UNSEEN-GENE & WITHIN-GENE BENCHMARK ===", flush=True)
    y_dir_p = y_dir[m_path]
    g_p = genes[m_path]
    y_ga = (gera["y"].to_numpy() == 2).astype(int)
    m_gu = ~gera["in_glof_gene"].to_numpy()
    m_gnov = ~gera["in_glof_variant"].to_numpy()
    folds_g = glof["fold_gene"].to_numpy(dtype=np.int32)

    def summarize_model(label, p_path_oof, p_dir_oof, p_ge=None):
        pa = safe_auc(y_path, p_path_oof)
        pap = safe_auprc(y_path, p_path_oof)
        da, dlo, dhi = bootstrap_auc_ci(y_dir_p, p_dir_oof[m_path], n_boot=1000)
        dap = safe_auprc(y_dir_p, p_dir_oof[m_path])
        ece = expected_calibration_error(y_dir_p, p_dir_oof[m_path])
        f_aucs = [safe_auc(y_dir[(folds_g == ff) & m_path], p_dir_oof[(folds_g == ff) & m_path]) for ff in range(5)]
        wg = evaluate_within_gene_bidirectional(y_dir_p, p_dir_oof[m_path], g_p)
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
        "JENNIE_repro_WT_mean": summarize_model(
            "JENNIE repro (WT-mean)", gbdt_oof_gene["jennie_ref_path"].to_numpy(),
            gbdt_oof_gene["jennie_ref_dir"].to_numpy(), gbdt_gera["jennie_ref_dir"].to_numpy()
        ),
        "SignFold3D_Site_NoRank": summarize_model(
            "SignFold-3D Site (no RankNet)", nn_norank["oof_path"], nn_norank["oof_site"], nn_norank["gera_site"]
        ),
        "SignFold3D_Site_RankNet": summarize_model(
            "SignFold-3D Site (+RankNet)", nn_gene["oof_path"], nn_gene["oof_site"], nn_gene["gera_site"]
        ),
        "SignFold_GBDT_Site": summarize_model(
            "SignFold-GBDT Site", gbdt_oof_gene["gbdt_path"].to_numpy(),
            gbdt_oof_gene["gbdt_site_ens"].to_numpy(), gbdt_gera["gbdt_site_ens"].to_numpy()
        ),
        "SignFold_Hybrid_PureWG": summarize_model(
            "SignFold Pure Within-Gene", hyb_gene["hyb_path"], hyb_gene["hyb_wg"], hyb_gene["ge_wg"]
        ),
        "SignFold_Hybrid_Site": summarize_model(
            "SignFold Hybrid Site (unconf)", hyb_gene["hyb_path"], hyb_gene["hyb_site"], hyb_gene["ge_site"]
        ),
        "SignFold_Hybrid_FullBayes": summarize_model(
            "SignFold Hybrid Full (Bayes)", hyb_gene["hyb_path"], hyb_gene["hyb_full"], hyb_gene["ge_full"]
        ),
    }

    # family-disjoint (zero paralog overlap!) summary
    print("\n=== [PARALOG/FAMILY-DISJOINT 5-FOLD CV (ZERO PARALOG LEAKAGE)] ===", flush=True)
    fam_wg_site = evaluate_within_gene_bidirectional(y_dir_p, hyb_fam["hyb_site"][m_path], g_p)
    fam_wg_full = evaluate_within_gene_bidirectional(y_dir_p, hyb_fam["hyb_full"][m_path], g_p)
    family_summary = {
        "path_auroc": round(safe_auc(y_path, hyb_fam["hyb_path"]), 4),
        "site_dir_auroc": round(safe_auc(y_dir_p, hyb_fam["hyb_site"][m_path]), 4),
        "site_wg_mean_auroc": fam_wg_site["mean_per_gene_auroc"],
        "site_wg_ge5_auroc": fam_wg_site["ge5_mean_per_gene_auroc"],
        "full_dir_auroc": round(safe_auc(y_dir_p, hyb_fam["hyb_full"][m_path]), 4),
        "full_wg_mean_auroc": fam_wg_full["mean_per_gene_auroc"],
        "full_wg_ge5_auroc": fam_wg_full["ge5_mean_per_gene_auroc"],
        "jennie_repro_family_dir": round(safe_auc(y_dir_p, gbdt_oof_fam["jennie_ref_dir"].to_numpy()[m_path]), 4),
    }
    print(json.dumps(family_summary, indent=2), flush=True)

    # paired significance tests
    m_bi_p = glof.loc[m_path, "is_bidir_gene"].to_numpy()
    sig_tests = {
        "SignFold_Full_vs_JENNIE_unseen_dir": paired_bootstrap_auc_diff(
            y_dir_p, hyb_gene["hyb_full"][m_path], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_path]
        ),
        "SignFold_Path_vs_JENNIE_path": paired_bootstrap_auc_diff(
            y_path, hyb_gene["hyb_path"], gbdt_oof_gene["jennie_ref_path"].to_numpy()
        ),
        "SignFold_Site_vs_JENNIE_bidir": paired_bootstrap_auc_diff(
            y_dir_p[m_bi_p], hyb_gene["hyb_site"][m_path][m_bi_p], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_path][m_bi_p]
        ),
        "SignFold3D_RankNet_vs_NoRank_bidir": paired_bootstrap_auc_diff(
            y_dir_p[m_bi_p], nn_gene["oof_site"][m_path][m_bi_p], nn_norank["oof_site"][m_path][m_bi_p]
        ),
        "SignFold_Full_vs_AlphaMissense_Gera_unseen152": paired_bootstrap_auc_diff(
            y_ga[m_gu], hyb_gene["ge_full"][m_gu], gera["am_score"].to_numpy()[m_gu]
        ),
    }
    print("\n=== [PAIRED BOOTSTRAP SIGNIFICANCE TESTS] ===", flush=True)
    for k, v in sig_tests.items():
        print(f"  {k:48s} | delta={v['delta']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}] p={v['p_value']:.4g}", flush=True)

    # --- 5. Tier 4: Wet-Lab Experimental DMS Validation ---
    dms_summary = {}
    if dms is not None and hyb_gene["dm_site"] is not None:
        dms_summary = evaluate_experimental_dms(dms, hyb_gene["dm_site"], hyb_gene["dm_path"], glof)

    # --- 6. Tier 5: Mondrian Split Conformal Selective Prediction Audit ---
    print("\n=== [TIER 5] MONDRIAN SPLIT CONFORMAL SELECTIVE PREDICTION AUDIT ===", flush=True)
    conformal_glof = {}
    conformal_gera = {}
    calibrators_export = {}

    for alpha in [0.05, 0.10, 0.15, 0.20]:
        # strictly nested out-of-fold conformal evaluation on glof unseen genes
        in_lof_all = np.zeros(len(glof), dtype=bool)
        in_gof_all = np.zeros(len(glof), dtype=bool)
        for f in range(5):
            cal_m = (folds_g != f) & m_path
            te_m = (folds_g == f) & m_path
            cal = MondrianConformalCalibrator.fit(y_dir[cal_m], hyb_gene["hyb_full"][cal_m], alpha=alpha)
            il, ig, _ = cal.predict_sets(hyb_gene["hyb_full"][te_m])
            in_lof_all[te_m] = il
            in_gof_all[te_m] = ig

        il_p = in_lof_all[m_path]
        ig_p = in_gof_all[m_path]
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

        # fit calibrator on full glof unseen-gene oof predictions and test zero-shot on external gerasimavicius unseen 152 genes!
        cal_full = MondrianConformalCalibrator.fit(y_dir_p, hyb_gene["hyb_full"][m_path], alpha=alpha)
        calibrators_export[f"alpha_{alpha:.2f}"] = cal_full.to_dict()
        conformal_gera[f"alpha_{alpha:.2f}"] = cal_full.evaluate(y_ga[m_gu], hyb_gene["ge_full"][m_gu])

        cg = conformal_glof[f"alpha_{alpha:.2f}"]
        ce = conformal_gera[f"alpha_{alpha:.2f}"]
        print(
            f"  alpha={alpha:.2f} (target>={1-alpha:.2f}) | "
            f"GLOF unseen: cov(all={cg['empirical_coverage_all']:.3f}, LOF={cg['empirical_coverage_lof']:.3f}, GOF={cg['empirical_coverage_gof']:.3f}), "
            f"sel_acc={cg['selective_accuracy']:.3f}, called={cg['singleton_rate']*100:.1f}% | "
            f"Gera unseen152: cov(all={ce['empirical_coverage_all']:.3f}, LOF={ce['empirical_coverage_lof']:.3f}, GOF={ce['empirical_coverage_gof']:.3f}), "
            f"sel_acc={ce['selective_accuracy']:.3f}, called={ce['singleton_rate']*100:.1f}%",
            flush=True,
        )

    # --- 7. Per-Gene Spotlight on High-Impact Clinical Bidirectional Genes ---
    wg_detail = evaluate_within_gene_bidirectional(y_dir_p, hyb_gene["hyb_site"][m_path], g_p)
    bidir_spotlight = []
    for gname, g_auc in sorted(wg_detail["per_gene"].items(), key=lambda kv: kv[1], reverse=True):
        m_g = (genes == gname) & m_path
        ng = int((y_dir[m_g] == 1).sum())
        nl = int((y_dir[m_g] == 0).sum())
        if ng >= 5 and nl >= 5:
            bidir_spotlight.append({
                "gene": gname,
                "n_gof": ng,
                "n_lof": nl,
                "signfold_site_auroc": round(g_auc, 4),
                "jennie_repro_auroc": round(safe_auc(y_dir[m_g], gbdt_oof_gene["jennie_ref_dir"].to_numpy()[m_g]), 4),
                "thermompnn_neg_ddg_auroc": round(safe_auc(y_dir[m_g], -glof.loc[m_g, "ddg_pred"].to_numpy()), 4),
                "foldfunc_resid_auroc": round(safe_auc(y_dir[m_g], glof.loc[m_g, "resid_evol_minus_ddg_z"].to_numpy()), 4),
            })
    print("\n=== [SPOTLIGHT: CLINICAL BIDIRECTIONAL GENES (>=5 GOF & >=5 LOF, STRICTLY UNSEEN OOF)] ===", flush=True)
    for r in bidir_spotlight:
        print(
            f"  {r['gene']:10s} (GOF={r['n_gof']:2d}, LOF={r['n_lof']:3d}) | "
            f"SignFold-Site={r['signfold_site_auroc']:.4f} | Resid-ZS={r['foldfunc_resid_auroc']:.4f} | "
            f"-ddG={r['thermompnn_neg_ddg_auroc']:.4f} | JENNIE={r['jennie_repro_auroc']:.4f}",
            flush=True,
        )

    # --- 8. Save All Predictions & Final Deployable Production Checkpoints ---
    pred_oof_df = glof[["row_idx", "VARIANTKEY", "GENE_SYMBOL", "uniprot_id", "AA_POSITION", "PROTEIN_REF", "PROTEIN_ALT", "y", "is_bidir_gene", "fold_gene", "fold_family"]].copy()
    pred_oof_df["signfold_path"] = hyb_gene["hyb_path"]
    pred_oof_df["signfold_site"] = hyb_gene["hyb_site"]
    pred_oof_df["signfold_full"] = hyb_gene["hyb_full"]
    pred_oof_df["signfold3d_site"] = nn_gene["oof_site"]
    pred_oof_df["signfold_gbdt_site"] = gbdt_oof_gene["gbdt_site_ens"].to_numpy()
    pred_oof_df["jennie_repro_dir"] = gbdt_oof_gene["jennie_ref_dir"].to_numpy()
    pred_oof_df.to_parquet(OUT_DIR / "signfold_final_oof_glof.parquet", index=False)

    # save production artifacts (5-fold ensemble signfold-3d + full-data gbdt + svd + scalers + conformal)
    print("\n=== [EXPORT] TRAINING & SAVING DEPLOYABLE SIGNFOLD CHECKPOINTS ===", flush=True)
    import joblib
    # save 5 fold signfold-3d checkpoints (lightweight ~3.5MB each -> ~17MB total!)
    nn_bundle = []
    for f_idx, (m_cpu, sc_s, sc_g) in enumerate(nn_gene["models"]):
        ckpt_f = EXPORT_DIR / f"signfold3d_fold{f_idx}.pt"
        torch.save({
            "state_dict": m_cpu.state_dict(),
            "site_scalar_dim": X_site_glof.shape[1],
            "gene_scalar_dim": X_gene_glof.shape[1],
            "sc_site_mean": sc_s.mean_.astype(np.float32),
            "sc_site_scale": sc_s.scale_.astype(np.float32),
            "sc_gene_mean": sc_g.mean_.astype(np.float32),
            "sc_gene_scale": sc_g.scale_.astype(np.float32),
        }, ckpt_f)
        nn_bundle.append(ckpt_f.name)

    # train full-data gbdt, pairwise rankers, and 2581-d gene-prior models for production inference
    from catboost import CatBoostRanker, Pool

    svd_wt_full = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["h_wt_site"][m_path].astype(np.float32))
    svd_dh_full = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["dh_site"][m_path].astype(np.float32))
    svd_3d_full = TruncatedSVD(n_components=32, random_state=42).fit(vecs_glof["dh_3d"][m_path].astype(np.float32))

    Xs_full_all = np.concatenate([
        X_site_glof,
        svd_wt_full.transform(vecs_glof["h_wt_site"].astype(np.float32)),
        svd_dh_full.transform(vecs_glof["dh_site"].astype(np.float32)),
        svd_3d_full.transform(vecs_glof["dh_3d"].astype(np.float32)),
    ], axis=1).astype(np.float32)

    clf_path_prod = lgb.LGBMClassifier(
        n_estimators=650, learning_rate=0.04, num_leaves=47, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(Xs_full_all, y_path)

    # gene-balanced weights on full glof pathogenic
    s_g = pd.Series(genes[m_path])
    cnt = s_g.map(s_g.value_counts()).to_numpy(dtype=np.float64)
    w_full = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    tmp = pd.DataFrame({"g": genes[m_path], "y": y_dir_p})
    bi_g = set(tmp.groupby("g")["y"].nunique().pipe(lambda x: x[x >= 2]).index)
    w_full = np.where(np.isin(genes[m_path], list(bi_g)), w_full * 2.5, w_full)
    w_full = np.where(y_dir_p == 1, w_full * (w_full[y_dir_p == 0].sum() / max(w_full[y_dir_p == 1].sum(), 1e-6)), w_full)
    w_full = (w_full / (w_full.mean() + 1e-8)).astype(np.float32)

    clf_site_lgb_prod = lgb.LGBMClassifier(
        n_estimators=550, learning_rate=0.03, num_leaves=31, max_depth=6,
        min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(Xs_full_all[m_path], y_dir_p, sample_weight=w_full)

    clf_site_cat_prod = CatBoostClassifier(
        iterations=700, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
        random_seed=42, verbose=0, thread_count=-1,
    ).fit(Xs_full_all[m_path], y_dir_p, sample_weight=w_full)

    # full-data provably gene-unconfounded within-gene pairwise experts
    Xs_dir_c = np.nan_to_num(Xs_full_all[m_path], nan=0.0, posinf=0.0, neginf=0.0)
    sc_pair = StandardScaler().fit(Xs_dir_c)
    Xs_dir_s = np.clip(sc_pair.transform(Xs_dir_c), -6.0, 6.0).astype(np.float32)
    diff_rows, diff_y, diff_w = [], [], []
    cb_idxs, cb_y, cb_grps, cb_pairs, cb_pw = [], [], [], [], []
    loc_c, gid_c = 0, 0
    for gname in np.unique(g_p):
        idxs = np.where(g_p == gname)[0]
        pos_i = idxs[y_dir_p[idxs] == 1]
        neg_i = idxs[y_dir_p[idxs] == 0]
        if len(pos_i) == 0 or len(neg_i) == 0:
            continue
        rng_p = np.random.default_rng(42 + gid_c)
        pairs = [(int(a), int(b)) for a in pos_i for b in neg_i]
        if len(pairs) > 300:
            sel = rng_p.choice(len(pairs), size=300, replace=False)
            pairs = [pairs[int(k)] for k in sel]
        pw = 1.0 / len(pairs)
        for a, b in pairs:
            dx = Xs_dir_s[a] - Xs_dir_s[b]
            diff_rows.extend([dx, -dx])
            diff_y.extend([1, 0])
            diff_w.extend([pw, pw])
        gm = np.concatenate([pos_i, neg_i])
        pmap = {int(o): loc_c + k for k, o in enumerate(pos_i)}
        nmap = {int(o): loc_c + len(pos_i) + k for k, o in enumerate(neg_i)}
        cb_idxs.extend(gm.tolist())
        cb_y.extend([1.0] * len(pos_i) + [0.0] * len(neg_i))
        cb_grps.extend([gid_c] * len(gm))
        for a, b in pairs:
            cb_pairs.append((pmap[a], nmap[b]))
            cb_pw.append(pw)
        loc_c += len(gm)
        gid_c += 1

    dw_arr = np.array(diff_w, dtype=np.float64)
    dw_arr /= dw_arr.mean()
    lr_pair_prod = LogisticRegression(C=0.02, fit_intercept=False, max_iter=500).fit(
        np.stack(diff_rows, axis=0), np.array(diff_y, dtype=np.int32), sample_weight=dw_arr
    )
    cb_rank_prod = CatBoostRanker(
        loss_function="PairLogitPairwise", iterations=450, learning_rate=0.03,
        depth=5, l2_leaf_reg=12.0, random_seed=42, verbose=0, thread_count=-1,
    ).fit(Pool(Xs_dir_c[np.array(cb_idxs)], label=np.array(cb_y, dtype=np.float32), group_id=np.array(cb_grps, dtype=np.int32), pairs=cb_pairs, pairs_weight=np.array(cb_pw, dtype=np.float32)))

    # fit standardization and logistic blend for gbdt_site_pure_wg & gbdt_site_ens on oof
    s_pr_oof = gbdt_oof_gene["pair_cond_logit"].to_numpy()[m_path]
    s_cb_oof = gbdt_oof_gene["pair_cb_rank"].to_numpy()[m_path]
    s_zs_oof = glof["biophys_gof_index_zs"].to_numpy(dtype=np.float64)[m_path]
    pair_norm = {
        "mu_pr": float(s_pr_oof.mean()), "sd_pr": max(float(s_pr_oof.std()), 1e-6),
        "mu_cb": float(s_cb_oof.mean()), "sd_cb": max(float(s_cb_oof.std()), 1e-6),
        "mu_zs": float(s_zs_oof.mean()), "sd_zs": max(float(s_zs_oof.std()), 1e-6),
    }
    z_pr_o = (s_pr_oof - pair_norm["mu_pr"]) / pair_norm["sd_pr"]
    z_cb_o = (s_cb_oof - pair_norm["mu_cb"]) / pair_norm["sd_cb"]
    z_zs_o = (s_zs_oof - pair_norm["mu_zs"]) / pair_norm["sd_zs"]
    l_sl_o = logit(np.clip(gbdt_oof_gene["gbdt_site_lgb"].to_numpy()[m_path], 1e-5, 1 - 1e-5))
    l_sc_o = logit(np.clip(gbdt_oof_gene["gbdt_site_cat"].to_numpy()[m_path], 1e-5, 1 - 1e-5))
    cal_pw_prod = LogisticRegression(C=0.5).fit(np.column_stack([z_pr_o, z_cb_o, z_zs_o])[m_bi_p], y_dir_p[m_bi_p])
    cal_se_prod = LogisticRegression(C=0.5).fit(np.column_stack([l_sl_o, l_sc_o, z_pr_o, z_cb_o, z_zs_o]), y_dir_p)

    # full-spectrum 2,581-dim gene-prior production model (1 row per unique gene)
    def norm_rows(m: np.ndarray) -> np.ndarray:
        m = np.nan_to_num(m.astype(np.float32), nan=0.0)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)

    df_gp = glof.loc[m_path, ["GENE_SYMBOL", "y"]].copy()
    df_gp["idx"] = np.where(m_path)[0]
    g_agg = df_gp.groupby("GENE_SYMBOL").agg(
        n_gof=("y", lambda s: int((s == 2).sum())),
        n_lof=("y", lambda s: int((s == 1).sum())),
        first_idx=("idx", "first"),
    ).reset_index()
    gof_f = (g_agg["n_gof"] / (g_agg["n_gof"] + g_agg["n_lof"])).to_numpy(dtype=np.float64)
    g_idx = g_agg["first_idx"].to_numpy()
    sc_gp = StandardScaler().fit(np.nan_to_num(X_gene_glof[g_idx], nan=0.0))
    Xg_u = np.clip(sc_gp.transform(np.nan_to_num(X_gene_glof[g_idx], nan=0.0)), -5.0, 5.0).astype(np.float32)
    hm_u = norm_rows(vecs_glof["h_prot_mean"][g_idx])
    hs_u = norm_rows(vecs_glof["h_prot_std"][g_idx])
    Z_u = np.concatenate([Xg_u * 0.25, hm_u, hs_u], axis=1)
    Z_fit = np.concatenate([Z_u, Z_u], axis=0)
    yg_fit = np.concatenate([np.ones(len(g_idx)), np.zeros(len(g_idx))])
    wg_fit = np.concatenate([gof_f, 1.0 - gof_f])
    pm = wg_fit > 1e-6
    Z_fit, yg_fit, wg_fit = Z_fit[pm], yg_fit[pm], wg_fit[pm]
    wg_fit = np.where(yg_fit == 1, wg_fit * (wg_fit[yg_fit == 0].sum() / max(wg_fit[yg_fit == 1].sum(), 1e-6)), wg_fit)
    lr_gp_strong = LogisticRegression(C=0.5, max_iter=600).fit(Z_fit, yg_fit, sample_weight=wg_fit)
    lr_gp_med = LogisticRegression(C=2.0, max_iter=600).fit(Z_fit, yg_fit, sample_weight=wg_fit)
    svd_gp_full = TruncatedSVD(n_components=64, random_state=42).fit(np.concatenate([hm_u, hs_u], axis=1))
    G_cb_u = np.concatenate([Xg_u, svd_gp_full.transform(np.concatenate([hm_u, hs_u], axis=1))], axis=1)
    cat_gp_prod = CatBoostClassifier(iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=18.0, random_seed=42, verbose=0, thread_count=-1).fit(
        np.concatenate([G_cb_u, G_cb_u], axis=0)[pm], yg_fit, sample_weight=wg_fit
    )

    wg_coef_mean = np.mean([c["wg_coef"] for c in hyb_gene["fuse_coefs"]], axis=0).tolist()
    wg_int_mean = float(np.mean([c["wg_intercept"] for c in hyb_gene["fuse_coefs"]]))
    site_coef_mean = np.mean([c["site_coef"] for c in hyb_gene["fuse_coefs"]], axis=0).tolist()
    site_int_mean = float(np.mean([c["site_intercept"] for c in hyb_gene["fuse_coefs"]]))
    full_coef_mean = np.mean([c["full_coef"] for c in hyb_gene["fuse_coefs"]], axis=0).tolist()
    full_int_mean = float(np.mean([c["full_intercept"] for c in hyb_gene["fuse_coefs"]]))

    joblib.dump({
        "site_cols": site_cols,
        "gene_cols": gene_cols,
        "svd_wt": svd_wt_full,
        "svd_dh": svd_dh_full,
        "svd_3d": svd_3d_full,
        "sc_pair": sc_pair,
        "lr_pair_w": lr_pair_prod.coef_[0].astype(np.float32),
        "cb_rank": cb_rank_prod,
        "pair_norm": pair_norm,
        "cal_pw": cal_pw_prod,
        "cal_se": cal_se_prod,
        "svd_gp": svd_gp_full,
        "sc_gp": sc_gp,
        "clf_path": clf_path_prod,
        "clf_site_lgb": clf_site_lgb_prod,
        "clf_site_cat": clf_site_cat_prod,
        "lr_gp_strong": lr_gp_strong,
        "lr_gp_med": lr_gp_med,
        "cat_gp": cat_gp_prod,
    }, EXPORT_DIR / "signfold_gbdt_bundle.joblib", compress=3)

    manifest = {
        "site_cols": site_cols,
        "gene_cols": gene_cols,
        "nn_checkpoints": nn_bundle,
        "gbdt_bundle": "signfold_gbdt_bundle.joblib",
        "fusion": {
            "wg_coef": wg_coef_mean,
            "wg_intercept": wg_int_mean,
            "site_coef": site_coef_mean,
            "site_intercept": site_int_mean,
            "full_coef": full_coef_mean,
            "full_intercept": full_int_mean,
        },
        "conformal_calibrators": calibrators_export,
    }
    (EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    final_report = {
        "headline_gene_disjoint": headline,
        "family_disjoint": family_summary,
        "ablation_table": ablation_table,
        "paired_significance": sig_tests,
        "experimental_dms": dms_summary,
        "conformal_glof_unseen": conformal_glof,
        "conformal_gera_unseen152": conformal_gera,
        "bidir_spotlight_ge5": bidir_spotlight,
    }
    (OUT_DIR / "06_signfold_final_report.json").write_text(json.dumps(final_report, indent=2))
    print(f"\nDONE! wrote {OUT_DIR / '06_signfold_final_report.json'} and exported production artifacts to {EXPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
