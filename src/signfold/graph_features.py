"""se(3)-invariant 3d local-microenvironment subgraph construction for signfold-3d.

builds k-nearest-neighbor 3d residue neighborhoods around any mutation site using
canonical backbone frames, radial basis expansions, and proteinmpnn + biophysical
node descriptors.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree

K_NEIGHBORS = 24
RBF_CENTERS = np.linspace(0.0, 16.0, 8, dtype=np.float32)
RBF_SIGMA = 2.2
NODE_SCALAR_DIM = 20
MPNN_DIM = 128
NBR_NODE_DIM = MPNN_DIM + NODE_SCALAR_DIM  # 148
NBR_EDGE_DIM = 24  # 8 ca rbf + 8 cb rbf + 3 local dir + 3 frame dots + 2 seq sep


def _backbone_frames(n_xyz: np.ndarray, ca: np.ndarray, c_xyz: np.ndarray) -> np.ndarray:
    """compute orthonormal [L, 3, 3] local frames (columns = ex, ey, ez) per residue."""
    u = c_xyz - ca
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    v = n_xyz - ca
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    ez = np.cross(u, v)
    ez = ez / np.maximum(np.linalg.norm(ez, axis=1, keepdims=True), 1e-6)
    ey = np.cross(ez, u)
    ey = ey / np.maximum(np.linalg.norm(ey, axis=1, keepdims=True), 1e-6)
    # stack as [L, 3, 3] where columns are [ex, ey, ez]
    return np.stack([u, ey, ez], axis=-1).astype(np.float32)


def _rbf(d: np.ndarray) -> np.ndarray:
    """gaussian radial basis expansion [K] -> [K, 8]."""
    diff = d[:, None] - RBF_CENTERS[None, :]
    return np.exp(-0.5 * (diff / RBF_SIGMA) ** 2).astype(np.float32)


def assemble_protein_node_matrix(d3d: Dict[str, np.ndarray], dstab: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """align 3d structure and stability arrays onto shared canonical residue numbering.

    returns (resnums, ca, cb, frames [L,3,3], node_feats [L, 148]).
    """
    r3 = d3d["resnums"]
    rs = dstab["resnums"]
    s_map = {int(r): i for i, r in enumerate(rs)}

    L = len(r3)
    ca = d3d["CA"].astype(np.float32)
    cb = d3d["CB"].astype(np.float32)
    n_xyz = d3d["N"].astype(np.float32)
    c_xyz = d3d["C"].astype(np.float32)
    frames = _backbone_frames(n_xyz, ca, c_xyz)

    mpnn_emb = np.zeros((L, MPNN_DIM), dtype=np.float32)
    ddg_mean = np.zeros(L, dtype=np.float32)
    ddg_destab = np.zeros(L, dtype=np.float32)
    bb_ent = np.zeros(L, dtype=np.float32)
    ctx_ent = np.zeros(L, dtype=np.float32)

    s_mpnn = dstab["mpnn_emb"].astype(np.float32)
    s_ddgm = dstab["ddg_site_mean"].astype(np.float32)
    s_ddgd = dstab["ddg_site_frac_destab"].astype(np.float32)
    s_bbe = dstab["bb_entropy"].astype(np.float32)
    s_ctxe = dstab["ctx_entropy"].astype(np.float32)

    for i, rnum in enumerate(r3):
        si = s_map.get(int(rnum))
        if si is not None:
            mpnn_emb[i] = s_mpnn[si]
            ddg_mean[i] = s_ddgm[si]
            ddg_destab[i] = s_ddgd[si]
            bb_ent[i] = s_bbe[si]
            ctx_ent[i] = s_ctxe[si]

    scalars = np.stack([
        d3d["plddt"] / 100.0,
        np.clip(d3d["rsa"], 0.0, 1.5),
        d3d["cn8"] / 20.0,
        d3d["cn8_long"] / 15.0,
        d3d["hse_ratio"],
        d3d["dir_occlusion"],
        np.clip(d3d["depth_to_surface"], 0.0, 20.0) / 10.0,
        np.clip(d3d["pocket_concavity"], 0.0, 5.0),
        d3d["is_helix"],
        d3d["is_sheet"],
        d3d["is_coil"],
        np.clip(d3d["gnm_msf_slow"], 0.0, 5.0),
        np.clip(d3d["gnm_hinge_strain"], 0.0, 5.0),
        np.clip(d3d["gnm_prs_eff"], 0.0, 5.0),
        np.clip(d3d["graph_betweenness"], 0.0, 5.0),
        d3d["graph_closeness"],
        np.clip(ddg_mean, -3.0, 6.0) / 3.0,
        ddg_destab,
        bb_ent / 3.0,
        ctx_ent / 3.0,
    ], axis=-1).astype(np.float32)

    node_feats = np.concatenate([mpnn_emb, scalars], axis=-1).astype(np.float32)
    return r3, ca, cb, frames, node_feats


def extract_knn_subgraph(
    center_idx: int,
    resnums: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    frames: np.ndarray,
    node_feats: np.ndarray,
    tree_cb: cKDTree,
    k: int = K_NEIGHBORS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """extract se(3)-invariant [K, 148] nodes, [K, 24] edges, [K] mask for one site."""
    L = len(resnums)
    k_eff = min(k, L)
    dists_cb, nbr_idx = tree_cb.query(cb[center_idx], k=k_eff)
    if k_eff == 1:
        dists_cb = np.array([dists_cb], dtype=np.float32)
        nbr_idx = np.array([nbr_idx], dtype=np.int32)
    else:
        dists_cb = np.asarray(dists_cb, dtype=np.float32)
        nbr_idx = np.asarray(nbr_idx, dtype=np.int32)

    # ensure index 0 is strictly the center residue
    if nbr_idx[0] != center_idx:
        pos_c = np.where(nbr_idx == center_idx)[0]
        if len(pos_c) > 0:
            p = int(pos_c[0])
            nbr_idx[0], nbr_idx[p] = nbr_idx[p], nbr_idx[0]
            dists_cb[0], dists_cb[p] = dists_cb[p], dists_cb[0]
        else:
            nbr_idx[0] = center_idx
            dists_cb[0] = 0.0

    nodes = np.zeros((k, NBR_NODE_DIM), dtype=np.float32)
    edges = np.zeros((k, NBR_EDGE_DIM), dtype=np.float32)
    mask = np.zeros(k, dtype=bool)

    nodes[:k_eff] = node_feats[nbr_idx]
    mask[:k_eff] = True

    diff_ca = ca[nbr_idx] - ca[center_idx]
    dists_ca = np.linalg.norm(diff_ca, axis=-1).astype(np.float32)
    diff_cb = cb[nbr_idx] - cb[center_idx]
    unit_cb = diff_cb / np.maximum(dists_cb[:, None], 1e-6)
    unit_cb[0] = 0.0

    # project direction vector into center residue's orthonormal local backbone frame
    R_i = frames[center_idx]  # [3, 3]
    local_dir = unit_cb @ R_i  # [k_eff, 3]

    # relative orientation dot products between backbone frames of center i and neighbor j
    R_j = frames[nbr_idx]  # [k_eff, 3, 3]
    frame_dots = np.einsum("ab,kab->kb", R_i, R_j).astype(np.float32)  # [k_eff, 3]

    seq_diff = (resnums[nbr_idx] - resnums[center_idx]).astype(np.float32)
    seq_log = (np.sign(seq_diff) * np.log1p(np.abs(seq_diff)) / 5.0)[:, None]
    is_long = (np.abs(seq_diff) >= 12.0).astype(np.float32)[:, None]

    edges[:k_eff] = np.concatenate([
        _rbf(dists_ca),
        _rbf(dists_cb),
        local_dir,
        frame_dots,
        seq_log,
        is_long,
    ], axis=-1)

    return nodes, edges, mask
