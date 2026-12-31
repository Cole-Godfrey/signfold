"""residue features and invariance under rigid motion."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from signfold.biophysics import (
    blosum62_score,
    compute_aa_substitution_features,
    grantham_distance,
    within_protein_normalize,
)
from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_NODE_DIM,
    _backbone_frames,
    extract_knn_subgraph,
)


def test_aa_substitution_biophysics():
    f = compute_aa_substitution_features("R", "D")
    assert f["aa_charge_reversal"] == 1.0
    assert f["aa_charge_delta"] == -2.0
    assert blosum62_score("W", "W") == 11.0
    assert grantham_distance("A", "A") == 0.0
    assert grantham_distance("C", "W") > 200.0


def test_within_protein_normalize_invariance():
    x = np.array([1.0, 2.0, 3.0, 10.0, 20.0], dtype=np.float32)
    z1, p1 = within_protein_normalize(x)
    # affine shift + positive scaling leaves both z-score and percentile invariant
    z2, p2 = within_protein_normalize(3.5 * x + 100.0)
    assert np.allclose(z1, z2, atol=1e-5)
    assert np.allclose(p1, p2, atol=1e-5)
    assert p1.min() == 0.0 and p1.max() == 1.0


def test_knn_subgraph_strict_se3_invariance():
    """apply random 3d rotation + translation and assert exact invariance of graph edges."""
    rng = np.random.default_rng(7)
    L = 40
    resnums = np.arange(1, L + 1, dtype=np.int32)
    ca = np.cumsum(rng.normal(0.0, 3.8, size=(L, 3)), axis=0).astype(np.float32)
    n_xyz = ca + rng.normal(0.0, 1.2, size=(L, 3)).astype(np.float32)
    c_xyz = ca + rng.normal(0.0, 1.2, size=(L, 3)).astype(np.float32)
    cb = ca + rng.normal(0.0, 1.5, size=(L, 3)).astype(np.float32)
    node_feats = rng.normal(0.0, 1.0, size=(L, NBR_NODE_DIM)).astype(np.float32)

    frames1 = _backbone_frames(n_xyz, ca, c_xyz)
    nd1, ed1, mk1 = extract_knn_subgraph(15, resnums, ca, cb, frames1, node_feats, cKDTree(cb), k=K_NEIGHBORS)

    # random rigid motion (rotation R in SO(3) + translation t)
    R = Rotation.random(random_state=123).as_matrix().astype(np.float32)
    t = np.array([42.5, -19.3, 88.1], dtype=np.float32)
    ca2 = ca @ R.T + t
    n2 = n_xyz @ R.T + t
    c2 = c_xyz @ R.T + t
    cb2 = cb @ R.T + t

    frames2 = _backbone_frames(n2, ca2, c2)
    nd2, ed2, mk2 = extract_knn_subgraph(15, resnums, ca2, cb2, frames2, node_feats, cKDTree(cb2), k=K_NEIGHBORS)

    assert np.array_equal(mk1, mk2)
    assert np.allclose(nd1, nd2, atol=1e-5)
    assert np.allclose(ed1, ed2, atol=1e-4)
