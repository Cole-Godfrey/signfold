"""unit and mathematical invariant tests for signfold."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from signfold.biophysics import (
    blosum62_score,
    compute_aa_substitution_features,
    grantham_distance,
    within_protein_normalize,
)
from signfold.conformal import MondrianConformalCalibrator
from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_EDGE_DIM,
    NBR_NODE_DIM,
    _backbone_frames,
    extract_knn_subgraph,
)
from signfold.metrics import evaluate_within_gene_bidirectional
from signfold.models import SignFoldNet, within_gene_pairwise_rank_loss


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


def test_within_gene_metric_rejects_gene_shortcut():
    """a purely gene-constant predictor must score exactly 0.5000 on within-gene metrics."""
    genes = np.array(["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 3)
    # gene-constant scores (perfect gene separation, zero within-gene signal)
    s_const = np.array([0.9] * 10 + [0.1] * 10 + [0.6] * 10)
    res = evaluate_within_gene_bidirectional(y, s_const, genes)
    assert res["mean_per_gene_auroc"] == pytest.approx(0.5, abs=1e-4)
    assert res["within_gene_demeaned_auroc"] == pytest.approx(0.5, abs=1e-4)


def test_mondrian_conformal_class_conditional_coverage():
    """verify finite-sample mondrian coverage holds separately for rare gof and common lof."""
    rng = np.random.default_rng(42)
    n_cal, n_test = 4000, 4000
    y_cal = (rng.random(n_cal) < 0.12).astype(int)
    p_cal = np.clip(0.25 + 0.45 * y_cal + rng.normal(0, 0.22, n_cal), 0.01, 0.99)
    y_te = (rng.random(n_test) < 0.12).astype(int)
    p_te = np.clip(0.25 + 0.45 * y_te + rng.normal(0, 0.22, n_test), 0.01, 0.99)

    for alpha in (0.05, 0.10, 0.20):
        cal = MondrianConformalCalibrator.fit(y_cal, p_cal, alpha=alpha)
        ev = cal.evaluate(y_te, p_te)
        # finite-sample exchangeable coverage should sit within small sampling slack of 1 - alpha
        assert ev["empirical_coverage_lof"] >= (1.0 - alpha) - 0.025
        assert ev["empirical_coverage_gof"] >= (1.0 - alpha) - 0.035


def test_signfold_net_forward_backward_and_rank_loss():
    torch.manual_seed(0)
    B = 16
    net = SignFoldNet(site_scalar_dim=40, gene_scalar_dim=12, d_model=64, dropout=0.1)
    batch = {
        "site_scalars": torch.randn(B, 40),
        "gene_scalars": torch.randn(B, 12),
        "h_wt_site": torch.randn(B, 1280),
        "dh_site": torch.randn(B, 1280),
        "dh_3d": torch.randn(B, 1280),
        "h_prot_mean": torch.randn(B, 1280),
        "nbr_nodes": torch.randn(B, K_NEIGHBORS, NBR_NODE_DIM),
        "nbr_edges": torch.randn(B, K_NEIGHBORS, NBR_EDGE_DIM),
        "nbr_mask": torch.ones(B, K_NEIGHBORS, dtype=torch.bool),
        "mpnn_site": torch.randn(B, 128),
    }
    out = net(batch)
    y_dir = torch.tensor([1, 1, 0, 0] * 4, dtype=torch.float32)
    gene_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    loss_rank = within_gene_pairwise_rank_loss(out["logit_site"], y_dir, gene_ids)
    assert loss_rank.item() > 0.0
    total = loss_rank + out["logit_path"].pow(2).mean() + out["logit_gene"].pow(2).mean() + out["logit_full"].pow(2).mean()
    total.backward()
    # confirm gene_enc parameters received gradient and site head received gradient
    assert net.site_dir_head.weight.grad is not None
    assert net.gene_enc[-1].weight.grad is not None
