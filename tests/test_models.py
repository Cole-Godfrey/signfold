"""training loss and gradient checks."""

from __future__ import annotations

import torch

from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_EDGE_DIM,
    NBR_NODE_DIM,
)
from signfold.models import (
    CompactSignFold3D,
    SignFoldNet,
    within_gene_pairwise_rank_loss,
)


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
    total = (
        loss_rank
        + out["logit_path"].pow(2).mean()
        + out["logit_gene"].pow(2).mean()
        + out["logit_full"].pow(2).mean()
    )
    total.backward()
    # confirm gene_enc parameters received gradient and site head received gradient
    assert net.site_dir_head.weight.grad is not None
    assert net.gene_enc[-1].weight.grad is not None


def test_compact_signfold3d_forward_backward():
    torch.manual_seed(1)
    B = 8
    net = CompactSignFold3D(site_scalar_dim=40, svd_esm_dim=192, d_model=64, dropout=0.1)
    out = net(
        {
            "site_scalars": torch.randn(B, 40),
            "esm_svd": torch.randn(B, 192),
            "nbr_nodes": torch.randn(B, K_NEIGHBORS, NBR_NODE_DIM),
            "nbr_edges": torch.randn(B, K_NEIGHBORS, NBR_EDGE_DIM),
            "nbr_mask": torch.ones(B, K_NEIGHBORS, dtype=torch.bool),
        }
    )
    loss = out["logit_site"].pow(2).mean() + out["logit_path"].pow(2).mean()
    loss.backward()
    assert net.site_dir_head.weight.grad is not None
