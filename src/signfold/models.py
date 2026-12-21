"""signfold neural architecture: 3d geometric microenvironment graph transformer
with factorized gene-invariant site mechanism and within-gene pairwise ranking loss.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualGatedMLP(nn.Module):
    """pre-norm residual mlp block with silu gating and dropout."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = self.drop(u * F.silu(v))
        return x + self.fc2(h)


class Local3DMicroenvironmentAttention(nn.Module):
    """se(3)-invariant edge-conditioned multi-head attention over k-nn 3d residue shell.

    given the central mutation site and its k nearest 3d residues, attends over
    neighbor structural/dynamical node states modulated by se(3)-invariant edge
    geometry (radial distances, local backbone frame unit directions, sequence sep).
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.node_proj = nn.Sequential(
            nn.LayerNorm(node_in_dim),
            nn.Linear(node_in_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.edge_proj = nn.Sequential(
            nn.LayerNorm(edge_in_dim),
            nn.Linear(edge_in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # two rounds of geometry-conditioned attention centered on the mutation site
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.e_bias = nn.Linear(d_model, n_heads)
        self.e_val = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        nbr_nodes: torch.Tensor,   # [B, K, node_in_dim] (index 0 is central site)
        nbr_edges: torch.Tensor,   # [B, K, edge_in_dim]
        nbr_mask: torch.Tensor,    # [B, K] bool (True = valid neighbor)
    ) -> torch.Tensor:
        B, K, _ = nbr_nodes.shape
        h_n = self.node_proj(nbr_nodes)    # [B, K, D]
        h_e = self.edge_proj(nbr_edges)    # [B, K, D]

        center = h_n[:, 0:1, :]            # [B, 1, D]
        q = self.q_proj(center).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, Dh]
        k = self.k_proj(h_n).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)     # [B, H, K, Dh]
        v = (self.v_proj(h_n) + self.e_val(h_e)).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)

        attn_logits = (q @ k.transpose(-2, -1)).squeeze(-2) / (self.head_dim ** 0.5)  # [B, H, K]
        attn_logits = attn_logits + self.e_bias(h_e).transpose(1, 2)                  # [B, H, K]
        attn_logits = attn_logits.masked_fill(~nbr_mask.unsqueeze(1), -1e4)
        attn = self.drop(F.softmax(attn_logits, dim=-1))                              # [B, H, K]

        pooled = (attn.unsqueeze(-2) @ v).squeeze(-2).transpose(1, 2).reshape(B, self.d_model)
        out = self.norm(self.out_proj(torch.cat([center.squeeze(1), pooled], dim=-1)))
        return out


class SignFoldNet(nn.Module):
    """disentangled multimodal biophysical network for missense mechanism prediction.

    cleanly factorizes predictions into:
      1. pathogenicity head (p_path): pathogenic vs neutral
      2. pure gene-invariant site mechanism head (logit_site): trained strictly on
         site/3d-shell biophysics, thermompnn stability, alloperturb-3d, and 3d
         geometric neighborhood attention — zero gene-level shortcuts.
      3. separate gene-context prior head (logit_gene): trained with stop-gradient
         isolation so gene priors cannot suppress within-gene biophysical learning.
    """

    def __init__(
        self,
        site_scalar_dim: int,
        gene_scalar_dim: int,
        esm_dim: int = 1280,
        mpnn_dim: int = 128,
        nbr_node_dim: int = 148,
        nbr_edge_dim: int = 24,
        d_model: int = 192,
        dropout: float = 0.30,
        use_3d_graph: bool = True,
        use_esm_vecs: bool = True,
    ):
        super().__init__()
        self.use_3d_graph = use_3d_graph
        self.use_esm_vecs = use_esm_vecs

        # 1. gene-invariant site scalar encoder (biophysics + thermompnn + alloperturb scalars + residuals)
        self.site_scalar_enc = nn.Sequential(
            nn.LayerNorm(site_scalar_dim),
            nn.Linear(site_scalar_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualGatedMLP(d_model, d_model, dropout=dropout),
        )

        # 2. local esm-2 perturbation encoder (h_wt_site, dh_site, dh_3d_shell8)
        if use_esm_vecs:
            self.esm_wt_proj = nn.Sequential(
                nn.LayerNorm(esm_dim),
                nn.Dropout(dropout),
                nn.Linear(esm_dim, d_model // 2),
                nn.SiLU(),
            )
            self.esm_dh_proj = nn.Sequential(
                nn.LayerNorm(esm_dim),
                nn.Dropout(dropout),
                nn.Linear(esm_dim, d_model // 2),
                nn.SiLU(),
            )
            self.esm_3d_proj = nn.Sequential(
                nn.LayerNorm(esm_dim),
                nn.Dropout(dropout),
                nn.Linear(esm_dim, d_model // 2),
                nn.SiLU(),
            )
            self.esm_fuse = nn.Sequential(
                nn.Linear((d_model // 2) * 3, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )

        # 3. 3d structural microenvironment geometric attention
        if use_3d_graph:
            self.graph_3d = Local3DMicroenvironmentAttention(
                node_in_dim=nbr_node_dim,
                edge_in_dim=nbr_edge_dim,
                d_model=d_model,
                n_heads=4,
                dropout=dropout,
            )
        else:
            self.mpnn_site_proj = nn.Sequential(
                nn.LayerNorm(mpnn_dim),
                nn.Linear(mpnn_dim, d_model),
                nn.SiLU(),
            )

        # gated multimodal fusion across available gene-invariant modalities
        n_mod = 1 + int(use_esm_vecs) + 1
        self.site_fusion = nn.Sequential(
            nn.Linear(d_model * n_mod, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualGatedMLP(d_model, d_model, dropout=dropout),
            ResidualGatedMLP(d_model, d_model, dropout=dropout),
        )

        # pure gene-invariant heads
        self.site_dir_head = nn.Linear(d_model, 1)
        self.path_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
        )

        # isolated gene-context prior branch (protein-mean esm2 + structural protein summaries)
        self.gene_enc = nn.Sequential(
            nn.LayerNorm(gene_scalar_dim + esm_dim),
            nn.Dropout(min(0.45, dropout + 0.1)),
            nn.Linear(gene_scalar_dim + esm_dim, d_model),
            nn.SiLU(),
            nn.Dropout(min(0.45, dropout + 0.1)),
            ResidualGatedMLP(d_model, d_model // 2, dropout=min(0.45, dropout + 0.1)),
            nn.Linear(d_model, 1),
        )

        # learnable bayes log-odds calibration weights (initialized balanced)
        self.fuse_alpha = nn.Parameter(torch.tensor(1.0))
        self.fuse_beta = nn.Parameter(torch.tensor(0.7))
        self.fuse_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mods = [self.site_scalar_enc(batch["site_scalars"])]

        if self.use_esm_vecs:
            ew = self.esm_wt_proj(batch["h_wt_site"])
            ed = self.esm_dh_proj(batch["dh_site"])
            e3 = self.esm_3d_proj(batch["dh_3d"])
            mods.append(self.esm_fuse(torch.cat([ew, ed, e3], dim=-1)))

        if self.use_3d_graph:
            g3 = self.graph_3d(batch["nbr_nodes"], batch["nbr_edges"], batch["nbr_mask"])
            mods.append(g3)
        else:
            mods.append(self.mpnn_site_proj(batch["mpnn_site"]))

        h_site = self.site_fusion(torch.cat(mods, dim=-1))
        logit_site = self.site_dir_head(h_site).squeeze(-1)
        logit_path = self.path_head(h_site).squeeze(-1)

        gene_in = torch.cat([batch["gene_scalars"], batch["h_prot_mean"]], dim=-1)
        logit_gene = self.gene_enc(gene_in).squeeze(-1)

        # stop gradient into branches during fusion calibration so gene prior cannot suppress site learning
        logit_full = (
            F.softplus(self.fuse_alpha) * logit_site.detach()
            + F.softplus(self.fuse_beta) * logit_gene.detach()
            + self.fuse_bias
        )

        return {
            "logit_path": logit_path,
            "logit_site": logit_site,
            "logit_gene": logit_gene,
            "logit_full": logit_full,
            "h_site": h_site,
        }


class CompactSignFold3D(nn.Module):
    """anti-overfit se(3)-invariant 3d microenvironment graph transformer.

    uses compact in-fold svd-64 local esm-2 perturbation projections (192 dims
    instead of 3,840 raw dims) plus se(3)-invariant 3d k-nn attention to prevent
    memorization of ~1,600 training genes while maximizing biophysical generalization.
    """

    def __init__(
        self,
        site_scalar_dim: int,
        svd_esm_dim: int = 192,
        nbr_node_dim: int = 148,
        nbr_edge_dim: int = 24,
        d_model: int = 160,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.site_enc = nn.Sequential(
            nn.LayerNorm(site_scalar_dim),
            nn.Linear(site_scalar_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualGatedMLP(d_model, d_model, dropout=dropout),
        )
        self.esm_enc = nn.Sequential(
            nn.LayerNorm(svd_esm_dim),
            nn.Dropout(dropout),
            nn.Linear(svd_esm_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.graph_3d = Local3DMicroenvironmentAttention(
            node_in_dim=nbr_node_dim,
            edge_in_dim=nbr_edge_dim,
            d_model=d_model,
            n_heads=4,
            dropout=dropout,
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualGatedMLP(d_model, d_model, dropout=dropout),
        )
        self.site_dir_head = nn.Linear(d_model, 1)
        self.path_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        h_s = self.site_enc(batch["site_scalars"])
        h_e = self.esm_enc(batch["esm_svd"])
        h_g = self.graph_3d(batch["nbr_nodes"], batch["nbr_edges"], batch["nbr_mask"])
        h = self.fusion(torch.cat([h_s, h_e, h_g], dim=-1))
        return {
            "logit_site": self.site_dir_head(h).squeeze(-1),
            "logit_path": self.path_head(h).squeeze(-1),
        }


def within_gene_pairwise_rank_loss(
    logits: torch.Tensor,
    y_dir: torch.Tensor,
    gene_ids: torch.Tensor,
    margin_scale: float = 1.0,
) -> torch.Tensor:
    """pairwise logistic ranknet loss across (gof, lof) pairs inside the same gene.

    every bidirectional gene in the batch contributes equally regardless of variant count,
    directly optimizing within-gene gof vs lof auroc without gene-level confounding.
    """
    unique_genes = torch.unique(gene_ids)
    losses = []
    for gid in unique_genes:
        m = gene_ids == gid
        g_logits = logits[m]
        g_y = y_dir[m]
        pos = g_logits[g_y == 1]
        neg = g_logits[g_y == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # pairwise score difference: pos_i - neg_j should be large and positive
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # [P, N]
        losses.append(F.softplus(-margin_scale * diff).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
    gamma: float = 1.0,
    sample_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """weighted focal binary cross entropy for class-imbalanced mechanism classification."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** gamma) * bce
    w = torch.where(targets > 0.5, torch.full_like(targets, pos_weight), torch.ones_like(targets))
    if sample_weight is not None:
        w = w * sample_weight
    return (focal * w).sum() / torch.clamp(w.sum(), min=1e-6)
