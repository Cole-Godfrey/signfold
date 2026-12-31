"""gene-level comparisons and resampling."""

from __future__ import annotations

import numpy as np
import pytest

from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
)


def test_within_gene_metric_rejects_gene_shortcut():
    """a purely gene-constant predictor must score exactly 0.5000 on within-gene metrics."""
    genes = np.array(["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 3)
    # gene-constant scores (perfect gene separation, zero within-gene signal)
    s_const = np.array([0.9] * 10 + [0.1] * 10 + [0.6] * 10)
    res = evaluate_within_gene_bidirectional(y, s_const, genes)
    assert res["mean_per_gene_auroc"] == pytest.approx(0.5, abs=1e-4)
    assert res["within_gene_demeaned_auroc"] == pytest.approx(0.5, abs=1e-4)


def test_gene_clustered_bootstrap_and_paired_within_gene():
    """gene-level tests detect consistent per-gene gains and avoid variant-level inflation."""
    rng = np.random.default_rng(7)
    genes = np.repeat([f"G{i}" for i in range(20)], 10)
    y = np.tile([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], 20)
    s_good = y * 1.2 + rng.normal(0, 0.5, size=len(y))
    s_rand = rng.normal(0, 1.0, size=len(y))
    gc = paired_gene_cluster_bootstrap_auc_diff(y, s_good, s_rand, genes, n_boot=300, seed=1)
    gc_eq = paired_gene_cluster_bootstrap_metric_diff(
        y, s_good, s_rand, genes, metric="auroc", equal_gene_weight=True, n_boot=300, seed=2
    )
    gc_ap = paired_gene_cluster_bootstrap_metric_diff(
        y, s_good, s_rand, genes, metric="auprc", equal_gene_weight=True, n_boot=300, seed=3
    )
    wg = paired_within_gene_comparison(y, s_good, s_rand, genes, min_per_class=2, n_boot=300, seed=1)
    assert gc["n_genes"] == 20 and gc["delta"] > 0.25 and gc["p_value"] < 0.05
    assert gc_eq["n_genes"] == 20 and gc_eq["delta"] > 0.25 and gc_eq["p_value"] < 0.05
    assert gc_ap["n_genes"] == 20 and gc_ap["delta"] > 0.20 and gc_ap["p_value"] < 0.05
    assert wg["n_genes"] == 20 and wg["delta_mean"] > 0.25 and wg["wilcoxon_p"] < 0.01
