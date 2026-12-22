"""peer-review evaluation metrics for pathogenicity, unseen-gene direction,
within-gene bidirectional separation, calibration, and statistical tests.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    """compute auroc safely, returning nan if fewer than 2 classes or all nan."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    m = ~np.isnan(s) & ~np.isnan(y)
    y, s = y[m], s[m]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_auprc(y: np.ndarray, s: np.ndarray) -> float:
    """compute average precision safely."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    m = ~np.isnan(s) & ~np.isnan(y)
    y, s = y[m], s[m]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def bootstrap_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """return (auc, ci_low, ci_high) via stratified bootstrap."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    m = ~np.isnan(s) & ~np.isnan(y)
    y, s = y[m], s[m]
    point = safe_auc(y, s)
    if np.isnan(point):
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, len(neg_idx), replace=True)
        b = np.concatenate([bp, bn])
        vals.append(float(roc_auc_score(y[b], s[b])))
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_auc_diff(
    y: np.ndarray,
    s_new: np.ndarray,
    s_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """compute paired bootstrap delta auroc, 95% ci, and two-sided p-value."""
    y = np.asarray(y)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_ref = np.asarray(s_ref, dtype=np.float64)
    m = ~np.isnan(y) & ~np.isnan(s_new) & ~np.isnan(s_ref)
    y, s_new, s_ref = y[m], s_new[m], s_ref[m]
    if len(np.unique(y)) < 2:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    auc_new = float(roc_auc_score(y, s_new))
    auc_ref = float(roc_auc_score(y, s_ref))
    delta = auc_new - auc_ref

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bp = rng.choice(pos_idx, len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, len(neg_idx), replace=True)
        b = np.concatenate([bp, bn])
        diffs[i] = roc_auc_score(y[b], s_new[b]) - roc_auc_score(y[b], s_ref[b])

    # two-sided bootstrap p-value
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "auc_new": round(auc_new, 4),
        "auc_ref": round(auc_ref, 4),
        "delta": round(delta, 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_value": float(max(p_val, 1.0 / (n_boot + 1))),
        "n": int(len(y)),
    }


def _fast_auc(y: np.ndarray, s: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """exact tie-aware roc auroc matching sklearn.metrics.roc_auc_score to ~1e-16."""
    order = np.argsort(-s, kind="mergesort")
    s_o = s[order]
    y_o = y[order]
    w_o = np.ones(len(y), dtype=np.float64) if w is None else w[order]
    pos_w = w_o * y_o
    neg_w = w_o * (1.0 - y_o)
    chg = np.empty(len(s_o), dtype=bool)
    chg[:-1] = s_o[:-1] != s_o[1:]
    chg[-1] = True
    idx = np.flatnonzero(chg)
    tp = np.cumsum(pos_w)[idx]
    fp = np.cumsum(neg_w)[idx]
    if tp[-1] <= 0.0 or fp[-1] <= 0.0:
        return float("nan")
    tp0 = np.concatenate(([0.0], tp))
    fp0 = np.concatenate(([0.0], fp))
    return float(np.sum(np.diff(fp0) * (tp0[:-1] + tp0[1:]) * 0.5) / (tp[-1] * fp[-1]))


def _fast_ap(y: np.ndarray, s: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """exact tie-aware average precision matching sklearn.metrics.average_precision_score to ~1e-16."""
    order = np.argsort(-s, kind="mergesort")
    s_o = s[order]
    y_o = y[order]
    w_o = np.ones(len(y), dtype=np.float64) if w is None else w[order]
    pos_w = w_o * y_o
    chg = np.empty(len(s_o), dtype=bool)
    chg[:-1] = s_o[:-1] != s_o[1:]
    chg[-1] = True
    idx = np.flatnonzero(chg)
    tp = np.cumsum(pos_w)[idx]
    if tp[-1] <= 0.0:
        return float("nan")
    tot = np.cumsum(w_o)[idx]
    rec = tp / tp[-1]
    prec = tp / tot
    return float(np.sum(np.diff(np.concatenate(([0.0], rec))) * prec))


def paired_gene_cluster_bootstrap_auc_diff(
    y: np.ndarray,
    s_new: np.ndarray,
    s_ref: np.ndarray,
    genes: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """gene-clustered paired bootstrap delta auroc resampling whole genes with replacement.

    respects gene-level dependence so variants sharing a gene are never treated as
    independent observations.
    """
    y = np.asarray(y, dtype=np.int32)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_ref = np.asarray(s_ref, dtype=np.float64)
    genes = np.asarray(genes)
    m = ~np.isnan(y) & ~np.isnan(s_new) & ~np.isnan(s_ref)
    y, s_new, s_ref, genes = y[m], s_new[m], s_ref[m], genes[m]
    if len(np.unique(y)) < 2:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    auc_new = _fast_auc(y, s_new)
    auc_ref = _fast_auc(y, s_ref)
    delta = auc_new - auc_ref

    ug = np.unique(genes)
    groups = [np.where(genes == g)[0] for g in ug]
    ng = len(groups)
    rng = np.random.default_rng(seed)
    diffs: List[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, ng, size=ng)
        idx = np.concatenate([groups[i] for i in draw])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(_fast_auc(yy, s_new[idx]) - _fast_auc(yy, s_ref[idx]))

    arr = np.asarray(diffs, dtype=np.float64)
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "auc_new": round(auc_new, 4),
        "auc_ref": round(auc_ref, 4),
        "delta": round(delta, 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "p_value": round(float(max(p_val, 1.0 / (len(arr) + 1))), 5),
        "n_variants": int(len(y)),
        "n_genes": int(ng),
    }


def paired_gene_cluster_bootstrap_metric_diff(
    y: np.ndarray,
    s_new: np.ndarray,
    s_ref: np.ndarray,
    genes: np.ndarray,
    metric: str = "auroc",
    equal_gene_weight: bool = False,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """gene-clustered paired bootstrap for auroc or auprc with optional equal weight per gene.

    resamples whole genes with replacement so variants sharing a gene are never treated
    as independent. when equal_gene_weight=True, each variant in gene g receives weight
    1 / n_g so every unseen gene contributes equally rather than letting 2-3 giant genes
    dominate the pooled metric.
    """
    y = np.asarray(y, dtype=np.int32)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_ref = np.asarray(s_ref, dtype=np.float64)
    genes = np.asarray(genes)
    m = ~np.isnan(s_new) & ~np.isnan(s_ref)
    y, s_new, s_ref, genes = y[m], s_new[m], s_ref[m], genes[m]
    if len(np.unique(y)) < 2:
        return {"val_new": float("nan"), "val_ref": float("nan"), "delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}

    fn = _fast_auc if metric == "auroc" else _fast_ap
    ug = np.unique(genes)
    groups = [np.where(genes == g)[0] for g in ug]
    ng = len(groups)
    w_all = None
    if equal_gene_weight:
        w_all = np.ones(len(y), dtype=np.float64)
        for idx in groups:
            w_all[idx] = 1.0 / len(idx)

    val_new = fn(y, s_new, w_all)
    val_ref = fn(y, s_ref, w_all)
    delta = val_new - val_ref

    rng = np.random.default_rng(seed)
    diffs: List[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, ng, size=ng)
        idx = np.concatenate([groups[i] for i in draw])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        ww = w_all[idx] if w_all is not None else None
        diffs.append(fn(yy, s_new[idx], ww) - fn(yy, s_ref[idx], ww))

    arr = np.asarray(diffs, dtype=np.float64)
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "val_new": round(val_new, 4),
        "val_ref": round(val_ref, 4),
        "delta": round(delta, 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "p_value": round(float(max(p_val, 1.0 / (len(arr) + 1))), 5),
        "n_variants": int(len(y)),
        "n_genes": int(ng),
    }


def paired_within_gene_comparison(
    y_dir: np.ndarray,
    s_new: np.ndarray,
    s_ref: np.ndarray,
    genes: np.ndarray,
    min_per_class: int = 1,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """paired gene-level statistical comparison of within-gene bidirectional aurocs.

    evaluates both models on the exact same bidirectional genes, returning paired
    wilcoxon signed-rank p-value, gene-level bootstrap 95% ci on mean per-gene delta,
    and gene-clustered bootstrap on within-gene demeaned auroc.
    """
    y_dir = np.asarray(y_dir, dtype=np.int32)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_ref = np.asarray(s_ref, dtype=np.float64)
    genes = np.asarray(genes)
    m = ~np.isnan(s_new) & ~np.isnan(s_ref)
    y_dir, s_new, s_ref, genes = y_dir[m], s_new[m], s_ref[m], genes[m]

    a_new, a_ref, g_keep = [], [], []
    dm_y, dm_new, dm_ref, dm_g = [], [], [], []
    for g in np.unique(genes):
        mg = genes == g
        yg = y_dir[mg]
        if int((yg == 1).sum()) < min_per_class or int((yg == 0).sum()) < min_per_class:
            continue
        a_new.append(float(roc_auc_score(yg, s_new[mg])))
        a_ref.append(float(roc_auc_score(yg, s_ref[mg])))
        g_keep.append(g)
        dm_y.append(yg)
        dm_new.append(s_new[mg] - s_new[mg].mean())
        dm_ref.append(s_ref[mg] - s_ref[mg].mean())
        dm_g.append(np.full(len(yg), g))

    if not a_new:
        return {"n_genes": 0, "delta_mean_auroc": float("nan"), "wilcoxon_p": float("nan")}

    arr_n = np.asarray(a_new, dtype=np.float64)
    arr_r = np.asarray(a_ref, dtype=np.float64)
    diff = arr_n - arr_r
    try:
        _, wp = wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
        wp = float(wp)
    except Exception:
        wp = float("nan")

    rng = np.random.default_rng(seed)
    bmeans = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
    p_boot = min(1.0, 2.0 * min(float(np.mean(bmeans <= 0.0)), float(np.mean(bmeans >= 0.0))))

    dm_res = paired_gene_cluster_bootstrap_auc_diff(
        np.concatenate(dm_y),
        np.concatenate(dm_new),
        np.concatenate(dm_ref),
        np.concatenate(dm_g),
        n_boot=min(n_boot, 3000),
        seed=seed + 1,
    )

    return {
        "n_genes": int(len(diff)),
        "mean_new": round(float(arr_n.mean()), 4),
        "mean_ref": round(float(arr_r.mean()), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "ci_low": round(float(np.percentile(bmeans, 2.5)), 4),
        "ci_high": round(float(np.percentile(bmeans, 97.5)), 4),
        "boot_p": round(float(max(p_boot, 1.0 / (n_boot + 1))), 5),
        "wilcoxon_p": round(wp, 5) if not np.isnan(wp) else float("nan"),
        "frac_genes_new_wins": round(float((diff > 0).mean()), 4),
        "frac_genes_ref_wins": round(float((diff < 0).mean()), 4),
        "demeaned_new": dm_res["auc_new"],
        "demeaned_ref": dm_res["auc_ref"],
        "demeaned_delta": dm_res["delta"],
        "demeaned_ci": [dm_res["ci_low"], dm_res["ci_high"]],
        "demeaned_p": dm_res["p_value"],
    }


def evaluate_within_gene_bidirectional(
    y_dir: np.ndarray,
    scores: np.ndarray,
    genes: np.ndarray,
    min_per_class: int = 1,
) -> Dict[str, float]:
    """evaluate pure within-gene gof vs lof separation across bidirectional genes.

    any model relying solely on gene identity or gene-mean embeddings scores
    strictly 0.5000 on every metric here.
    """
    y_dir = np.asarray(y_dir, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    genes = np.asarray(genes)

    valid = ~np.isnan(scores)
    y_dir, scores, genes = y_dir[valid], scores[valid], genes[valid]

    per_gene_aucs: List[float] = []
    per_gene_weights: List[float] = []
    per_gene_ge3: List[float] = []
    per_gene_ge5: List[float] = []
    demeaned_y: List[np.ndarray] = []
    demeaned_s: List[np.ndarray] = []
    gene_details: Dict[str, float] = {}

    for g in np.unique(genes):
        m = genes == g
        yg = y_dir[m]
        sg = scores[m]
        n_gof = int((yg == 1).sum())
        n_lof = int((yg == 0).sum())
        if n_gof < min_per_class or n_lof < min_per_class:
            continue
        a = float(roc_auc_score(yg, sg))
        per_gene_aucs.append(a)
        per_gene_weights.append(float(min(n_gof, n_lof)))
        gene_details[str(g)] = round(a, 4)
        if n_gof >= 3 and n_lof >= 3:
            per_gene_ge3.append(a)
        if n_gof >= 5 and n_lof >= 5:
            per_gene_ge5.append(a)

        # within-gene z-centered / mean-centered score removes 100% of gene offset
        sg_centered = sg - sg.mean()
        demeaned_y.append(yg)
        demeaned_s.append(sg_centered)

    if not per_gene_aucs:
        return {
            "n_bidir_genes": 0,
            "mean_per_gene_auroc": float("nan"),
            "weighted_per_gene_auroc": float("nan"),
            "ge3_mean_per_gene_auroc": float("nan"),
            "ge5_mean_per_gene_auroc": float("nan"),
            "within_gene_demeaned_auroc": float("nan"),
            "wilcoxon_p_vs_0.5": float("nan"),
        }

    arr = np.array(per_gene_aucs, dtype=np.float64)
    w = np.array(per_gene_weights, dtype=np.float64)
    y_dm = np.concatenate(demeaned_y)
    s_dm = np.concatenate(demeaned_s)

    try:
        if np.any(arr != 0.5):
            _, w_p = wilcoxon(arr - 0.5, alternative="greater")
            w_p = float(w_p)
        else:
            w_p = 1.0
    except Exception:
        w_p = float("nan")

    return {
        "n_bidir_genes": int(len(arr)),
        "n_bidir_variants": int(len(y_dm)),
        "mean_per_gene_auroc": round(float(arr.mean()), 4),
        "median_per_gene_auroc": round(float(np.median(arr)), 4),
        "weighted_per_gene_auroc": round(float(np.sum(arr * w) / np.sum(w)), 4),
        "ge3_n_genes": int(len(per_gene_ge3)),
        "ge3_mean_per_gene_auroc": round(float(np.mean(per_gene_ge3)), 4) if per_gene_ge3 else float("nan"),
        "ge5_n_genes": int(len(per_gene_ge5)),
        "ge5_mean_per_gene_auroc": round(float(np.mean(per_gene_ge5)), 4) if per_gene_ge5 else float("nan"),
        "within_gene_demeaned_auroc": round(float(roc_auc_score(y_dm, s_dm)), 4),
        "frac_genes_above_0.5": round(float((arr > 0.5).mean()), 4),
        "wilcoxon_p_vs_0.5": w_p,
        "per_gene": gene_details,
    }


def expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """compute expected calibration error (ece) for binary probabilities."""
    y = np.asarray(y, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - probs[m].mean())
    return float(ece)
