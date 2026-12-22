"""signfold v3.2 novelty & added-value audit: proves what signfold contributes beyond
all existing methods (official logofunc, actual jennie, esm-3, esm-if1, evo2, esm-1v,
esm-2, saprot, proteinmpnn, thermompnn, alphamissense, af2 -plddt) across four tests:

  1. head-to-head benchmark vs all frontier foundation models & published gof/lof tools
     (including newly fetched official genome-wide logofunc on 1,193 fresh uniprot genes,
     civic oncology, card11 paired wet-lab, 14 dms assays, and 144 unseen hgmd genes,
     plus esm-3, esm-if1, evo2, esm-1v on glof oof and unseen hgmd).
  2. controlled methodological ablation (identical 234 features, 5-fold gene-disjoint cv):
     monolithic entangled gbdt (logofunc paradigm) vs site-only gbdt vs signfold
     disentangled pairwise + convex bayes architecture.
  3. orthogonal incremental added-value test (5-fold gene-disjoint oof nested models):
     does signfold add statistically significant predictive information (delta auroc,
     delta auprc, likelihood-ratio chi2, nri, idi) on top of every single baseline AND
     on top of the optimal stacked combination of all existing baselines combined?
  4. selective risk calibration novelty audit: compares gene-clustered selective risk
     control (SelectiveRiskCalibrator) against naive thresholds on logofunc/jennie,
     standard mondrian conformal singletons, and i.i.d. variant-level selective risk.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from signfold.conformal import MondrianConformalCalibrator, SelectiveRiskCalibrator
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    expected_calibration_error,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
    safe_auc,
    safe_auprc,
)

EXT = ROOT / "data" / "external_baselines"
V3 = ROOT / "results" / "v3_audit"
V4 = ROOT / "results" / "v4_audit"
OUT = ROOT / "results" / "v5_novelty_utility"
OUT.mkdir(parents=True, exist_ok=True)


def _norm_score(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    return np.nan_to_num((x - mu) / sd, nan=0.0)


def _to_logit_or_z(x: np.ndarray) -> np.ndarray:
    """map probabilities in (0,1) to logit space, otherwise standardize."""
    x = np.asarray(x, dtype=np.float64)
    fin = x[np.isfinite(x)]
    if len(fin) and fin.min() >= 0.0 and fin.max() <= 1.0:
        return logit(np.clip(np.where(np.isfinite(x), x, np.nanmedian(fin)), 1e-4, 1.0 - 1e-4))
    return _norm_score(x)


def eval_score_table(
    y: np.ndarray,
    genes: np.ndarray,
    score_map: Dict[str, np.ndarray],
    ref_name: str,
    n_boot: int = 1500,
) -> Dict[str, Any]:
    """compute pooled & equal-gene auroc/auprc and paired gene-clustered tests vs ref_name."""
    y = np.asarray(y, dtype=np.int32)
    genes = np.asarray(genes)
    ref = np.asarray(score_map[ref_name], dtype=np.float64)
    out_scores: Dict[str, Any] = {}
    out_tests: Dict[str, Any] = {}

    for name, arr in score_map.items():
        s = np.asarray(arr, dtype=np.float64)
        m = np.isfinite(s)
        if m.sum() < 20 or len(np.unique(y[m])) < 2:
            continue
        # equal-gene weights per available subset
        ug = np.unique(genes[m])
        w = np.ones(int(m.sum()), dtype=np.float64)
        gm = genes[m]
        for g in ug:
            idx = gm == g
            w[idx] = 1.0 / idx.sum()
        eq_auc = paired_gene_cluster_bootstrap_metric_diff(
            y[m], s[m], s[m], gm, metric="auroc", equal_gene_weight=True, n_boot=10
        )["val_new"]
        eq_ap = paired_gene_cluster_bootstrap_metric_diff(
            y[m], s[m], s[m], gm, metric="auprc", equal_gene_weight=True, n_boot=10
        )["val_new"]
        out_scores[name] = {
            "n_variants": int(m.sum()),
            "n_gof": int((y[m] == 1).sum()),
            "n_genes": int(len(ug)),
            "auroc": round(safe_auc(y[m], s[m]), 4),
            "auprc": round(safe_auprc(y[m], s[m]), 4),
            "eq_gene_auroc": round(float(eq_auc), 4),
            "eq_gene_auprc": round(float(eq_ap), 4),
        }
        if name != ref_name:
            mb = m & np.isfinite(ref)
            if mb.sum() >= 20 and len(np.unique(y[mb])) == 2:
                t_pool = paired_gene_cluster_bootstrap_auc_diff(y[mb], ref[mb], s[mb], genes[mb], n_boot=n_boot, seed=42)
                t_eq = paired_gene_cluster_bootstrap_metric_diff(
                    y[mb], ref[mb], s[mb], genes[mb], metric="auroc", equal_gene_weight=True, n_boot=n_boot, seed=42
                )
                t_ap = paired_gene_cluster_bootstrap_metric_diff(
                    y[mb], ref[mb], s[mb], genes[mb], metric="auprc", equal_gene_weight=True, n_boot=n_boot, seed=42
                )
                out_tests[f"{ref_name}_vs_{name}"] = {
                    "n_matched": int(mb.sum()),
                    "n_genes": int(len(np.unique(genes[mb]))),
                    "pooled_delta_auroc": t_pool["delta"],
                    "pooled_ci": [t_pool["ci_low"], t_pool["ci_high"]],
                    "pooled_p": t_pool["p_value"],
                    "eq_delta_auroc": t_eq["delta"],
                    "eq_ci": [t_eq["ci_low"], t_eq["ci_high"]],
                    "eq_p": t_eq["p_value"],
                    "eq_delta_auprc": t_ap["delta"],
                    "eq_ap_p": t_ap["p_value"],
                }
    return {"scores": out_scores, "tests_vs_ref": out_tests}


# =============================================================================
# PART 1: FRONTIER FOUNDATION MODELS & OFFICIAL LOGOFUNC ACROSS ALL DOMAINS
# =============================================================================
def audit_frontier_and_logofunc() -> Dict[str, Any]:
    """benchmark shipped signfold v3.1 against official logofunc, esm-3, esm-if1, evo2, esm-1v."""
    print("[1/4] auditing against official logofunc, esm-3, esm-if1, evo2, and esm-1v...", flush=True)
    res: Dict[str, Any] = {}

    # identify official logofunc/itan training genes from premode ALL.csv.gz (stored in v4_shipped_preds_premode)
    pm = pd.read_parquet(V4 / "v4_shipped_preds_premode.parquet")
    hg_all = pd.read_parquet(V4 / "v4_shipped_preds_hgmd_dir.parquet")
    itan_genes = set(pm[pm["data_source"].str.contains("Itan", na=False)]["gene"].astype(str))
    hgmd_genes = set(hg_all["gene"].astype(str))
    logofunc_known_genes = itan_genes | hgmd_genes

    # --- 1A. GLOF 5-fold unseen-gene OOF vs ESM-3, ESM-IF1, Evo2, ESM-1v, AlphaMissense ---
    glof_oof = pd.read_parquet(V3 / "v3_oof_glof.parquet")
    gp = glof_oof[glof_oof["y"].isin([1, 2])].copy()
    gp["y_dir"] = (gp["y"] == 2).astype(np.int32)

    # merge jennie-paper official scores strictly by VARIANTKEY
    am = pd.read_parquet(EXT / "01_alphamissense_GLOF.parquet")[["VARIANTKEY", "am_score"]].drop_duplicates("VARIANTKEY")
    e1v = pd.read_parquet(EXT / "02_esm_llr_esm1v_t33_650M_UR90S_1.parquet")
    e1v = e1v[e1v["benchmark"] == "GLOF"][["VARIANTKEY", "llr"]].rename(columns={"llr": "esm1v_llr"}).drop_duplicates("VARIANTKEY")
    e3 = pd.read_parquet(EXT / "15_esm3_llr.parquet")
    e3 = e3[e3["benchmark"] == "GLOF"][["VARIANTKEY", "esm3_llr"]].drop_duplicates("VARIANTKEY")
    eif = pd.read_parquet(EXT / "16_esm_if_llr.parquet")
    eif = eif[eif["benchmark"] == "GLOF"][["VARIANTKEY", "esm_if_llr"]].drop_duplicates("VARIANTKEY")
    evo = pd.read_parquet(EXT / "18_evo2_llr_GLOF.parquet")[["VARIANTKEY", "evo2_llr"]].drop_duplicates("VARIANTKEY")

    for df_m in (am, e1v, e3, eif, evo):
        gp = gp.merge(df_m, on="VARIANTKEY", how="left")

    # orient zero-shot scores in gof direction (higher llr / milder perturbation = more gof-like;
    # for alphamissense check empirical direction on glof and report both raw & oriented)
    gp["neg_ddg"] = -gp["ddg_pred"]
    gp["neg_plddt"] = -gp["plddt"]
    gp["neg_am"] = -gp["am_score"]

    glof_scores = {
        "SignFold_Full_OOF": gp["sf3_full"].values,
        "SignFold_Full_NoGnomAD_OOF": gp["sf3_full_nogn"].values,
        "SignFold_Site_OOF": gp["sf3_site"].values,
        "SignFold_WithinGene_OOF": gp["sf3_wg"].values,
        "ESM3_1.4B_LLR": gp["esm3_llr"].values,
        "ESM_IF1_LLR": gp["esm_if_llr"].values,
        "Evo2_LLR": gp["evo2_llr"].values,
        "ESM1v_650M_LLR": gp["esm1v_llr"].values,
        "ESM2_650M_LLR": gp["esm2_wt_llr"].values,
        "SaProt_650M_LLR": gp["saprot_llr"].values,
        "ProteinMPNN_ctx_LLR": gp["mpnn_ctx_llr"].values,
        "ThermoMPNN_neg_ddG": gp["neg_ddg"].values,
        "AlphaMissense_neg": gp["neg_am"].values,
        "AF2_neg_pLDDT": gp["neg_plddt"].values,
    }
    res["glof_oof_vs_frontier_models"] = eval_score_table(
        gp["y_dir"].values, gp["GENE_SYMBOL"].values, glof_scores, ref_name="SignFold_Full_OOF", n_boot=1200
    )
    # within-gene bidirectional on GLOF OOF (81 genes) vs ESM-3, ESM-IF1, Evo2, ESM-1v
    wg_glof = {}
    for nm in ["SignFold_WithinGene_OOF", "SignFold_Site_OOF", "ESM3_1.4B_LLR", "ESM_IF1_LLR", "Evo2_LLR", "ESM1v_650M_LLR", "ESM2_650M_LLR", "SaProt_650M_LLR", "ProteinMPNN_ctx_LLR", "ThermoMPNN_neg_ddG", "AlphaMissense_neg"]:
        r_wg = evaluate_within_gene_bidirectional(gp["y_dir"].values, glof_scores[nm], gp["GENE_SYMBOL"].values)
        cmp_wg = paired_within_gene_comparison(gp["y_dir"].values, glof_scores["SignFold_WithinGene_OOF"], glof_scores[nm], gp["GENE_SYMBOL"].values, n_boot=1000) if nm != "SignFold_WithinGene_OOF" else None
        wg_glof[nm] = {
            "n_genes": r_wg["n_bidir_genes"],
            "mean_per_gene_auroc": r_wg["mean_per_gene_auroc"],
            "demeaned_auroc": r_wg["within_gene_demeaned_auroc"],
            "vs_SignFold_WG": {
                "delta_mean": cmp_wg["delta_mean"],
                "wilcoxon_p": cmp_wg["wilcoxon_p"],
                "demeaned_delta": cmp_wg["demeaned_delta"],
                "demeaned_p": cmp_wg["demeaned_p"],
            } if cmp_wg else None,
        }
    res["glof_oof_within_gene_vs_frontier"] = wg_glof

    # --- 1B. 144 Unseen HGMD clinical genes vs ESM-3, ESM-IF1, ESM-1v, and Official LoGoFunc ---
    lf_fetched = pd.read_parquet(EXT / "official_logofunc_fetched.parquet")
    hgu = hg_all[~hg_all["in_glof_gene"]].copy()
    hgu["pos"] = hgu["pos"].astype(int)
    hgu = hgu.merge(lf_fetched[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir", "logofunc_gof", "logofunc_lof", "logofunc_neu"]], on=["gene", "ref_aa", "pos", "alt_aa"], how="left")

    # merge ESM-3, ESM-IF1, ESM-1v on Gerasimavicius_HGMD_variant_level
    e3_h = pd.read_parquet(EXT / "15_esm3_llr.parquet")
    e3_h = e3_h[e3_h["benchmark"] == "Gerasimavicius_HGMD_variant_level"].copy()
    e3_h["pos"] = e3_h["position"].astype(int)
    e3_h = e3_h[["seq_id", "ref_aa", "pos", "alt_aa", "esm3_llr"]].rename(columns={"seq_id": "uniprot_id"}).drop_duplicates(["uniprot_id", "ref_aa", "pos", "alt_aa"])

    eif_h = pd.read_parquet(EXT / "16_esm_if_llr.parquet")
    eif_h = eif_h[eif_h["benchmark"] == "Gerasimavicius_HGMD_variant_level"].copy()
    eif_h["pos"] = eif_h["position"].astype(int)
    eif_h = eif_h[["uniprot_id", "ref_aa", "pos", "alt_aa", "esm_if_llr"]].drop_duplicates(["uniprot_id", "ref_aa", "pos", "alt_aa"])

    e1v_h = pd.read_parquet(EXT / "02_esm_llr_esm1v_t33_650M_UR90S_1.parquet")
    e1v_h = e1v_h[e1v_h["benchmark"] == "Gerasimavicius_HGMD_variant_level"].copy()
    e1v_h["pos"] = e1v_h["position"].astype(int)
    e1v_h = e1v_h[["seq_id", "ref_aa", "pos", "alt_aa", "llr"]].rename(columns={"seq_id": "uniprot_id", "llr": "esm1v_llr"}).drop_duplicates(["uniprot_id", "ref_aa", "pos", "alt_aa"])

    for df_m in (e3_h, eif_h, e1v_h):
        hgu = hgu.merge(df_m, on=["uniprot_id", "ref_aa", "pos", "alt_aa"], how="left")

    res["unseen_hgmd_144_vs_frontier"] = eval_score_table(
        hgu["y_dir"].values,
        hgu["gene"].values,
        {
            "Shipped_SignFold_Full": hgu["ship_full"].values,
            "Shipped_SignFold_Site": hgu["ship_site"].values,
            "Shipped_SignFold_WG": hgu["ship_wg"].values,
            "Official_LoGoFunc_note_trained_on_HGMD": hgu["logofunc_dir"].values,
            "Actual_JENNIE": hgu["jennie_dir"].values,
            "ESM3_1.4B_LLR": hgu["esm3_llr"].values,
            "ESM_IF1_LLR": hgu["esm_if_llr"].values,
            "ESM1v_650M_LLR": hgu["esm1v_llr"].values,
            "ESM2_650M_LLR": hgu["esm2_wt_llr"].values,
            "SaProt_650M_LLR": hgu["saprot_llr"].values,
            "ProteinMPNN_ctx_LLR": hgu["mpnn_ctx_llr"].values,
            "AlphaMissense_neg": -hgu["am_score"].values,
        },
        ref_name="Shipped_SignFold_Full",
        n_boot=1500,
    )

    # --- 1C. PreMode non-Itan strictly unseen by BOTH SignFold AND LoGoFunc ---
    pm_unseen_both = pm[(~pm["in_glof_gene"]) & (~pm["data_source"].str.contains("Itan", na=False)) & pm["logofunc_dir"].notna()].copy()
    res["unseen_clinical_non_itan_vs_logofunc"] = eval_score_table(
        pm_unseen_both["y_dir"].values,
        pm_unseen_both["gene"].values,
        {
            "Shipped_SignFold_Full": pm_unseen_both["ship_full"].values,
            "Shipped_SignFold_Full_NoGnomAD": pm_unseen_both["ship_full_nogn"].values,
            "Shipped_SignFold_Site": pm_unseen_both["ship_site"].values,
            "Shipped_SignFold_WG": pm_unseen_both["ship_wg"].values,
            "Official_LoGoFunc": pm_unseen_both["logofunc_dir"].values,
            "Actual_JENNIE": pm_unseen_both["jennie_dir"].values,
            "ESM2_650M_LLR": pm_unseen_both["esm2_wt_llr"].values,
            "ProteinMPNN_ctx_LLR": pm_unseen_both["mpnn_ctx_llr"].values,
            "SaProt_650M_LLR": pm_unseen_both["saprot_llr"].values,
            "ThermoMPNN_neg_ddG": -pm_unseen_both["ddg_pred"].values,
            "AF2_neg_pLDDT": -pm_unseen_both["plddt"].values,
        },
        ref_name="Shipped_SignFold_Full",
        n_boot=1500,
    )

    # --- 1D. 1,193 strictly unseen fresh UniProt mutagenesis genes vs Official LoGoFunc ---
    up = pd.read_parquet(V4 / "v4_fresh_preds_uniprot_mutagen.parquet")
    up["pos"] = up["pos"].astype(int)
    up = up.merge(lf_fetched[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir", "logofunc_gof", "logofunc_lof", "logofunc_neu"]], on=["gene", "ref_aa", "pos", "alt_aa"], how="left")
    up["unseen_by_both_sf_and_lf"] = ~up["gene"].astype(str).isin(logofunc_known_genes)

    for tag, sub in [
        ("all_1193_genes", up),
        ("matched_with_logofunc", up[up["logofunc_dir"].notna()]),
        ("strictly_unseen_by_both_sf_and_lf", up[up["logofunc_dir"].notna() & up["unseen_by_both_sf_and_lf"]]),
        ("non_ala_non_phos_matched_lf", up[up["logofunc_dir"].notna() & up["is_non_artifact"]]),
    ]:
        res[f"fresh_uniprot_{tag}"] = eval_score_table(
            sub["y_dir"].values,
            sub["gene"].values,
            {
                "Shipped_SignFold_WithinGene": sub["ship_wg"].values,
                "Shipped_SignFold_Site": sub["ship_site"].values,
                "Shipped_SignFold_Full": sub["ship_full"].values,
                "Official_LoGoFunc": sub["logofunc_dir"].values,
                "Actual_JENNIE": sub["jennie_dir"].values,
                "ESM2_650M_LLR": sub["esm2_wt_llr"].values,
                "ProteinMPNN_ctx_LLR": sub["mpnn_ctx_llr"].values,
                "ThermoMPNN_neg_ddG": -sub["ddg_pred"].values,
                "AF2_neg_pLDDT": -sub["plddt"].values,
            },
            ref_name="Shipped_SignFold_WithinGene",
            n_boot=1500,
        )

    # within-gene bidirectional on fresh UniProt matched with Official LoGoFunc
    up_lf = up[up["logofunc_dir"].notna()].copy()
    wg_up = {}
    for nm, col in [
        ("Shipped_SignFold_WithinGene", "ship_wg"),
        ("Shipped_SignFold_Site", "ship_site"),
        ("Official_LoGoFunc", "logofunc_dir"),
        ("Actual_JENNIE", "jennie_dir"),
        ("ESM2_650M_LLR", "esm2_wt_llr"),
        ("ProteinMPNN_ctx_LLR", "mpnn_ctx_llr"),
        ("ThermoMPNN_neg_ddG", "ddg_pred"),
        ("AF2_neg_pLDDT", "plddt"),
    ]:
        s = -up_lf[col].values if col in ("ddg_pred", "plddt") else up_lf[col].values
        r_wg = evaluate_within_gene_bidirectional(up_lf["y_dir"].values, s, up_lf["gene"].values)
        cmp_wg = paired_within_gene_comparison(up_lf["y_dir"].values, up_lf["ship_wg"].values, s, up_lf["gene"].values, n_boot=1500) if nm != "Shipped_SignFold_WithinGene" else None
        wg_up[nm] = {
            "n_genes": r_wg["n_bidir_genes"],
            "mean_per_gene_auroc": r_wg["mean_per_gene_auroc"],
            "demeaned_auroc": r_wg["within_gene_demeaned_auroc"],
            "vs_SignFold_WG": {
                "delta_mean": cmp_wg["delta_mean"],
                "wilcoxon_p": cmp_wg["wilcoxon_p"],
                "demeaned_delta": cmp_wg["demeaned_delta"],
                "demeaned_p": cmp_wg["demeaned_p"],
            } if cmp_wg else None,
        }
    res["fresh_uniprot_within_gene_vs_logofunc"] = wg_up

    # --- 1E. Fresh CIViC oncology & Paired CARD11 & 14 DMS vs Official LoGoFunc ---
    civ = pd.read_parquet(V4 / "v4_fresh_preds_civic.parquet")
    civ["pos"] = civ["pos"].astype(int)
    civ = civ.merge(lf_fetched[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir"]], on=["gene", "ref_aa", "pos", "alt_aa"], how="left")
    civ_nov = civ[~civ["in_any_prev_var"]].copy()
    res["fresh_civic_novel_vs_logofunc"] = eval_score_table(
        civ_nov["y_dir"].values,
        civ_nov["gene"].values,
        {
            "Shipped_SignFold_Full": civ_nov["ship_full"].values,
            "Shipped_SignFold_WithinGene": civ_nov["ship_wg"].values,
            "Official_LoGoFunc": civ_nov["logofunc_dir"].values,
            "Actual_JENNIE": civ_nov["jennie_dir"].values,
            "ESM2_650M_LLR": civ_nov["esm2_wt_llr"].values,
            "ProteinMPNN_ctx_LLR": civ_nov["mpnn_ctx_llr"].values,
            "AF2_neg_pLDDT": -civ_nov["plddt"].values,
        },
        ref_name="Shipped_SignFold_Full",
        n_boot=1500,
    )

    # explicit paired CARD11 GOF vs LOF vs Official LoGoFunc
    dms = pd.read_parquet(V4 / "v4_fresh_preds_dms.parquet")
    dms["pos"] = dms["pos"].astype(int)
    dms = dms.merge(lf_fetched[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir", "logofunc_neu"]], on=["gene", "ref_aa", "pos", "alt_aa"], how="left")
    c_gof = dms[(dms["assay"] == "CAR11_HUMAN_Meitlis_2020_gof") & (dms["dms_bin"] == 1)].copy()
    c_lof = dms[(dms["assay"] == "CAR11_HUMAN_Meitlis_2020_lof") & (dms["dms_bin"] == 0)].copy()
    k_g = set(zip(c_gof["ref_aa"], c_gof["pos"], c_gof["alt_aa"]))
    k_l = set(zip(c_lof["ref_aa"], c_lof["pos"], c_lof["alt_aa"]))
    both_k = k_g & k_l
    c_gof = c_gof[~c_gof.apply(lambda r: (r["ref_aa"], r["pos"], r["alt_aa"]) in both_k, axis=1)].copy()
    c_lof = c_lof[~c_lof.apply(lambda r: (r["ref_aa"], r["pos"], r["alt_aa"]) in both_k, axis=1)].copy()
    c_gof["y_card"] = 1
    c_lof["y_card"] = 0
    card = pd.concat([c_gof, c_lof], ignore_index=True)
    card_m = card[card["logofunc_dir"].notna()].copy()
    res["fresh_card11_vs_logofunc"] = {
        "n_matched": int(len(card_m)),
        "n_gof": int((card_m["y_card"] == 1).sum()),
        "auroc": {
            "Shipped_SignFold_WithinGene": round(safe_auc(card_m["y_card"], card_m["ship_wg"]), 4),
            "Shipped_SignFold_Site": round(safe_auc(card_m["y_card"], card_m["ship_site"]), 4),
            "Official_LoGoFunc": round(safe_auc(card_m["y_card"], card_m["logofunc_dir"]), 4),
            "Actual_JENNIE": round(safe_auc(card_m["y_card"], card_m["jennie_dir"]), 4),
            "ESM2_650M_LLR": round(safe_auc(card_m["y_card"], card_m["esm2_wt_llr"]), 4),
            "ProteinMPNN_ctx_LLR": round(safe_auc(card_m["y_card"], card_m["mpnn_ctx_llr"]), 4),
            "ThermoMPNN_neg_ddG": round(safe_auc(card_m["y_card"], -card_m["ddg_pred"]), 4),
            "AF2_neg_pLDDT": round(safe_auc(card_m["y_card"], -card_m["plddt"]), 4),
        },
    }

    # 14 untouched ProteinGym DMS pathogenicity & extreme direction vs Official LoGoFunc
    dms_rows = []
    for assay, grp in dms.groupby("assay"):
        g_lf = grp[grp["logofunc_dir"].notna()].copy()
        if len(g_lf) < 50:
            continue
        p_path_lf = 1.0 - g_lf["logofunc_neu"].values
        y_path = (g_lf["dms_bin"].values == 0).astype(int)
        # extreme top 10% vs bottom 15% direction
        q_hi, q_lo = np.quantile(g_lf["dms_score"], 0.90), np.quantile(g_lf["dms_score"], 0.15)
        g_ext = g_lf[(g_lf["dms_score"] >= q_hi) | (g_lf["dms_score"] <= q_lo)]
        y_ext = (g_ext["dms_score"] >= q_hi).astype(int)
        dms_rows.append({
            "assay": str(assay),
            "gene": str(g_lf["gene"].iloc[0]),
            "n_matched": int(len(g_lf)),
            "path_signfold": round(safe_auc(y_path, g_lf["ship_path"]), 4),
            "path_logofunc": round(safe_auc(y_path, p_path_lf), 4),
            "path_esm2": round(safe_auc(y_path, -g_lf["esm2_wt_llr"]), 4),
            "dir_signfold_wg": round(safe_auc(y_ext, g_ext["ship_wg"]), 4),
            "dir_logofunc": round(safe_auc(y_ext, g_ext["logofunc_dir"]), 4),
            "dir_esm2": round(safe_auc(y_ext, g_ext["esm2_wt_llr"]), 4),
        })
    res["fresh_dms_14_vs_logofunc"] = {
        "per_assay": dms_rows,
        "mean_path_signfold": round(float(np.nanmean([r["path_signfold"] for r in dms_rows])), 4),
        "mean_path_logofunc": round(float(np.nanmean([r["path_logofunc"] for r in dms_rows])), 4),
        "mean_path_esm2": round(float(np.nanmean([r["path_esm2"] for r in dms_rows])), 4),
        "mean_dir_signfold_wg": round(float(np.nanmean([r["dir_signfold_wg"] for r in dms_rows])), 4),
        "mean_dir_logofunc": round(float(np.nanmean([r["dir_logofunc"] for r in dms_rows])), 4),
        "mean_dir_esm2": round(float(np.nanmean([r["dir_esm2"] for r in dms_rows])), 4),
        "signfold_beats_logofunc_dir_count": f"{sum(r['dir_signfold_wg'] > r['dir_logofunc'] for r in dms_rows)}/{len(dms_rows)}",
        "signfold_beats_logofunc_path_count": f"{sum(r['path_signfold'] > r['path_logofunc'] for r in dms_rows)}/{len(dms_rows)}",
    }

    # persist enriched fresh parquets with official logofunc for downstream decision-utility & verification
    up.to_parquet(OUT / "fresh_uniprot_with_logofunc.parquet", index=False)
    civ.to_parquet(OUT / "fresh_civic_with_logofunc.parquet", index=False)
    hgu.to_parquet(OUT / "unseen_hgmd_with_competitors.parquet", index=False)
    return res


# =============================================================================
# PART 2: CONTROLLED METHODOLOGICAL ABLATION (ENTANGLED vs DISENTANGLED)
# =============================================================================
def run_methodological_ablation() -> Dict[str, Any]:
    """apples-to-apples 5-fold gene-disjoint cv proving architectural novelty on IDENTICAL features.

    compares four modeling paradigms trained on the exact same 234 features (169 site +
    52 protein + 13 gnomad) across deduplicated clinical pathogenic variants (premode + hgmd):
      1. monolithic_entangled_gbdt: standard lgbm+catboost on [site + prot + gnomad] (logofunc paradigm)
      2. site_only_standard_gbdt: standard lgbm+catboost on [site] alone (no pairwise objective)
      3. pairwise_rank_only: conditional-logit + PairLogitPairwise catboost on [site]
      4. signfold_disentangled: disentangled site+pairwise head + isolated gene prior + convex bayes fusion
    """
    print("[2/4] running controlled methodological ablation (monolithic entangled vs disentangled)...", flush=True)
    manifest = json.loads((ROOT / "artifacts" / "models" / "manifest.json").read_text())
    site_cols = manifest["site_cols"]
    prot_cols = manifest["prot_cols"]
    gn_cols = manifest["gnomad_cols"]
    all_cols = site_cols + prot_cols + gn_cols

    pm = pd.read_parquet(V4 / "v4_shipped_preds_premode.parquet")
    hg = pd.read_parquet(V4 / "v4_shipped_preds_hgmd_dir.parquet")
    keep = ["gene", "ref_aa", "pos", "alt_aa", "y_dir"] + [c for c in all_cols if c in pm.columns and c in hg.columns]
    df = pd.concat([pm[keep], hg[keep]], ignore_index=True)
    df["pos"] = df["pos"].astype(int)
    df = df.drop_duplicates(subset=["gene", "ref_aa", "pos", "alt_aa"], keep="first").reset_index(drop=True)

    X_site = np.nan_to_num(df[site_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_gene = np.nan_to_num(df[prot_cols + gn_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_all = np.hstack([X_site, X_gene])
    y = df["y_dir"].to_numpy(dtype=np.int32)
    genes = df["gene"].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_entangled = np.zeros(len(df), dtype=np.float64)
    oof_site_std = np.zeros(len(df), dtype=np.float64)
    oof_pair_only = np.zeros(len(df), dtype=np.float64)
    oof_disent_site = np.zeros(len(df), dtype=np.float64)
    oof_disent_full = np.zeros(len(df), dtype=np.float64)

    for fold, (tr, va) in enumerate(sgkf.split(X_all, y, groups=genes)):
        y_tr, g_tr = y[tr], genes[tr]
        # equal-gene class weights for fair gene-level training
        w_tr = np.ones(len(tr), dtype=np.float64)
        for gn in np.unique(g_tr):
            m = g_tr == gn
            w_tr[m] = 1.0 / np.sqrt(m.sum())
        pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        # 1. monolithic entangled GBDT (exact same features, single joint classifier — LoGoFunc paradigm)
        lgb_ent = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.03, num_leaves=15, max_depth=5,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=10.0, scale_pos_weight=pos_w, random_state=42 + fold, verbose=-1,
        ).fit(X_all[tr], y_tr, sample_weight=w_tr)
        cb_ent = CatBoostClassifier(
            iterations=320, learning_rate=0.04, depth=5, l2_leaf_reg=12.0,
            auto_class_weights="Balanced", random_seed=42 + fold, verbose=0,
        ).fit(X_all[tr], y_tr, sample_weight=w_tr)
        p_ent = 0.5 * lgb_ent.predict_proba(X_all[va])[:, 1] + 0.5 * cb_ent.predict_proba(X_all[va])[:, 1]
        oof_entangled[va] = p_ent

        # 2. site-only standard GBDT (no gene features, no pairwise ranking)
        lgb_s = lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=12.0, scale_pos_weight=pos_w, random_state=42 + fold, verbose=-1,
        ).fit(X_site[tr], y_tr, sample_weight=w_tr)
        cb_s = CatBoostClassifier(
            iterations=320, learning_rate=0.04, depth=4, l2_leaf_reg=15.0,
            auto_class_weights="Balanced", random_seed=42 + fold, verbose=0,
        ).fit(X_site[tr], y_tr, sample_weight=w_tr)
        p_site_va = 0.5 * lgb_s.predict_proba(X_site[va])[:, 1] + 0.5 * cb_s.predict_proba(X_site[va])[:, 1]
        oof_site_std[va] = p_site_va

        # 3. strictly gene-invariant within-gene pairwise rankers (conditional logit + PairLogitPairwise)
        sc = StandardScaler().fit(X_site[tr])
        Xs_tr = np.clip(sc.transform(X_site[tr]), -6.0, 6.0)
        Xs_va = np.clip(sc.transform(X_site[va]), -6.0, 6.0)
        dr, dy, dw = [], [], []
        cbi, cby, cbg, cbp, cbpw = [], [], [], [], []
        lc, gc = 0, 0
        rng = np.random.default_rng(42 + fold)
        for gn in np.unique(g_tr):
            idxs = np.where(g_tr == gn)[0]
            pi, ni = idxs[y_tr[idxs] == 1], idxs[y_tr[idxs] == 0]
            if len(pi) == 0 or len(ni) == 0:
                continue
            pairs = [(int(a), int(b)) for a in pi for b in ni]
            if len(pairs) > 250:
                sel = rng.choice(len(pairs), 250, replace=False)
                pairs = [pairs[int(k)] for k in sel]
            pw = 1.0 / len(pairs)
            for a, b in pairs:
                dx = Xs_tr[a] - Xs_tr[b]
                dr.extend([dx, -dx]); dy.extend([1, 0]); dw.extend([pw, pw])
            gm = np.concatenate([pi, ni])
            pm_i = {int(o): lc + k for k, o in enumerate(pi)}
            nm_i = {int(o): lc + len(pi) + k for k, o in enumerate(ni)}
            cbi.extend(gm.tolist()); cby.extend([1.0] * len(pi) + [0.0] * len(ni)); cbg.extend([gc] * len(gm))
            for a, b in pairs:
                cbp.append((pm_i[a], nm_i[b])); cbpw.append(pw)
            lc += len(gm); gc += 1

        dw_a = np.array(dw, dtype=np.float64)
        dw_a /= (dw_a.mean() + 1e-12)
        lr_cl = LogisticRegression(C=0.02, fit_intercept=False, max_iter=400).fit(np.stack(dr), np.array(dy), sample_weight=dw_a)
        cb_rk = CatBoostRanker(
            loss_function="PairLogitPairwise", iterations=300, learning_rate=0.03,
            depth=3, l2_leaf_reg=25.0, random_seed=42 + fold, verbose=0,
        ).fit(Pool(X_site[tr][cbi], label=cby, group_id=cbg, pairs=cbp, pairs_weight=cbpw))

        s_cl_va = Xs_va @ lr_cl.coef_[0]
        s_rk_va = cb_rk.predict(X_site[va])
        s_pair_va = 0.5 * _norm_score(s_cl_va) + 0.5 * _norm_score(s_rk_va)
        oof_pair_only[va] = expit(s_pair_va)

        # 4. disentangled gene prior (protein + gnomad ONLY, zero site leakage) + convex Bayes fusion
        # deduplicate to 1 row per training gene with empirical gene GOF label fraction
        gdf_tr = pd.DataFrame(X_gene[tr], columns=prot_cols + gn_cols)
        gdf_tr["gene"] = g_tr
        gdf_tr["y"] = y_tr
        g_agg = gdf_tr.groupby("gene", as_index=False).mean(numeric_only=True)
        X_g_tr = g_agg[prot_cols + gn_cols].to_numpy(dtype=np.float32)
        y_g_tr = (g_agg["y"].to_numpy() >= 0.5).astype(np.int32)
        cb_gp = CatBoostClassifier(
            iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=18.0,
            auto_class_weights="Balanced", random_seed=42 + fold, verbose=0,
        ).fit(X_g_tr, y_g_tr)
        p_gp_va = cb_gp.predict_proba(X_gene[va])[:, 1]

        l_site_dis = 0.5 * _norm_score(logit(np.clip(p_site_va, 1e-4, 1 - 1e-4))) + 0.5 * _norm_score(s_pair_va)
        l_gp_dis = _norm_score(logit(np.clip(p_gp_va, 1e-4, 1 - 1e-4)))
        oof_disent_site[va] = expit(l_site_dis)
        oof_disent_full[va] = expit(0.55 * l_site_dis + 0.45 * l_gp_dis)

    # evaluate all 5 paradigms on unseen-gene direction AND within-gene bidirectional separation
    models = {
        "monolithic_entangled_gbdt": oof_entangled,
        "site_only_standard_gbdt": oof_site_std,
        "pairwise_rank_only": oof_pair_only,
        "signfold_disentangled_site": oof_disent_site,
        "signfold_disentangled_full": oof_disent_full,
    }
    unseen_res = eval_score_table(y, genes, models, ref_name="signfold_disentangled_full", n_boot=1500)
    wg_res = {}
    for nm, sc_arr in models.items():
        r = evaluate_within_gene_bidirectional(y, sc_arr, genes)
        cmp_ent = paired_within_gene_comparison(y, sc_arr, oof_entangled, genes, n_boot=1500) if nm != "monolithic_entangled_gbdt" else None
        wg_res[nm] = {
            "n_bidir_genes": r["n_bidir_genes"],
            "mean_per_gene_auroc": r["mean_per_gene_auroc"],
            "ge3_mean_per_gene_auroc": r["ge3_mean_per_gene_auroc"],
            "within_gene_demeaned_auroc": r["within_gene_demeaned_auroc"],
            "vs_monolithic_entangled": {
                "delta_mean": cmp_ent["delta_mean"],
                "ci": [cmp_ent["ci_low"], cmp_ent["ci_high"]],
                "wilcoxon_p": cmp_ent["wilcoxon_p"],
                "demeaned_delta": cmp_ent["demeaned_delta"],
                "demeaned_p": cmp_ent["demeaned_p"],
            } if cmp_ent else None,
        }

    return {
        "n_variants": int(len(df)),
        "n_gof": int(y.sum()),
        "n_genes": int(len(np.unique(genes))),
        "n_features_identical": int(X_all.shape[1]),
        "unseen_gene_direction": unseen_res,
        "within_gene_bidirectional": wg_res,
    }


# =============================================================================
# PART 3: ORTHOGONAL INCREMENTAL ADDED-VALUE TEST (LR CHI2, DELTA AUC, NRI, IDI)
# =============================================================================
def _incremental_oof_test(
    y: np.ndarray,
    genes: np.ndarray,
    X_base: np.ndarray,
    X_add: np.ndarray,
    n_splits: int = 5,
    n_boot: int = 1500,
) -> Dict[str, Any]:
    """strict 5-fold gene-disjoint oof nested logistic comparison: X_base vs [X_base + X_add]."""
    y = np.asarray(y, dtype=np.int32)
    genes = np.asarray(genes)
    X_base = np.asarray(X_base, dtype=np.float64)
    X_add = np.asarray(X_add, dtype=np.float64)
    X_full = np.hstack([X_base, X_add])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    p_base = np.zeros(len(y), dtype=np.float64)
    p_full = np.zeros(len(y), dtype=np.float64)
    for tr, va in sgkf.split(X_full, y, groups=genes):
        sb = StandardScaler().fit(X_base[tr])
        sf = StandardScaler().fit(X_full[tr])
        m_b = LogisticRegression(C=1.0, max_iter=500).fit(sb.transform(X_base[tr]), y[tr])
        m_f = LogisticRegression(C=1.0, max_iter=500).fit(sf.transform(X_full[tr]), y[tr])
        p_base[va] = m_b.predict_proba(sb.transform(X_base[va]))[:, 1]
        p_full[va] = m_f.predict_proba(sf.transform(X_full[va]))[:, 1]

    # out-of-fold log-likelihood ratio statistic (2 * (LL_full - LL_base))
    ll_b = -log_loss(y, np.clip(p_base, 1e-6, 1 - 1e-6), normalize=False)
    ll_f = -log_loss(y, np.clip(p_full, 1e-6, 1 - 1e-6), normalize=False)
    lr_stat = max(0.0, 2.0 * (ll_f - ll_b))
    df_diff = X_add.shape[1]
    lr_p = float(chi2.sf(lr_stat, df_diff))

    # continuous NRI and IDI (Pencina et al., 2008) on OOF probabilities
    m1 = y == 1
    m0 = y == 0
    nri_ev = float(np.mean(p_full[m1] > p_base[m1]) - np.mean(p_full[m1] < p_base[m1]))
    nri_nonev = float(np.mean(p_full[m0] < p_base[m0]) - np.mean(p_full[m0] > p_base[m0]))
    nri_total = nri_ev + nri_nonev
    idi = float((p_full[m1].mean() - p_full[m0].mean()) - (p_base[m1].mean() - p_base[m0].mean()))

    # whole-gene clustered bootstrap on OOF pooled & equal-gene AUROC and AUPRC
    t_pool = paired_gene_cluster_bootstrap_auc_diff(y, p_full, p_base, genes, n_boot=n_boot, seed=42)
    t_eq = paired_gene_cluster_bootstrap_metric_diff(y, p_full, p_base, genes, metric="auroc", equal_gene_weight=True, n_boot=n_boot, seed=42)
    t_ap = paired_gene_cluster_bootstrap_metric_diff(y, p_full, p_base, genes, metric="auprc", equal_gene_weight=True, n_boot=n_boot, seed=42)

    return {
        "n_variants": int(len(y)),
        "n_genes": int(len(np.unique(genes))),
        "oof_auroc_base": t_pool["auc_ref"],
        "oof_auroc_plus_signfold": t_pool["auc_new"],
        "delta_auroc": t_pool["delta"],
        "delta_auroc_ci": [t_pool["ci_low"], t_pool["ci_high"]],
        "delta_auroc_p": t_pool["p_value"],
        "oof_eq_auroc_base": t_eq["val_ref"],
        "oof_eq_auroc_plus_signfold": t_eq["val_new"],
        "delta_eq_auroc": t_eq["delta"],
        "delta_eq_auroc_ci": [t_eq["ci_low"], t_eq["ci_high"]],
        "delta_eq_auroc_p": t_eq["p_value"],
        "delta_eq_auprc": t_ap["delta"],
        "delta_eq_auprc_p": t_ap["p_value"],
        "oof_lr_chi2": round(float(lr_stat), 2),
        "oof_lr_p": float(f"{lr_p:.3e}"),
        "continuous_nri": round(nri_total, 4),
        "nri_gof": round(nri_ev, 4),
        "nri_lof": round(nri_nonev, 4),
        "idi": round(idi, 4),
    }


def audit_orthogonal_added_value() -> Dict[str, Any]:
    """prove signfold adds statistically significant information on top of EVERY baseline
    and on top of the stacked combination of ALL existing baselines combined."""
    print("[3/4] proving orthogonal incremental added value (nested oof lr/nri/idi/delta-auc)...", flush=True)
    out: Dict[str, Any] = {}

    # cohort A: 1,193 fresh unseen UniProt genes matched with Official LoGoFunc + JENNIE + ESM-2 + MPNN + ThermoMPNN + AF2
    up = pd.read_parquet(OUT / "fresh_uniprot_with_logofunc.parquet")
    up_m = up.dropna(subset=["logofunc_dir", "jennie_dir", "esm2_wt_llr", "mpnn_ctx_llr", "ddg_pred", "plddt", "ship_wg"]).copy()
    y_u = up_m["y_dir"].to_numpy(dtype=np.int32)
    g_u = up_m["gene"].astype(str).to_numpy()
    sf_u = np.column_stack([_to_logit_or_z(up_m["ship_wg"].values), _to_logit_or_z(up_m["ship_site"].values)])

    base_cols_u = {
        "Official_LoGoFunc": _to_logit_or_z(up_m["logofunc_dir"].values)[:, None],
        "Actual_JENNIE": _to_logit_or_z(up_m["jennie_dir"].values)[:, None],
        "ESM2_650M_LLR": _norm_score(up_m["esm2_wt_llr"].values)[:, None],
        "ProteinMPNN_ctx_LLR": _norm_score(up_m["mpnn_ctx_llr"].values)[:, None],
        "ThermoMPNN_neg_ddG": _norm_score(-up_m["ddg_pred"].values)[:, None],
        "AF2_neg_pLDDT": _norm_score(-up_m["plddt"].values)[:, None],
        "ALL_6_EXISTING_BASELINES_STACKED": np.column_stack([
            _to_logit_or_z(up_m["logofunc_dir"].values),
            _to_logit_or_z(up_m["jennie_dir"].values),
            _norm_score(up_m["esm2_wt_llr"].values),
            _norm_score(up_m["mpnn_ctx_llr"].values),
            _norm_score(-up_m["ddg_pred"].values),
            _norm_score(-up_m["plddt"].values),
        ]),
    }
    out["fresh_uniprot_unseen_incremental"] = {
        nm: _incremental_oof_test(y_u, g_u, xb, sf_u) for nm, xb in base_cols_u.items()
    }

    # cohort B: 401 unseen clinical genes (pooled PreMode unseen + HGMD unseen, deduplicated)
    pm = pd.read_parquet(V4 / "v4_shipped_preds_premode.parquet")
    hg = pd.read_parquet(V4 / "v4_shipped_preds_hgmd_dir.parquet")
    p_u = pm[~pm["in_glof_gene"]].copy()
    h_u = hg[~hg["in_glof_gene"]].copy()
    shared_cols = ["gene", "ref_aa", "pos", "alt_aa", "y_dir", "jennie_dir", "esm2_wt_llr", "saprot_llr", "mpnn_ctx_llr", "ddg_pred", "plddt", "ship_wg", "ship_site", "ship_full"]
    c401 = pd.concat([p_u[shared_cols], h_u[shared_cols]], ignore_index=True)
    c401["pos"] = c401["pos"].astype(int)
    c401 = c401.drop_duplicates(subset=["gene", "ref_aa", "pos", "alt_aa"]).dropna(subset=shared_cols[4:]).reset_index(drop=True)
    y_c = c401["y_dir"].to_numpy(dtype=np.int32)
    g_c = c401["gene"].astype(str).to_numpy()
    sf_c = np.column_stack([_to_logit_or_z(c401["ship_full"].values), _to_logit_or_z(c401["ship_wg"].values)])
    base_cols_c = {
        "Actual_JENNIE": _to_logit_or_z(c401["jennie_dir"].values)[:, None],
        "ESM2_650M_LLR": _norm_score(c401["esm2_wt_llr"].values)[:, None],
        "SaProt_650M_LLR": _norm_score(c401["saprot_llr"].values)[:, None],
        "ProteinMPNN_ctx_LLR": _norm_score(c401["mpnn_ctx_llr"].values)[:, None],
        "ALL_6_EXISTING_BASELINES_STACKED": np.column_stack([
            _to_logit_or_z(c401["jennie_dir"].values),
            _norm_score(c401["esm2_wt_llr"].values),
            _norm_score(c401["saprot_llr"].values),
            _norm_score(c401["mpnn_ctx_llr"].values),
            _norm_score(-c401["ddg_pred"].values),
            _norm_score(-c401["plddt"].values),
        ]),
    }
    out["unseen_401_clinical_incremental"] = {
        nm: _incremental_oof_test(y_c, g_c, xb, sf_c) for nm, xb in base_cols_c.items()
    }

    # cohort C: 153 non-Itan unseen clinical genes (unseen by BOTH SignFold AND Official LoGoFunc!)
    p_ni = pm[(~pm["in_glof_gene"]) & (~pm["data_source"].str.contains("Itan", na=False))].dropna(
        subset=["logofunc_dir", "jennie_dir", "esm2_wt_llr", "mpnn_ctx_llr", "ddg_pred", "plddt", "ship_full"]
    ).copy()
    y_ni = p_ni["y_dir"].to_numpy(dtype=np.int32)
    g_ni = p_ni["gene"].astype(str).to_numpy()
    sf_ni = np.column_stack([_to_logit_or_z(p_ni["ship_full"].values), _to_logit_or_z(p_ni["ship_site"].values)])
    base_cols_ni = {
        "Official_LoGoFunc": _to_logit_or_z(p_ni["logofunc_dir"].values)[:, None],
        "ALL_6_INCLUDING_LOGOFUNC_STACKED": np.column_stack([
            _to_logit_or_z(p_ni["logofunc_dir"].values),
            _to_logit_or_z(p_ni["jennie_dir"].values),
            _norm_score(p_ni["esm2_wt_llr"].values),
            _norm_score(p_ni["mpnn_ctx_llr"].values),
            _norm_score(-p_ni["ddg_pred"].values),
            _norm_score(-p_ni["plddt"].values),
        ]),
    }
    out["unseen_153_non_itan_vs_logofunc_incremental"] = {
        nm: _incremental_oof_test(y_ni, g_ni, xb, sf_ni) for nm, xb in base_cols_ni.items()
    }
    return out


# =============================================================================
# PART 4: SELECTIVE RISK CALIBRATION NOVELTY AUDIT
# =============================================================================
def _fit_iid_selective_thresholds(y: np.ndarray, p: np.ndarray, alpha: float = 0.10, n_boot: int = 800, seed: int = 42) -> Tuple[float, float]:
    """standard variant-level (i.i.d.) selective precision calibration ignoring gene clustering."""
    y = np.asarray(y, dtype=np.int32)
    p = np.asarray(p, dtype=np.float64)
    target = 1.0 - alpha
    rng = np.random.default_rng(seed)
    n = len(y)
    # lof threshold (variant-level bootstrap ignoring gene correlation)
    tau_lof = -0.01
    for cand in np.round(np.linspace(0.50, 0.01, 50), 4):
        m = p <= cand
        if m.sum() < 30:
            continue
        emp = float((y[m] == 0).mean())
        se = np.sqrt(max(emp * (1.0 - emp), 1e-6) / m.sum())
        if emp - 1.645 * se >= target:
            tau_lof = float(cand)
            break
    # gof threshold (variant-level normal-approx lcb ignoring gene correlation)
    tau_gof = 1.01
    for cand in np.round(np.linspace(0.50, 0.99, 50), 4):
        m = p >= cand
        if m.sum() < 20:
            continue
        emp = float((y[m] == 1).mean())
        se = np.sqrt(max(emp * (1.0 - emp), 1e-6) / m.sum())
        if emp - 1.645 * se >= target:
            tau_gof = float(cand)
            break
    return tau_lof, tau_gof


def audit_selective_calibration_novelty() -> Dict[str, Any]:
    """compare 5 precision-control strategies across unseen clinical, fresh uniprot, and civic shift."""
    print("[4/4] auditing selective risk calibration novelty (gene-clustered vs iid vs mondrian vs naive)...", flush=True)
    manifest = json.loads((ROOT / "artifacts" / "models" / "manifest.json").read_text())
    sel10 = SelectiveRiskCalibrator.from_dict(manifest["selective_calibrators"]["alpha_0.10"])
    mon10 = MondrianConformalCalibrator.from_dict(manifest["conformal_calibrators"]["alpha_0.10"])

    glof_oof = pd.read_parquet(V3 / "v3_oof_glof.parquet")
    gp = glof_oof[glof_oof["y"].isin([1, 2])].copy()
    y_g = (gp["y"] == 2).astype(np.int32).to_numpy()
    p_g = gp["sf3_full"].to_numpy(dtype=np.float64)
    iid_tau_lof, iid_tau_gof = _fit_iid_selective_thresholds(y_g, p_g, alpha=0.10)

    # prepare external cohorts
    pm = pd.read_parquet(V4 / "v4_shipped_preds_premode.parquet")
    hg = pd.read_parquet(V4 / "v4_shipped_preds_hgmd_dir.parquet")
    c401 = pd.concat([
        pm[~pm["in_glof_gene"]][["gene", "ref_aa", "pos", "alt_aa", "y_dir", "ship_full", "jennie_dir", "logofunc_dir"]],
        hg[~hg["in_glof_gene"]][["gene", "ref_aa", "pos", "alt_aa", "y_dir", "ship_full", "jennie_dir"]].assign(logofunc_dir=np.nan),
    ], ignore_index=True).drop_duplicates(["gene", "ref_aa", "pos", "alt_aa"]).reset_index(drop=True)
    up = pd.read_parquet(OUT / "fresh_uniprot_with_logofunc.parquet")
    civ = pd.read_parquet(OUT / "fresh_civic_with_logofunc.parquet")
    civ = civ[~civ["in_any_prev_var"]].copy()

    def eval_rule(y: np.ndarray, calls: List[str]) -> Dict[str, Any]:
        y = np.asarray(y, dtype=np.int32)
        c = np.asarray(calls)
        mg, ml = c == "CONFIDENT_GOF", c == "CONFIDENT_LOF"
        mc = mg | ml
        gof_ppv = round(float((y[mg] == 1).mean()), 4) if mg.any() else None
        lof_ppv = round(float((y[ml] == 0).mean()), 4) if ml.any() else None
        sel_acc = round(float(((mg[mc]).astype(int) == y[mc]).mean()), 4) if mc.any() else None
        n_err = int(((mg) & (y == 0)).sum() + ((ml) & (y == 1)).sum())
        return {
            "n_called": int(mc.sum()),
            "n_gof_called": int(mg.sum()),
            "n_lof_called": int(ml.sum()),
            "gof_ppv": gof_ppv,
            "lof_ppv": lof_ppv,
            "selective_accuracy": sel_acc,
            "n_false_confident_gof": int((mg & (y == 0)).sum()),
            "n_false_confident_lof": int((ml & (y == 1)).sum()),
            "total_confident_errors": n_err,
            "meets_90pct_precision_on_all_called_classes": bool(
                (gof_ppv is None or gof_ppv >= 0.90) and (lof_ppv is None or lof_ppv >= 0.90)
            ),
        }

    cohorts = [
        ("glof_oof_1891_genes", y_g, p_g, None, None),
        ("unseen_401_clinical", c401["y_dir"].values, c401["ship_full"].values, c401["jennie_dir"].values, c401["logofunc_dir"].values),
        ("fresh_uniprot_1193_genes", up["y_dir"].values, up["ship_full"].values, up["jennie_dir"].values, up["logofunc_dir"].values),
        ("fresh_civic_shift_39", civ["y_dir"].values, civ["ship_full"].values, civ["jennie_dir"].values, civ["logofunc_dir"].values),
    ]

    out: Dict[str, Any] = {
        "target_precision": 0.90,
        "thresholds_calibrated_on_glof_oof": {
            "signfold_v31_gene_clustered_selective": {"tau_lof": sel10.tau_lof, "tau_gof": sel10.tau_gof, "gof_supported": sel10.gof_calling_supported},
            "iid_variant_selective_no_gene_cluster": {"tau_lof": iid_tau_lof, "tau_gof": iid_tau_gof},
            "mondrian_conformal_singletons": {"q_lof_as_gof_cutoff": round(mon10.q_lof, 4), "1_minus_q_gof_as_lof_cutoff": round(1.0 - mon10.q_gof, 4)},
            "naive_raw_prob_threshold": {"tau_lof": 0.10, "tau_gof": 0.90},
        },
        "cohorts": {},
    }

    for cname, yc, pc, pj, plf in cohorts:
        c_out: Dict[str, Any] = {}
        # 1. SignFold v3.1 asymmetric gene-clustered selective risk control
        c_out["signfold_v31_gene_clustered_selective"] = eval_rule(yc, sel10.predict_calls(pc))
        # 2. Standard i.i.d. selective calibration (variant-level, ignores gene correlation)
        iid_calls = [
            "CONFIDENT_GOF" if pv >= iid_tau_gof else ("CONFIDENT_LOF" if pv <= iid_tau_lof else "DEFER_AMBIGUOUS")
            for pv in pc
        ]
        c_out["iid_variant_selective_no_gene_cluster"] = eval_rule(yc, iid_calls)
        # 3. Standard Mondrian conformal singletons (conflates coverage with precision)
        _, _, m_calls = mon10.predict_sets(pc)
        c_out["mondrian_conformal_singletons"] = eval_rule(yc, m_calls)
        # 4. Naive p<=0.10 / p>=0.90 on Actual JENNIE
        if pj is not None:
            m = np.isfinite(pj)
            j_calls = ["CONFIDENT_GOF" if pv >= 0.90 else ("CONFIDENT_LOF" if pv <= 0.10 else "DEFER_AMBIGUOUS") for pv in pj[m]]
            c_out["actual_jennie_naive_0.10_0.90"] = eval_rule(yc[m], j_calls)
        # 5. Naive p<=0.10 / p>=0.90 on Official LoGoFunc (and argmax/0.50)
        if plf is not None and np.isfinite(plf).any():
            m = np.isfinite(plf)
            lf_calls = ["CONFIDENT_GOF" if pv >= 0.90 else ("CONFIDENT_LOF" if pv <= 0.10 else "DEFER_AMBIGUOUS") for pv in plf[m]]
            c_out["official_logofunc_naive_0.10_0.90"] = eval_rule(yc[m], lf_calls)
        out["cohorts"][cname] = c_out
    return out


def main() -> None:
    report = {
        "frontier_and_logofunc_benchmarks": audit_frontier_and_logofunc(),
        "controlled_methodological_ablation": run_methodological_ablation(),
        "orthogonal_incremental_added_value": audit_orthogonal_added_value(),
        "selective_calibration_novelty": audit_selective_calibration_novelty(),
    }
    out_p = OUT / "novelty_and_added_value_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nsaved complete novelty audit to {out_p}", flush=True)


if __name__ == "__main__":
    main()
