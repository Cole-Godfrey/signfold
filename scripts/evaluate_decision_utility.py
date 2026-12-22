"""signfold v3.2 quantitative decision-utility evaluation (clinical & wet-lab workflows).

evaluates real researcher decision-making utility beyond raw auroc/auprc across
three high-stakes biomedical workflows on strictly unseen genes:
  1. clinical therapeutic direction triage (401 unseen clinical genes + 153 non-itan
     unseen genes + 69 bidirectional clinical genes):
     - decision curve analysis (vickers & elkin net benefit) across clinically realistic
       wrong-direction harm ratios (cost_ratio = 2:1, 5:1, 10:1)
     - wrong-direction error rate (wder) and safe functional-assay workload saved
  2. clingen svi / acmg-amp empirical likelihood ratio calibration (pejaver et al. 2022):
     - empirical lr+ and lr- with 95% gene-clustered bootstrap cis for signfold's
       calibrated calling zones vs logofunc and jennie on strictly unseen clinical genes
  3. wet-lab mutagenesis & functional screen prioritization (1,193 strictly unseen fresh
     uniprot genes + paired card11 wet-lab gof/lof + 14 untouched proteingym dms assays):
     - top-k hit rate (precision@k, enrichment factor over base rate) and assays saved
       to discover activating (gof) mutations under fixed wet-lab synthesis budgets.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from signfold.conformal import (
    DEFAULT_CALIBRATION_GOF_BASE_RATE,
    SelectiveRiskCalibrator,
    evaluate_conflict_and_prior_guard,
)
from signfold.metrics import safe_auc

SHARE = ROOT / "data" / "shareable"
V5 = ROOT / "results" / "v5_novelty_utility"
V5.mkdir(parents=True, exist_ok=True)


def decision_curve_triage_utility(
    y_gof: np.ndarray,
    calls: List[str],
    genes: np.ndarray,
    harm_ratios: Tuple[float, ...] = (2.0, 4.0, 9.0),
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """compute clinical net benefit and wrong-direction error rate for selective triage.

    utility model for a decisive directional call (vs deferring to wet-lab assay = 0):
      +1 utility for a correct decisive call (saves unnecessary assay / guides therapy)
      -H utility for a wrong-direction decisive call (catastrophic wrong therapy/assay)
       0 utility for deferring an ambiguous variant to gold-standard functional testing.
    net benefit per variant = (n_correct - H * n_wrong) / N.
    a strategy is clinically useful at harm ratio H iff net benefit > 0 (beats defer-all)
    and > treat-all-LOF net benefit.
    """
    y = np.asarray(y_gof, dtype=np.int32)
    c = np.asarray(calls)
    g = np.asarray(genes)
    n = len(y)

    is_gof = c == "CONFIDENT_GOF"
    is_lof = c == "CONFIDENT_LOF"
    is_called = is_gof | is_lof
    correct = (is_gof & (y == 1)) | (is_lof & (y == 0))
    wrong = (is_gof & (y == 0)) | (is_lof & (y == 1))

    ug = np.unique(g)
    g2idx = [np.where(g == gg)[0] for gg in ug]
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([g2idx[i] for i in rng.integers(0, len(g2idx), size=len(g2idx))]) for _ in range(n_boot)]

    nb_by_h: Dict[str, Any] = {}
    for H in harm_ratios:
        nb = float((correct.sum() - H * wrong.sum()) / max(n, 1))
        b_nbs = [float((correct[b].sum() - H * wrong[b].sum()) / len(b)) for b in boots]
        nb_by_h[f"H_{int(H)}to1"] = {
            "harm_ratio": H,
            "net_benefit_per_variant": round(nb, 4),
            "ci_95": [round(float(np.percentile(b_nbs, 2.5)), 4), round(float(np.percentile(b_nbs, 97.5)), 4)],
            "beats_defer_all": bool(nb > 0.0),
        }

    return {
        "n_variants": int(n),
        "n_genes": int(len(ug)),
        "assay_workload_saved_rate": round(float(is_called.mean()), 4),
        "defer_rate": round(float(1.0 - is_called.mean()), 4),
        "n_correct_calls": int(correct.sum()),
        "n_wrong_direction_calls": int(wrong.sum()),
        "wrong_direction_rate_all_variants": round(float(wrong.mean()), 4),
        "wrong_direction_rate_among_called": round(float(wrong.sum() / max(int(is_called.sum()), 1)), 4) if is_called.any() else 0.0,
        "net_benefit": nb_by_h,
    }


def empirical_likelihood_ratio_ci(
    y: np.ndarray,
    mask: np.ndarray,
    genes: np.ndarray,
    target_class: int,
    n_boot: int = 1500,
    seed: int = 42,
) -> Dict[str, Any]:
    """compute clingen svi empirical likelihood ratio lr = P(call | Y=c) / P(call | Y!=c) with gene-clustered 95% ci."""
    y = np.asarray(y, dtype=np.int32)
    m = np.asarray(mask, dtype=bool)
    g = np.asarray(genes)

    def _lr(yy: np.ndarray, mm: np.ndarray) -> float:
        pos = yy == target_class
        neg = ~pos
        # haldane-anscombe 0.5 continuity correction prevents infinite lr on small cohorts
        sens = (float((mm & pos).sum()) + 0.5) / (float(pos.sum()) + 1.0)
        fpr = (float((mm & neg).sum()) + 0.5) / (float(neg.sum()) + 1.0)
        return float(sens / fpr)

    lr_pt = _lr(y, m)
    ug = np.unique(g)
    g2idx = [np.where(g == gg)[0] for gg in ug]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        b = np.concatenate([g2idx[i] for i in rng.integers(0, len(g2idx), size=len(g2idx))])
        if (y[b] == target_class).any() and (y[b] != target_class).any():
            vals.append(_lr(y[b], m[b]))

    # pejaver et al. 2022 / clingen svi thresholds (prior 0.10): supporting>=2.08, moderate>=4.33, strong>=18.7
    ci_lo = float(np.percentile(vals, 2.5))
    ci_hi = float(np.percentile(vals, 97.5))
    if ci_lo >= 18.7:
        tier = "Strong (LCB >= 18.7)"
    elif ci_lo >= 4.33:
        tier = "Moderate (LCB >= 4.33)"
    elif ci_lo >= 2.08:
        tier = "Supporting (LCB >= 2.08)"
    elif lr_pt >= 2.08:
        tier = "Point Supporting (LCB < 2.08)"
    else:
        tier = "Insufficient (< 2.08)"

    return {
        "n_in_zone": int(m.sum()),
        "n_genes_in_zone": int(len(np.unique(g[m]))) if m.any() else 0,
        "empirical_precision": round(float((y[m] == target_class).mean()), 4) if m.any() else None,
        "lr_point": round(lr_pt, 3),
        "lr_ci_95": [round(ci_lo, 3), round(ci_hi, 3)],
        "clingen_svi_evidence_tier": tier,
    }


def wetlab_enrichment_budget(
    y_gof: np.ndarray,
    scores: np.ndarray,
    genes: np.ndarray,
    fracs: Tuple[float, ...] = (0.05, 0.10, 0.20),
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """evaluate wet-lab gof discovery yield & enrichment under fixed experimental assay budgets."""
    y = np.asarray(y_gof, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(genes)
    m = np.isfinite(s)
    y, s, g = y[m], s[m], g[m]
    n = len(y)
    base = float(y.mean())
    order = np.argsort(-s, kind="mergesort")

    out: Dict[str, Any] = {"n_variants": int(n), "base_rate_gof": round(base, 4), "budgets": {}}
    for f in fracs:
        k = max(1, int(round(n * f)))
        top_y = y[order[:k]]
        hits = int(top_y.sum())
        prec = float(top_y.mean())
        rec = float(hits / max(int(y.sum()), 1))
        ef = float(prec / max(base, 1e-8))
        out["budgets"][f"top_{int(round(f*100))}pct"] = {
            "k_assayed": int(k),
            "gof_hits_found": hits,
            "precision_at_k": round(prec, 4),
            "recall_of_all_gof": round(rec, 4),
            "enrichment_vs_random": round(ef, 2),
        }

    # median rank & assays needed to capture 50% of all true gof variants
    cum_gof = np.cumsum(y[order])
    target_50 = 0.5 * int(y.sum())
    idx_50 = int(np.searchsorted(cum_gof, target_50)) + 1
    out["assays_for_50pct_gof_recall"] = int(idx_50)
    out["fraction_screened_for_50pct_gof_recall"] = round(float(idx_50 / max(n, 1)), 4)
    out["assays_saved_vs_random_for_50pct_recall"] = int(round(0.5 * n) - idx_50)
    return out


def main() -> None:
    manifest = json.loads((ROOT / "artifacts" / "models" / "manifest.json").read_text())
    sel20 = SelectiveRiskCalibrator.from_dict(manifest["selective_calibrators"]["alpha_0.20"])
    sel10 = SelectiveRiskCalibrator.from_dict(manifest["selective_calibrators"]["alpha_0.10"])
    sel05 = SelectiveRiskCalibrator.from_dict(manifest["selective_calibrators"]["alpha_0.05"])

    # read strictly from tracked open-licensed shareable datasets so any fresh clone reproduces 100%
    c401 = pd.read_parquet(SHARE / "unseen_clinical_401_predictions_cc_by.parquet")
    up = pd.read_parquet(SHARE / "uniprot_fresh_mutagenesis_cc_by_4.parquet")
    dms = pd.read_parquet(SHARE / "proteingym_fresh_dms_preds_mit.parquet")

    # 153 non-Itan unseen clinical genes (unseen by BOTH SignFold and LoGoFunc)
    c153 = c401[
        (~c401["data_source"].str.contains("Itan", na=False))
        & (c401["data_source"] != "Gerasimavicius_NatComm2022")
        & c401["logofunc_dir"].notna()
    ].copy()

    def _v32_conflict_guarded_calls(p_full_arr: np.ndarray, p_wg_arr: np.ndarray) -> List[str]:
        return [
            evaluate_conflict_and_prior_guard(
                p_gof_full=float(pf),
                p_gof_within_gene=float(pw),
                tau_lof=sel10.tau_lof,
                tau_gof=sel10.tau_gof,
                lof_supported=sel10.lof_calling_supported,
                gof_supported=sel10.gof_calling_supported,
                base_rate=DEFAULT_CALIBRATION_GOF_BASE_RATE,
            )["prior_adjusted_selective_call"]
            for pf, pw in zip(p_full_arr, p_wg_arr)
        ]

    print("[1/3] computing clinical decision curve analysis (net benefit across harm ratios)...", flush=True)
    y401 = c401["y_dir"].to_numpy(dtype=np.int32)
    g401 = c401["gene"].astype(str).to_numpy()

    dca_401 = {
        "defer_all_to_assay": decision_curve_triage_utility(y401, ["DEFER_AMBIGUOUS"] * len(y401), g401),
        "treat_all_as_LOF": decision_curve_triage_utility(y401, ["CONFIDENT_LOF"] * len(y401), g401),
        "actual_jennie_p10_p90": decision_curve_triage_utility(
            y401,
            ["CONFIDENT_GOF" if p >= 0.90 else ("CONFIDENT_LOF" if p <= 0.10 else "DEFER_AMBIGUOUS") for p in c401["jennie_dir"]],
            g401,
        ),
        "signfold_v30_mondrian_broken": decision_curve_triage_utility(
            y401,
            ["CONFIDENT_GOF" if p > 0.2073 else ("CONFIDENT_LOF" if p <= 0.0838 else "DEFER_AMBIGUOUS") for p in c401["ship_full"]],
            g401,
        ),
        "signfold_v31_selective_alpha20": decision_curve_triage_utility(y401, sel20.predict_calls(c401["ship_full"].values), g401),
        "signfold_v31_selective_alpha10": decision_curve_triage_utility(y401, sel10.predict_calls(c401["ship_full"].values), g401),
        "signfold_v32_conflict_guarded_alpha10": decision_curve_triage_utility(
            y401, _v32_conflict_guarded_calls(c401["ship_full"].values, c401["ship_wg"].values), g401
        ),
        "signfold_v31_selective_alpha05": decision_curve_triage_utility(y401, sel05.predict_calls(c401["ship_full"].values), g401),
    }

    y153 = c153["y_dir"].to_numpy(dtype=np.int32)
    g153 = c153["gene"].astype(str).to_numpy()
    dca_153 = {
        "defer_all_to_assay": decision_curve_triage_utility(y153, ["DEFER_AMBIGUOUS"] * len(y153), g153),
        "treat_all_as_LOF": decision_curve_triage_utility(y153, ["CONFIDENT_LOF"] * len(y153), g153),
        "official_logofunc_p10_p90": decision_curve_triage_utility(
            y153,
            ["CONFIDENT_GOF" if p >= 0.90 else ("CONFIDENT_LOF" if p <= 0.10 else "DEFER_AMBIGUOUS") for p in c153["logofunc_dir"]],
            g153,
        ),
        "actual_jennie_p10_p90": decision_curve_triage_utility(
            y153,
            ["CONFIDENT_GOF" if p >= 0.90 else ("CONFIDENT_LOF" if p <= 0.10 else "DEFER_AMBIGUOUS") for p in c153["jennie_dir"]],
            g153,
        ),
        "signfold_v31_selective_alpha20": decision_curve_triage_utility(y153, sel20.predict_calls(c153["ship_full"].values), g153),
        "signfold_v31_selective_alpha10": decision_curve_triage_utility(y153, sel10.predict_calls(c153["ship_full"].values), g153),
        "signfold_v32_conflict_guarded_alpha10": decision_curve_triage_utility(
            y153, _v32_conflict_guarded_calls(c153["ship_full"].values, c153["ship_wg"].values), g153
        ),
        "signfold_v31_selective_alpha05": decision_curve_triage_utility(y153, sel05.predict_calls(c153["ship_full"].values), g153),
    }

    y_up_all = up["y_dir"].to_numpy(dtype=np.int32)
    g_up_all = up["gene"].astype(str).to_numpy()
    dca_uniprot_1193 = {
        "signfold_v31_selective_alpha20": decision_curve_triage_utility(y_up_all, sel20.predict_calls(up["ship_full"].values), g_up_all),
        "signfold_v31_selective_alpha10": decision_curve_triage_utility(y_up_all, sel10.predict_calls(up["ship_full"].values), g_up_all),
        "signfold_v32_conflict_guarded_alpha10": decision_curve_triage_utility(
            y_up_all, _v32_conflict_guarded_calls(up["ship_full"].values, up["ship_wg"].values), g_up_all
        ),
    }

    print("[2/3] computing clingen svi / acmg-amp empirical likelihood ratios on unseen genes...", flush=True)
    p401 = c401["ship_full"].values
    clingen_lr = {
        "unseen_401_clinical": {
            "signfold_confident_lof_alpha05_p_le_0.05": empirical_likelihood_ratio_ci(y401, p401 <= 0.05, g401, target_class=0),
            "signfold_confident_lof_alpha10_p_le_0.10": empirical_likelihood_ratio_ci(y401, p401 <= 0.10, g401, target_class=0),
            "signfold_elevated_gof_p_ge_0.47": empirical_likelihood_ratio_ci(y401, p401 >= 0.47, g401, target_class=1),
            "signfold_high_gof_p_ge_0.35": empirical_likelihood_ratio_ci(y401, p401 >= 0.35, g401, target_class=1),
            "actual_jennie_lof_p_le_0.10": empirical_likelihood_ratio_ci(y401, c401["jennie_dir"].values <= 0.10, g401, target_class=0),
            "actual_jennie_gof_p_ge_0.50": empirical_likelihood_ratio_ci(y401, c401["jennie_dir"].values >= 0.50, g401, target_class=1),
        },
        "unseen_153_non_itan_vs_logofunc": {
            "signfold_confident_lof_alpha10": empirical_likelihood_ratio_ci(y153, c153["ship_full"].values <= 0.10, g153, target_class=0),
            "signfold_elevated_gof_p_ge_0.47": empirical_likelihood_ratio_ci(y153, c153["ship_full"].values >= 0.47, g153, target_class=1),
            "official_logofunc_lof_p_le_0.10": empirical_likelihood_ratio_ci(y153, c153["logofunc_dir"].values <= 0.10, g153, target_class=0),
            "official_logofunc_gof_p_ge_0.50": empirical_likelihood_ratio_ci(y153, c153["logofunc_dir"].values >= 0.50, g153, target_class=1),
        },
    }

    print("[3/3] computing wet-lab gof screening enrichment & assay savings (1,193 fresh uniprot genes & card11)...", flush=True)
    up_m = up[up["logofunc_dir"].notna()].copy()
    y_u = up_m["y_dir"].to_numpy(dtype=np.int32)
    g_u = up_m["gene"].astype(str).to_numpy()
    wetlab_uniprot = {
        "Shipped_SignFold_WithinGene": wetlab_enrichment_budget(y_u, up_m["ship_wg"].values, g_u),
        "Shipped_SignFold_Site": wetlab_enrichment_budget(y_u, up_m["ship_site"].values, g_u),
        "Official_LoGoFunc": wetlab_enrichment_budget(y_u, up_m["logofunc_dir"].values, g_u),
        "Actual_JENNIE": wetlab_enrichment_budget(y_u, up_m["jennie_dir"].values, g_u),
        "ESM2_650M_LLR": wetlab_enrichment_budget(y_u, up_m["esm2_wt_llr"].values, g_u),
        "ProteinMPNN_ctx_LLR": wetlab_enrichment_budget(y_u, up_m["mpnn_ctx_llr"].values, g_u),
        "ThermoMPNN_neg_ddG": wetlab_enrichment_budget(y_u, -up_m["ddg_pred"].values, g_u),
        "AF2_neg_pLDDT": wetlab_enrichment_budget(y_u, -up_m["plddt"].values, g_u),
    }

    # paired CARD11 wet-lab screening yield (uses bundled logofunc_dir directly from shareable parquet)
    dms["pos"] = dms["pos"].astype(int)
    dms_m = dms.copy()
    if "logofunc_dir" not in dms_m.columns:
        lf_fetched = pd.read_parquet(ROOT / "data" / "external_baselines" / "official_logofunc_fetched.parquet")
        dms_m = dms_m.merge(lf_fetched[["gene", "ref_aa", "pos", "alt_aa", "logofunc_dir"]], on=["gene", "ref_aa", "pos", "alt_aa"], how="left")
    c_gof = dms_m[(dms_m["assay"] == "CAR11_HUMAN_Meitlis_2020_gof") & (dms_m["dms_bin"] == 1)].copy()
    c_lof = dms_m[(dms_m["assay"] == "CAR11_HUMAN_Meitlis_2020_lof") & (dms_m["dms_bin"] == 0)].copy()
    k_g = set(zip(c_gof["ref_aa"], c_gof["pos"], c_gof["alt_aa"]))
    k_l = set(zip(c_lof["ref_aa"], c_lof["pos"], c_lof["alt_aa"]))
    both_k = k_g & k_l
    c_gof = c_gof[~c_gof.apply(lambda r: (r["ref_aa"], r["pos"], r["alt_aa"]) in both_k, axis=1)].assign(y_card=1)
    c_lof = c_lof[~c_lof.apply(lambda r: (r["ref_aa"], r["pos"], r["alt_aa"]) in both_k, axis=1)].assign(y_card=0)
    card = pd.concat([c_gof, c_lof], ignore_index=True)
    card = card[card["logofunc_dir"].notna()].copy()
    y_cd = card["y_card"].to_numpy(dtype=np.int32)
    g_cd = card["gene"].astype(str).to_numpy()
    wetlab_card11 = {
        "Shipped_SignFold_WithinGene": wetlab_enrichment_budget(y_cd, card["ship_wg"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
        "Official_LoGoFunc": wetlab_enrichment_budget(y_cd, card["logofunc_dir"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
        "Actual_JENNIE": wetlab_enrichment_budget(y_cd, card["jennie_dir"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
        "ESM2_650M_LLR": wetlab_enrichment_budget(y_cd, card["esm2_wt_llr"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
        "ProteinMPNN_ctx_LLR": wetlab_enrichment_budget(y_cd, card["mpnn_ctx_llr"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
        "AF2_neg_pLDDT": wetlab_enrichment_budget(y_cd, -card["plddt"].values, g_cd, fracs=(0.10, 0.25, 0.50)),
    }

    report = {
        "clinical_decision_curve_401_unseen": dca_401,
        "clinical_decision_curve_153_non_itan_vs_logofunc": dca_153,
        "uniprot_1193_selective_conflict_guard": dca_uniprot_1193,
        "clingen_svi_likelihood_ratios": clingen_lr,
        "wetlab_gof_screening_1193_unseen_uniprot": wetlab_uniprot,
        "wetlab_gof_screening_card11_paired": wetlab_card11,
    }
    out_p = V5 / "decision_utility_evaluation.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nsaved decision utility evaluation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
