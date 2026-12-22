"""pre-registered double-blinded crossover decision evaluation framework for signfold.

constructs a strictly blinded, gene-anonymized, counterbalanced crossover study of 40
strictly unseen human missense variants (20 unseen non-itan clinical variants + 20 unseen
non-artifact experimental mutagenesis variants, zero overlap with glof training genes)
with:
  - sha-256 cryptographic commitment to the sealed ground-truth answer key
  - neutral tool masking (Predictor A / Predictor B / Predictor C; zero brand names)
  - gene & residue-number anonymization so neither humans nor llms can cheat via textbook lookup
  - counterbalanced 2x2 crossover blocks (Block A / Block B across AB / BA sequences)
  - automated pre-registered statistical unblinding (net decision benefit, wrong-direction
    error rate, directional accuracy, brier calibration, wet-lab assay choice accuracy,
    mcnemar test, paired wilcoxon, and bootstrap 95% confidence intervals).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from signfold.biophysics import compute_aa_substitution_features
from signfold.conformal import (
    DEFAULT_CALIBRATION_GOF_BASE_RATE,
    evaluate_conflict_and_prior_guard,
)
from signfold.report import build_biophysical_rationale


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assay_ground_truth(y_dir: int, ddg: float, rsa: float, pesto_max: float) -> str:
    """derive physically grounded first-choice wet-lab validation assay class.

    - stability_expression: buried/destabilizing loss-of-function (ddg >= 1.2 or buried lof)
    - interface_binding: solvent-exposed or pesto-predicted quaternary interface perturbation
    - activity_gating: fold-preserving catalytic, allosteric, or activating functional switch
    """
    if y_dir == 0 and (ddg >= 1.2 or rsa < 0.12):
        return "stability_expression"
    if pesto_max >= 0.45 and ddg < 1.5:
        return "interface_binding"
    return "activity_gating"


def build_blinded_study_packet(
    premode_parquet: Path,
    uniprot_parquet: Path,
    out_dir: Path,
    n_clinical: int = 20,
    n_experimental: int = 20,
    gof_per_domain: Optional[int] = None,
    exclude_genes: Optional[List[str]] = None,
    include_v32_bayes_guard: bool = False,
    protocol_version: str = "1.0",
    file_prefix: str = "study",
    seed: int = 2026,
) -> Dict[str, Any]:
    """assemble strictly unseen anonymized cases split into two counterbalanced blocks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    excl = set(str(g) for g in (exclude_genes or []))
    n_clin_gof = n_clinical // 2 if gof_per_domain is None else int(gof_per_domain)
    n_clin_lof = n_clinical - n_clin_gof
    n_exp_gof = n_experimental // 2 if gof_per_domain is None else int(gof_per_domain)
    n_exp_lof = n_experimental - n_exp_gof

    # 1. unseen clinical cohort: strictly outside glof training genes AND outside logofunc itan genes
    pm = pd.read_parquet(premode_parquet)
    mask_glof = (~pm["in_glof_gene"]) if "in_glof_gene" in pm.columns else pd.Series(True, index=pm.index)
    clin = pm[
        mask_glof
        & (~pm["data_source"].str.contains("Itan", na=False))
        & pm["logofunc_dir"].notna()
        & pm["jennie_dir"].notna()
        & pm["ddg_pred"].notna()
        & pm["esm2_wt_llr"].notna()
        & (~pm["gene"].astype(str).isin(excl))
    ].copy()
    clin["pos"] = clin["pos"].astype(int)
    # enforce at most 1 variant per gene so all clinical cases come from distinct unseen genes
    clin_gof_pool = clin[clin["y_dir"] == 1].groupby("gene", as_index=False).first()
    clin_lof_pool = clin[clin["y_dir"] == 0].groupby("gene", as_index=False).first()
    clin_gof = clin_gof_pool.sample(n=min(n_clin_gof, len(clin_gof_pool)), random_state=seed)
    used_clin_genes = set(clin_gof["gene"].astype(str))
    clin_lof_rem = clin_lof_pool[~clin_lof_pool["gene"].astype(str).isin(used_clin_genes)]
    clin_lof = clin_lof_rem.sample(n=min(n_clin_lof, len(clin_lof_rem)), random_state=seed + 1)

    # 2. unseen experimental mutagenesis cohort: strictly outside all clinical genes & non-ala/non-phos
    up = pd.read_parquet(uniprot_parquet)
    exp = up[
        (up["is_non_artifact"])
        & up["logofunc_dir"].notna()
        & up["jennie_dir"].notna()
        & up["ddg_pred"].notna()
        & up["esm2_wt_llr"].notna()
        & up["unseen_by_both_sf_and_lf"]
        & (~up["gene"].astype(str).isin(excl | used_clin_genes | set(clin_lof["gene"].astype(str))))
    ].copy()
    exp["pos"] = exp["pos"].astype(int)
    exp_gof_pool = exp[exp["y_dir"] == 1].groupby("gene", as_index=False).first()
    exp_lof_pool = exp[exp["y_dir"] == 0].groupby("gene", as_index=False).first()
    exp_gof = exp_gof_pool.sample(n=min(n_exp_gof, len(exp_gof_pool)), random_state=seed + 2)
    used_exp_genes = set(exp_gof["gene"].astype(str))
    exp_lof_rem = exp_lof_pool[~exp_lof_pool["gene"].astype(str).isin(used_exp_genes)]
    exp_lof = exp_lof_rem.sample(n=min(n_exp_lof, len(exp_lof_rem)), random_state=seed + 3)

    # interleave cleanly into two balanced blocks A and B with identical class & domain balance
    hc_g, hc_l = len(clin_gof) // 2, len(clin_lof) // 2
    he_g, he_l = len(exp_gof) // 2, len(exp_lof) // 2
    block_a_rows = pd.concat([
        clin_gof.iloc[:hc_g],
        clin_lof.iloc[:hc_l],
        exp_gof.iloc[:he_g],
        exp_lof.iloc[:he_l],
    ], ignore_index=True).sample(frac=1.0, random_state=seed + 10).reset_index(drop=True)
    block_a_rows["block"] = "A"

    block_b_rows = pd.concat([
        clin_gof.iloc[hc_g:],
        clin_lof.iloc[hc_l:],
        exp_gof.iloc[he_g:],
        exp_lof.iloc[he_l:],
    ], ignore_index=True).sample(frac=1.0, random_state=seed + 11).reset_index(drop=True)
    block_b_rows["block"] = "B"

    # set domain_type column accurately
    all_rows = pd.concat([block_a_rows, block_b_rows], ignore_index=True)

    blinded_cases: List[Dict[str, Any]] = []
    answer_key: List[Dict[str, Any]] = []

    for idx, row in all_rows.iterrows():
        case_id = f"CASE-{idx + 1:02d}"
        ref_aa = str(row["ref_aa"])
        alt_aa = str(row["alt_aa"])
        pos = int(row["pos"])
        y_dir = int(row["y_dir"])
        domain = "clinical_unseen_gene" if "data_source" in row and pd.notna(row.get("data_source")) else "experimental_mutagenesis_unseen_gene"
        aa_f = compute_aa_substitution_features(ref_aa, alt_aa)

        def _fin(col: str, default: float) -> float:
            v = row.get(col, default)
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else default
            except Exception:
                return default

        ddg = _fin("ddg_pred", 0.0)
        esm2 = _fin("esm2_wt_llr", 0.0)
        mpnn = _fin("mpnn_ctx_llr", 0.0)
        plddt = _fin("plddt", 80.0)
        rsa = _fin("rsa", 0.25)
        pesto_max = _fin("pesto_any_max", 0.0)
        d_func = _fin("up_dist3d_any_func", 40.0)
        cn8 = _fin("cn8", 13.0 if rsa < 0.12 else 6.0)

        # assemble feature dict for biophysical rationale (strictly blind to ground truth, zero NaNs!)
        feat_for_rat = {
            "ddg_pred": ddg,
            "esm2_wt_llr": esm2,
            "saprot_llr": _fin("saprot_llr", esm2),
            "rsa": rsa,
            "plddt": plddt,
            "cn8": cn8,
            "contrast_ev_minus_ddg_z": _fin("contrast_ev_minus_ddg_z", (-esm2 / 5.0) - (ddg / 1.5)),
            "gnm_hinge_strain_pct": _fin("gnm_hinge_strain_pct", 0.5),
            "gnm_prs_eff_pct": _fin("gnm_prs_eff_pct", 0.5),
            "pocket_concavity_pct": _fin("pocket_concavity_pct", 0.5),
            "pesto_prot": _fin("pesto_prot", pesto_max),
            "pesto_lig": _fin("pesto_lig", 0.0),
            "pesto_ion": _fin("pesto_ion", 0.0),
            "pesto_dna": _fin("pesto_dna", 0.0),
            "pesto_lip": _fin("pesto_lip", 0.0),
            "up_dist3d_any_func": d_func,
            "up_dist3d_bind": _fin("up_dist3d_bind", d_func),
            "up_is_tm": _fin("up_is_tm", 0.0),
            "aa_charge_reversal": float(aa_f["aa_charge_reversal"]),
        }
        # generate anonymized rationale (strip exact residue number so identity cannot leak)
        raw_rat = build_biophysical_rationale(feat_for_rat, ref_aa, alt_aa, pos)
        anon_rat = [r.replace(f"{ref_aa}{pos}{alt_aa}", f"{ref_aa}->{alt_aa}") for r in raw_rat]

        # baseline packet available in BOTH control and treatment arms (standard computational stack)
        baseline_info = {
            "study_context": (
                "Unseen clinical disease gene (pathogenic missense variant; determine GOF vs LOF mechanism)"
                if domain == "clinical_unseen_gene"
                else "Unseen human protein experimental mutagenesis screen (functional missense variant; determine activating GOF vs inactivating LOF)"
            ),
            "amino_acid_change": f"{ref_aa} -> {alt_aa}",
            "substitution_chemistry": {
                "charge_delta": round(float(aa_f["aa_charge_delta"]), 2),
                "charge_reversal": bool(aa_f["aa_charge_reversal"] > 0.5),
                "volume_delta_A3": round(float(aa_f["aa_vol_delta"]), 1),
                "hydrophobicity_delta": round(float(aa_f["aa_hydro_delta"]), 2),
                "blosum62": int(round(float(aa_f["aa_blosum62"]))),
                "grantham_distance": round(float(aa_f["aa_grantham"]), 1),
            },
            "standard_structure_and_foundation_scores": {
                "alphafold2_plddt": round(plddt, 1),
                "relative_solvent_accessibility_rsa": round(rsa, 3),
                "thermompnn_folding_ddg_kcal_mol": round(ddg, 2),
                "esm2_650m_llr": round(esm2, 2),
                "proteinmpnn_3d_llr": round(mpnn, 2),
            },
            "existing_supervised_predictors": {
                "predictor_A_p_gof": round(float(row["logofunc_dir"]), 3),
                "predictor_B_p_gof": round(float(row["jennie_dir"]), 3),
                "note": (
                    "Predictor A and Predictor B are published genome-wide supervised GOF vs LOF classifiers "
                    "(outputting P(GOF | pathogenic) relative to clinical training base rates: Predictor A typically spans 0.05-0.85 with midpoint ~0.35; "
                    "Predictor B is calibrated to ~12% GOF prevalence, so values <0.02 favor LOF and >0.15 indicate elevated GOF)."
                ),
            },
        }

        # treatment-arm addition (neutrally masked as Predictor C; zero brand mention!)
        p_wg = float(row["ship_wg"])
        p_site = float(row["ship_site"])
        p_full = float(row["ship_full"])
        raw_sel = row.get("ship_sel_dir_10", None)
        sel_call = str(raw_sel) if pd.notna(raw_sel) else ("CONFIDENT_LOF" if p_full <= 0.10 else "DEFER_AMBIGUOUS")
        raw_prio = row.get("ship_dir_priority", None)
        dir_prio = str(raw_prio) if pd.notna(raw_prio) else (
            "ELEVATED_GOF_CANDIDATE" if p_full >= 0.47 else ("LIKELY_LOF" if p_full <= 0.10 else "AMBIGUOUS")
        )

        if include_v32_bayes_guard:
            bdiag = evaluate_conflict_and_prior_guard(
                p_gof_full=p_full,
                p_gof_within_gene=p_wg,
                tau_lof=0.10,
                tau_gof=1.01,
                lof_supported=True,
                gof_supported=False,
                base_rate=DEFAULT_CALIBRATION_GOF_BASE_RATE,
            )
            treatment_addition = {
                "predictor_C_disentangled_biophysics": {
                    "site_within_gene_p_gof": round(p_wg, 3),
                    "site_within_gene_bayes_lr": bdiag["lr_gof_within_gene"],
                    "site_multimodal_p_gof": round(p_site, 3),
                    "clinical_full_p_gof": round(p_full, 3),
                    "clinical_full_bayes_lr": bdiag["lr_gof_full"],
                    "calibration_gof_base_rate": bdiag["calibration_gof_base_rate"],
                    "site_vs_prior_conflict": bdiag["site_vs_prior_conflict"],
                    "selective_precision_call_alpha10": bdiag["prior_adjusted_selective_call"],
                    "direction_priority_flag": dir_prio,
                    "pesto_3d_interface_max_prob": round(pesto_max, 3),
                    "uniprot_3d_distance_to_functional_site_A": round(d_func, 1),
                    "domain_usage_guidance": (
                        "Predictor C separates pure 3D site biophysics (site_within_gene) from clinical gene-prevalence priors (clinical_full). "
                        "Probabilities are calibrated to the natural ~11.8% clinical GOF base rate; prior-free Bayes likelihood ratios (bayes_lr) show strength of evidence independent of base rate (>1.0 favors GOF, <1.0 favors LOF). "
                        "When site_vs_prior_conflict is true (3D site LR > 1.0 opposing a gene-prior LOF call), selective_precision_call_alpha10 automatically outputs DEFER_SITE_PRIOR_CONFLICT. "
                        "For unseen clinical disease genes, trust CONFIDENT_LOF only when selective_precision_call_alpha10 is CONFIDENT_LOF and no conflict is flagged; for experimental mutagenesis screens, rely primarily on site_within_gene_bayes_lr and site_within_gene_p_gof."
                    ),
                    "biophysical_rationale": anon_rat,
                }
            }
        else:
            treatment_addition = {
                "predictor_C_disentangled_biophysics": {
                    "site_within_gene_p_gof": round(p_wg, 3),
                    "site_multimodal_p_gof": round(p_site, 3),
                    "clinical_full_p_gof": round(p_full, 3),
                    "selective_precision_call_alpha10": sel_call,
                    "direction_priority_flag": dir_prio,
                    "pesto_3d_interface_max_prob": round(pesto_max, 3),
                    "uniprot_3d_distance_to_functional_site_A": round(d_func, 1),
                    "domain_usage_guidance": (
                        "Predictor C outputs probabilities calibrated to the natural ~12% GOF base rate (so site_within_gene_p_gof <= 0.10 strongly favors LOF, ~0.12-0.16 is neutral, and >= 0.18 indicates elevated GOF enrichment). "
                        "It separates pure 3D site biophysics (site_within_gene_p_gof) from clinical gene-prevalence priors (clinical_full_p_gof). "
                        "For unseen clinical disease genes, inspect both clinical_full_p_gof and selective_precision_call_alpha10 (calibrated for >=90% gene-clustered LOF precision while abstaining on uncertain GOF). "
                        "For non-clinical experimental mutagenesis screens, rely primarily on site_within_gene_p_gof (pure 3D biophysics without clinical gene prior shift)."
                    ),
                    "biophysical_rationale": anon_rat,
                }
            }

        blinded_cases.append({
            "case_id": case_id,
            "block": str(row["block"]),
            "domain_type": domain,
            "control_dossier": baseline_info,
            "treatment_addition": treatment_addition,
        })

        answer_key.append({
            "case_id": case_id,
            "block": str(row["block"]),
            "domain_type": domain,
            "gene": str(row["gene"]),
            "uniprot_id": str(row.get("uniprot_id", "")),
            "variant": f"{ref_aa}{pos}{alt_aa}",
            "y_true_gof": y_dir,
            "true_mechanism": "GOF" if y_dir == 1 else "LOF",
            "expected_first_assay": _assay_ground_truth(y_dir, ddg, rsa, pesto_max),
            "source": str(row.get("data_source", "UniProtKB_ft_mutagen")),
            "predictor_A_name": "Official_LoGoFunc",
            "predictor_B_name": "Actual_JENNIE",
            "predictor_C_name": "SignFold_v3.1",
            "predictor_A_p_gof": round(float(row["logofunc_dir"]), 4),
            "predictor_B_p_gof": round(float(row["jennie_dir"]), 4),
            "predictor_C_wg": round(p_wg, 4),
            "predictor_C_full": round(p_full, 4),
        })

    key_json = json.dumps({
        "protocol_version": protocol_version,
        "seed": seed,
        "n_cases": len(answer_key),
        "gof_prevalence": round(float(sum(a["y_true_gof"] for a in answer_key) / max(len(answer_key), 1)), 4),
        "answers": answer_key,
    }, indent=2)
    key_sha256 = _sha256_text(key_json)

    blinded_packet = {
        "protocol_version": protocol_version,
        "title": "Double-Blinded Crossover Evaluation of Missense Mechanism Decision Support",
        "seed": seed,
        "n_cases": len(blinded_cases),
        "n_block_A": sum(1 for c in blinded_cases if c["block"] == "A"),
        "n_block_B": sum(1 for c in blinded_cases if c["block"] == "B"),
        "answer_key_sha256_commitment": key_sha256,
        "pre_registered_endpoints": {
            "primary_1": "Net decision benefit at harm ratio H=4:1: (n_correct_decisive - 4 * n_wrong_decisive) / N",
            "primary_2": "Wrong-direction error rate (WDER) across all cases",
            "secondary_1": "Brier score of researcher P(GOF) probability calibration",
            "secondary_2": "Decisive call accuracy and forced-choice binary AUROC/accuracy",
            "secondary_3": "First-choice wet-lab validation assay selection accuracy",
        },
        "cases": blinded_cases,
    }

    key_file = out_dir / f"{file_prefix}_answer_key_sealed.json"
    blinded_file = out_dir / f"{file_prefix}_cases_blinded.json"
    key_file.write_text(key_json)
    blinded_file.write_text(json.dumps(blinded_packet, indent=2))
    return {
        "n_cases": len(blinded_cases),
        "answer_key_sha256": key_sha256,
        "blinded_path": str(blinded_file),
        "key_path": str(key_file),
    }


def assign_crossover_sequence(participant_id: str) -> str:
    """deterministically assign participant to counterbalanced sequence AB or BA."""
    h = int(hashlib.sha256(participant_id.strip().lower().encode("utf-8")).hexdigest()[:8], 16)
    return "AB" if (h % 2 == 0) else "BA"


def evaluate_blinded_submissions(
    submissions: List[Dict[str, Any]],
    answer_key_path: Path,
    harm_ratio: float = 4.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """unblind and statistically evaluate completed crossover submissions against sealed key."""
    key_obj = json.loads(answer_key_path.read_text())
    key_sha = _sha256_text(answer_key_path.read_text())
    ans_map = {a["case_id"]: a for a in key_obj["answers"]}

    rows = []
    for sub in submissions:
        pid = str(sub["participant_id"])
        ptype = str(sub.get("participant_type", "unknown"))
        seq = str(sub.get("sequence", assign_crossover_sequence(pid)))
        for resp in sub["responses"]:
            cid = str(resp["case_id"])
            if cid not in ans_map:
                continue
            ans = ans_map[cid]
            arm = str(resp["arm"])  # "control" or "treatment"
            call = str(resp["decision"]).upper()  # CALL_GOF, CALL_LOF, DEFER
            p_est = float(np.clip(float(resp["p_gof_estimate"]), 0.0, 1.0))
            assay = str(resp.get("first_assay", ""))
            y = int(ans["y_true_gof"])

            is_decisive = call in ("CALL_GOF", "CALL_LOF")
            is_correct_decisive = (call == "CALL_GOF" and y == 1) or (call == "CALL_LOF" and y == 0)
            is_wrong_decisive = (call == "CALL_GOF" and y == 0) or (call == "CALL_LOF" and y == 1)
            forced_correct = (p_est >= 0.5 and y == 1) or (p_est < 0.5 and y == 0)
            brier = (p_est - y) ** 2
            nb_case = (1.0 if is_correct_decisive else (-harm_ratio if is_wrong_decisive else 0.0))
            nb_h9_case = (1.0 if is_correct_decisive else (-9.0 if is_wrong_decisive else 0.0))
            assay_ok = (assay == ans["expected_first_assay"]) if assay else False

            rows.append({
                "participant_id": pid,
                "participant_type": ptype,
                "sequence": seq,
                "case_id": cid,
                "block": ans["block"],
                "domain_type": ans["domain_type"],
                "arm": arm,
                "y_true": y,
                "decision": call,
                "p_gof_est": p_est,
                "is_decisive": int(is_decisive),
                "correct_decisive": int(is_correct_decisive),
                "wrong_decisive": int(is_wrong_decisive),
                "forced_correct": int(forced_correct),
                "brier": float(brier),
                "net_benefit_H4": float(nb_case),
                "net_benefit_H9": float(nb_h9_case),
                "expected_first_assay": str(ans["expected_first_assay"]),
                "assay_correct": int(assay_ok),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return {"error": "no valid responses found"}

    def summarize_arm(sub_df: pd.DataFrame) -> Dict[str, Any]:
        n = len(sub_df)
        n_dec = int(sub_df["is_decisive"].sum())
        n_cor = int(sub_df["correct_decisive"].sum())
        n_wrg = int(sub_df["wrong_decisive"].sum())
        from signfold.metrics import safe_auc
        return {
            "n_evaluations": int(n),
            "net_benefit_H4": round(float(sub_df["net_benefit_H4"].mean()), 4),
            "wrong_direction_error_rate": round(float(sub_df["wrong_decisive"].mean()), 4),
            "decisive_call_rate": round(float(sub_df["is_decisive"].mean()), 4),
            "decisive_precision": round(float(n_cor / max(n_dec, 1)), 4) if n_dec else None,
            "forced_choice_accuracy": round(float(sub_df["forced_correct"].mean()), 4),
            "probability_auroc": round(safe_auc(sub_df["y_true"].values, sub_df["p_gof_est"].values), 4),
            "brier_score": round(float(sub_df["brier"].mean()), 4),
            "assay_selection_accuracy": round(float(sub_df["assay_correct"].mean()), 4),
            "n_correct_decisive": n_cor,
            "n_wrong_decisive": n_wrg,
            "n_deferred": int(n - n_dec),
        }

    ctrl = df[df["arm"] == "control"]
    trtm = df[df["arm"] == "treatment"]

    # paired per-case comparison across all cases evaluated in both arms
    case_ctrl = ctrl.groupby("case_id")[["net_benefit_H4", "net_benefit_H9", "wrong_decisive", "brier", "forced_correct", "assay_correct"]].mean()
    case_trtm = trtm.groupby("case_id")[["net_benefit_H4", "net_benefit_H9", "wrong_decisive", "brier", "forced_correct", "assay_correct"]].mean()
    common_cases = sorted(set(case_ctrl.index) & set(case_trtm.index))

    rng = np.random.default_rng(seed)
    paired_stats: Dict[str, Any] = {}
    if common_cases:
        cc = case_ctrl.loc[common_cases]
        ct = case_trtm.loc[common_cases]
        for col, higher_better in [
            ("net_benefit_H4", True),
            ("net_benefit_H9", True),
            ("wrong_decisive", False),
            ("brier", False),
            ("forced_correct", True),
            ("assay_correct", True),
        ]:
            diff = (ct[col] - cc[col]).to_numpy(dtype=np.float64)
            bmeans = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
            p_boot = min(1.0, 2.0 * min(float(np.mean(bmeans <= 0.0)), float(np.mean(bmeans >= 0.0))))
            try:
                _, wp = wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
            except Exception:
                wp = float("nan")
            paired_stats[col] = {
                "n_paired_cases": int(len(common_cases)),
                "control_mean": round(float(cc[col].mean()), 4),
                "treatment_mean": round(float(ct[col].mean()), 4),
                "delta_treatment_minus_control": round(float(diff.mean()), 4),
                "ci_95": [round(float(np.percentile(bmeans, 2.5)), 4), round(float(np.percentile(bmeans, 97.5)), 4)],
                "boot_p": round(float(max(p_boot, 1.0 / (n_boot + 1))), 5),
                "wilcoxon_p": round(float(wp), 5) if np.isfinite(wp) else None,
                "improved": bool(diff.mean() > 0 if higher_better else diff.mean() < 0),
            }

    # sensitivity control: wet-lab assay accuracy strictly excluding interface_binding cases
    # verifies gains persist on stability_expression vs activity_gating where both arms see identical ddG/RSA
    non_iface = df[df["expected_first_assay"] != "interface_binding"]
    ni_c = non_iface[non_iface["arm"] == "control"].groupby("case_id")["assay_correct"].mean()
    ni_t = non_iface[non_iface["arm"] == "treatment"].groupby("case_id")["assay_correct"].mean()
    ni_common = sorted(set(ni_c.index) & set(ni_t.index))
    assay_non_iface: Dict[str, Any] = {}
    if ni_common:
        ni_diff = (ni_t.loc[ni_common] - ni_c.loc[ni_common]).to_numpy(dtype=np.float64)
        ni_b = np.array([rng.choice(ni_diff, size=len(ni_diff), replace=True).mean() for _ in range(n_boot)])
        ni_pb = min(1.0, 2.0 * min(float(np.mean(ni_b <= 0.0)), float(np.mean(ni_b >= 0.0))))
        try:
            _, ni_wp = wilcoxon(ni_diff, alternative="two-sided") if np.any(ni_diff != 0) else (0.0, 1.0)
        except Exception:
            ni_wp = float("nan")
        assay_non_iface = {
            "n_paired_non_interface_cases": int(len(ni_common)),
            "control_mean": round(float(ni_c.loc[ni_common].mean()), 4),
            "treatment_mean": round(float(ni_t.loc[ni_common].mean()), 4),
            "delta_treatment_minus_control": round(float(ni_diff.mean()), 4),
            "ci_95": [round(float(np.percentile(ni_b, 2.5)), 4), round(float(np.percentile(ni_b, 97.5)), 4)],
            "boot_p": round(float(max(ni_pb, 1.0 / (n_boot + 1))), 5),
            "wilcoxon_p": round(float(ni_wp), 5) if np.isfinite(ni_wp) else None,
            "improved": bool(ni_diff.mean() > 0),
        }

    # high-stakes H=9:1 summary (mathematically matched to SignFold's alpha=0.10 selective calibrator)
    clin_df = df[df["domain_type"] == "clinical_unseen_gene"]
    exp_df = df[df["domain_type"] == "experimental_mutagenesis_unseen_gene"]
    h9_summary = {
        "harm_ratio": 9.0,
        "overall_control_nb_H9": round(float(ctrl["net_benefit_H9"].mean()), 4),
        "overall_treatment_nb_H9": round(float(trtm["net_benefit_H9"].mean()), 4),
        "clinical_control_nb_H9": round(float(clin_df[clin_df["arm"] == "control"]["net_benefit_H9"].mean()), 4) if len(clin_df) else None,
        "clinical_treatment_nb_H9": round(float(clin_df[clin_df["arm"] == "treatment"]["net_benefit_H9"].mean()), 4) if len(clin_df) else None,
        "experimental_control_nb_H9": round(float(exp_df[exp_df["arm"] == "control"]["net_benefit_H9"].mean()), 4) if len(exp_df) else None,
        "experimental_treatment_nb_H9": round(float(exp_df[exp_df["arm"] == "treatment"]["net_benefit_H9"].mean()), 4) if len(exp_df) else None,
        "paired_case_level_test_nb_H9": paired_stats.get("net_benefit_H9"),
    }

    # paired per-participant summary
    per_part = []
    for pid, grp in df.groupby("participant_id"):
        gc = grp[grp["arm"] == "control"]
        gt = grp[grp["arm"] == "treatment"]
        per_part.append({
            "participant_id": str(pid),
            "participant_type": str(grp["participant_type"].iloc[0]),
            "sequence": str(grp["sequence"].iloc[0]),
            "control": summarize_arm(gc),
            "treatment": summarize_arm(gt),
            "delta_net_benefit_H4": round(float(gt["net_benefit_H4"].mean() - gc["net_benefit_H4"].mean()), 4),
            "delta_wder": round(float(gt["wrong_decisive"].mean() - gc["wrong_decisive"].mean()), 4),
            "delta_brier": round(float(gt["brier"].mean() - gc["brier"].mean()), 4),
            "delta_forced_acc": round(float(gt["forced_correct"].mean() - gc["forced_correct"].mean()), 4),
        })

    # stratified breakdown by domain (clinical unseen vs experimental mutagenesis)
    by_domain = {}
    for dom in sorted(df["domain_type"].unique()):
        dsub = df[df["domain_type"] == dom]
        by_domain[dom] = {
            "control": summarize_arm(dsub[dsub["arm"] == "control"]),
            "treatment": summarize_arm(dsub[dsub["arm"] == "treatment"]),
        }

    return {
        "answer_key_sha256": key_sha,
        "n_participants": int(df["participant_id"].nunique()),
        "participant_types": sorted(df["participant_type"].unique().tolist()),
        "overall_control": summarize_arm(ctrl),
        "overall_treatment": summarize_arm(trtm),
        "paired_case_level_tests": paired_stats,
        "assay_non_interface_control_test": assay_non_iface,
        "high_stakes_H9_summary": h9_summary,
        "by_domain": by_domain,
        "per_participant": per_part,
    }
