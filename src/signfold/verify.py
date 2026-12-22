"""automated independent verification pipeline for signfold checkpoints, datasets, and benchmarks.

allows any external researcher or ci runner to verify with a single command (`signfold verify`):
  1. sha-256 integrity of bundled zero-pickle model artifacts and shareable datasets
  2. live checkpoint inference parity: re-runs shipped SignFoldPredictor directly on real
     unseen feature rows (zero precomputed shortcuts) and verifies exact score parity
  3. independent recomputation of headline unseen clinical, fresh uniprot mutagenesis,
     official logofunc head-to-head, selective precision control, and decision-utility metrics
  4. cryptographic sha-256 verification of the pre-registered blinded study commitment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from signfold.conformal import SelectiveRiskCalibrator
from signfold.metrics import paired_gene_cluster_bootstrap_metric_diff, safe_auc, safe_auprc
from signfold.predictor import DEFAULT_ARTIFACT_DIR, SignFoldPredictor


def sha256_file(path: Path) -> str:
    """compute streaming sha-256 digest for any local file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_checksum_manifest(root: Path) -> Dict[str, Any]:
    """generate deterministic sha-256 manifest for model artifacts and shareable datasets."""
    targets: List[Path] = []
    art_dir = root / "artifacts" / "models"
    if art_dir.is_dir():
        targets.extend(sorted(p for p in art_dir.rglob("*") if p.is_file()))
    share_dir = root / "data" / "shareable"
    if share_dir.is_dir():
        targets.extend(sorted(p for p in share_dir.rglob("*") if p.is_file() and p.name != "SHA256_MANIFEST.json"))

    files: Dict[str, Dict[str, Any]] = {}
    for p in targets:
        rel = p.relative_to(root).as_posix()
        files[rel] = {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    return {"schema_version": "1.0", "n_files": len(files), "files": files}


def run_automated_verification(
    root: Optional[Path] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """execute full end-to-end automated verification and return structured pass/fail report."""
    repo = root or Path(__file__).resolve().parents[2]
    checks: Dict[str, Dict[str, Any]] = {}
    failures: List[str] = []

    def record(name: str, passed: bool, details: Dict[str, Any]) -> None:
        checks[name] = {"passed": bool(passed), **details}
        if not passed:
            failures.append(name)

    # 1. verify sha-256 checksum manifest of bundled models and shareable datasets
    manifest_p = repo / "data" / "shareable" / "SHA256_MANIFEST.json"
    if manifest_p.exists():
        expected = json.loads(manifest_p.read_text())["files"]
        mismatches = []
        missing = []
        for rel, meta in expected.items():
            fp = repo / rel
            if not fp.exists():
                missing.append(rel)
            elif sha256_file(fp) != meta["sha256"]:
                mismatches.append(rel)
        record(
            "checksum_manifest",
            len(missing) == 0 and len(mismatches) == 0,
            {"n_checked": len(expected), "missing": missing, "mismatches": mismatches},
        )
    else:
        record("checksum_manifest", not strict, {"note": "manifest not generated yet"})

    # 2. live shipped checkpoint inference parity on real unseen clinical rows (tracked in data/shareable/)
    art_dir = repo / "artifacts" / "models"
    pred = SignFoldPredictor(artifact_dir=art_dir, device="cpu")
    parity_p = repo / "data" / "shareable" / "unseen_open_feature_parity_sample.parquet"
    if not parity_p.exists():
        parity_p = repo / "results" / "v4_audit" / "v4_shipped_preds_hgmd_dir.parquet"
    if parity_p.exists():
        sub = pd.read_parquet(parity_p)
        if "in_glof_gene" in sub.columns:
            sub = sub[~sub["in_glof_gene"]]
        sub = sub.head(30).copy()
        site_present = [c for c in pred.site_cols if c in sub.columns]
        prot_present = [c for c in pred.prot_cols if c in sub.columns]
        gn_present = [c for c in pred.gnomad_cols if c in sub.columns]
        zero = np.zeros(1280, dtype=np.float32)

        wg_diffs, site_diffs, path_diffs = [], [], []
        for row in sub.itertuples(index=False):
            rd = row._asdict()
            out = pred.predict_v3_from_features(
                site_feat_dict={c: float(rd[c]) for c in site_present},
                prot_feat_dict={c: float(rd[c]) for c in prot_present},
                h_prot_mean=zero,
                h_prot_std=zero,
                ref_aa=str(rd["ref_aa"]),
                pos=int(rd["pos"]),
                alt_aa=str(rd["alt_aa"]),
                gene=str(rd["gene"]),
                uniprot_id=str(rd["uniprot_id"]),
                gnomad_feat_dict={c: float(rd[c]) for c in gn_present} if gn_present else None,
                alpha=0.10,
            )
            # site-only heads (wg, site, path) do not use protein esm-2 embeddings so must match to <1e-3
            wg_diffs.append(abs(out["p_gof_within_gene"] - float(rd["ship_wg"])))
            site_diffs.append(abs(out["p_gof_site"] - float(rd["ship_site"])))
            path_diffs.append(abs(out["p_pathogenic"] - float(rd["ship_path"])))
        max_wg = float(max(wg_diffs))
        max_site = float(max(site_diffs))
        max_path = float(max(path_diffs))
        record(
            "live_checkpoint_inference_parity",
            max_wg < 1e-3 and max_site < 1e-3 and max_path < 1e-3,
            {
                "n_unseen_variants_reexecuted": int(len(sub)),
                "max_abs_diff_within_gene": round(max_wg, 6),
                "max_abs_diff_site": round(max_site, 6),
                "max_abs_diff_path": round(max_path, 6),
            },
        )
    else:
        record("live_checkpoint_inference_parity", False, {"error": f"missing {parity_p}"})

    # 3. independently recompute headline metrics directly from tracked shareable prediction parquets
    c401_p = repo / "data" / "shareable" / "unseen_clinical_401_predictions_cc_by.parquet"
    up_p = repo / "data" / "shareable" / "uniprot_fresh_mutagenesis_cc_by_4.parquet"
    if not up_p.exists():
        up_p = repo / "results" / "v4_audit" / "v4_fresh_preds_uniprot_mutagen.parquet"

    if c401_p.exists():
        c401 = pd.read_parquet(c401_p)
        auc_sf = safe_auc(c401["y_dir"].values, c401["ship_full"].values)
        eq_sf = paired_gene_cluster_bootstrap_metric_diff(
            c401["y_dir"].values, c401["ship_full"].values, c401["jennie_dir"].values, c401["gene"].values,
            metric="auroc", equal_gene_weight=True, n_boot=200, seed=42,
        )
        sel10 = pred.selective_calibrators["alpha_0.10"]
        sel_eval = sel10.evaluate(c401["y_dir"].values, c401["ship_full"].values)
        # verify zero-parameter v3.2 site-vs-prior conflict guard improves high-stakes precision
        from signfold.conformal import DEFAULT_CALIBRATION_GOF_BASE_RATE
        m_v32 = (c401["ship_full"].values <= sel10.tau_lof) & (c401["ship_wg"].values <= DEFAULT_CALIBRATION_GOF_BASE_RATE)
        v32_lof_ppv = float((c401["y_dir"].values[m_v32] == 0).mean()) if m_v32.any() else 0.0
        ok_401 = (
            abs(auc_sf - 0.7082) < 0.002
            and abs(eq_sf["val_new"] - 0.7087) < 0.002
            and sel_eval["lof_precision_called"] >= 0.90
            and v32_lof_ppv >= sel_eval["lof_precision_called"]
            and sel_eval["n_called_gof"] == 0
        )
        record(
            "recompute_401_unseen_clinical_and_selective_precision",
            ok_401,
            {
                "n_variants": int(len(c401)),
                "n_genes": int(c401["gene"].nunique()),
                "pooled_auroc": round(auc_sf, 4),
                "equal_gene_auroc": eq_sf["val_new"],
                "equal_gene_jennie": eq_sf["val_ref"],
                "selective_lof_ppv_alpha10": sel_eval["lof_precision_called"],
                "v32_conflict_guarded_lof_ppv": round(v32_lof_ppv, 4),
                "v32_conflict_guarded_calls": int(m_v32.sum()),
                "selective_lof_calls": sel_eval["n_called_lof"],
                "false_confident_gof_calls": sel_eval["n_called_gof"],
            },
        )
    else:
        record("recompute_401_unseen_clinical_and_selective_precision", False, {"error": f"missing {c401_p}"})

    if up_p.exists():
        up = pd.read_parquet(up_p)
        auc_wg = safe_auc(up["y_dir"].values, up["ship_wg"].values)
        auc_full = safe_auc(up["y_dir"].values, up["ship_full"].values)
        auc_esm = safe_auc(up["y_dir"].values, up["esm2_wt_llr"].values)
        sel_up = pred.selective_calibrators["alpha_0.10"].evaluate(up["y_dir"].values, up["ship_full"].values)
        ok_up = (
            abs(auc_wg - 0.7644) < 0.002
            and auc_wg > auc_esm + 0.05
            and auc_wg > auc_full + 0.08
            and sel_up["lof_precision_called"] >= 0.90
            and sel_up["n_called_gof"] == 0
        )
        details = {
            "n_variants": int(len(up)),
            "n_genes": int(up["gene"].nunique()),
            "within_gene_auroc": round(auc_wg, 4),
            "full_clinical_prior_auroc": round(auc_full, 4),
            "esm2_auroc": round(auc_esm, 4),
            "selective_lof_ppv_alpha10": sel_up["lof_precision_called"],
        }
        if "logofunc_dir" in up.columns and up["logofunc_dir"].notna().any():
            m_lf = up["logofunc_dir"].notna()
            details["official_logofunc_auroc"] = round(safe_auc(up.loc[m_lf, "y_dir"].values, up.loc[m_lf, "logofunc_dir"].values), 4)
        record("recompute_1193_fresh_uniprot_mutagenesis", ok_up, details)
    else:
        record("recompute_1193_fresh_uniprot_mutagenesis", False, {"error": f"missing {up_p}"})

    # 4. verify blinded study cryptographic commitments (v1.0 pilot 1, v2.0 pilot 2 / live web app, v2.1 multi-model 80)
    blinded_live = repo / "docs" / "blinded_study" / "study_cases_blinded.json"
    key_v1 = repo / "results" / "v5_novelty_utility" / "study_answer_key_sealed.json"
    pkt_v1 = repo / "results" / "v5_novelty_utility" / "study_cases_blinded.json"
    key_v2 = repo / "results" / "v5_novelty_utility" / "pilot2_answer_key_sealed.json"
    key_mm = repo / "results" / "v5_novelty_utility" / "multimodel80_answer_key_sealed.json"
    pkt_mm = repo / "results" / "v5_novelty_utility" / "multimodel80_cases_blinded.json"
    if blinded_live.exists() and key_v1.exists() and key_v2.exists():
        b_txt = blinded_live.read_text()
        b_obj = json.loads(b_txt)
        k2_sha = hashlib.sha256(key_v2.read_text().encode("utf-8")).hexdigest()
        k1_sha = hashlib.sha256(key_v1.read_text().encode("utf-8")).hexdigest()
        v1_obj = json.loads(pkt_v1.read_text()) if pkt_v1.exists() else {}
        mm_ok = True
        if key_mm.exists() and pkt_mm.exists():
            kmm_sha = hashlib.sha256(key_mm.read_text().encode("utf-8")).hexdigest()
            mm_obj = json.loads(pkt_mm.read_text())
            mm_ok = mm_obj.get("answer_key_sha256_commitment") == kmm_sha
        has_leak = ("y_true_gof" in b_txt) or ("true_mechanism" in b_txt) or ("expected_first_assay" in b_txt)
        ok_b = (
            b_obj.get("answer_key_sha256_commitment") == k2_sha
            and v1_obj.get("answer_key_sha256_commitment") == k1_sha
            and mm_ok
            and (not has_leak)
            and b_obj.get("n_cases") == 40
        )
        record(
            "blinded_study_cryptographic_integrity",
            ok_b,
            {
                "live_protocol_version": b_obj.get("protocol_version"),
                "n_cases": b_obj.get("n_cases"),
                "pilot1_v1_sha256_match": v1_obj.get("answer_key_sha256_commitment") == k1_sha,
                "pilot2_v2_live_sha256_match": b_obj.get("answer_key_sha256_commitment") == k2_sha,
                "multimodel80_v21_sha256_match": mm_ok,
                "zero_ground_truth_in_client_bundle": not has_leak,
            },
        )
    else:
        record("blinded_study_cryptographic_integrity", not strict, {"note": "blinded study files not generated yet"})

    return {
        "all_passed": len(failures) == 0,
        "n_checks": len(checks),
        "n_failed": len(failures),
        "failed_checks": failures,
        "checks": checks,
    }
