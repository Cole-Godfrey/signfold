"""check the release files, checkpoint outputs, benchmark scores and study packets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from signfold.conformal import DEFAULT_CALIBRATION_GOF_BASE_RATE
from signfold.metrics import paired_gene_cluster_bootstrap_metric_diff, safe_auc
from signfold.paths import ROOT
from signfold.predictor import SignFoldPredictor


def sha256_file(path: Path) -> str:
    """compute streaming sha-256 digest for any local file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_checksum_manifest(root: Path) -> dict[str, Any]:
    """generate deterministic sha-256 manifest for model artifacts and shareable datasets."""
    targets: list[Path] = []
    art_dir = root / "artifacts" / "models"
    if art_dir.is_dir():
        targets.extend(sorted(p for p in art_dir.rglob("*") if p.is_file()))
    share_dir = root / "data" / "shareable"
    if share_dir.is_dir():
        targets.extend(sorted(p for p in share_dir.rglob("*") if p.is_file() and p.name != "SHA256_MANIFEST.json"))

    files: dict[str, dict[str, Any]] = {}
    for p in targets:
        rel = p.relative_to(root).as_posix()
        files[rel] = {
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
    return {"schema_version": "1.0", "n_files": len(files), "files": files}


def _check_files(repo: Path, strict: bool) -> dict[str, Any]:
    manifest = repo / "data" / "shareable" / "SHA256_MANIFEST.json"
    if not manifest.is_file():
        return {"passed": not strict, "note": "manifest not generated yet"}

    expected = json.loads(manifest.read_text())["files"]
    missing, mismatches = [], []
    for rel, meta in expected.items():
        path = repo / rel
        if not path.is_file():
            missing.append(rel)
        elif sha256_file(path) != meta["sha256"]:
            mismatches.append(rel)
    return {
        "passed": bool(expected) and not missing and not mismatches,
        "n_checked": len(expected),
        "missing": missing,
        "mismatches": mismatches,
    }


def _check_checkpoint(repo: Path, pred: SignFoldPredictor) -> dict[str, Any]:
    """compare the three outputs that do not need protein embeddings."""
    parity_p = repo / "data" / "shareable" / "unseen_open_feature_parity_sample.parquet"
    if not parity_p.exists():
        parity_p = repo / "results" / "v4_audit" / "v4_shipped_preds_hgmd_dir.parquet"
    if not parity_p.is_file():
        return {"passed": False, "error": f"missing {parity_p}"}

    sub = pd.read_parquet(parity_p)
    if "in_glof_gene" in sub.columns:
        sub = sub[~sub["in_glof_gene"]]
    sub = sub.head(30).copy()
    if sub.empty:
        return {"passed": False, "error": "no held-out examples found"}

    site_present = [c for c in pred.site_cols if c in sub.columns]
    prot_present = [c for c in pred.prot_cols if c in sub.columns]
    gn_present = [c for c in pred.gnomad_cols if c in sub.columns]
    zero = np.zeros(1280, dtype=np.float32)

    # each entry maps the report field to the saved column and its error label.
    comparisons = (
        ("p_gof_within_gene", "ship_wg", "max_abs_diff_within_gene"),
        ("p_gof_site", "ship_site", "max_abs_diff_site"),
        ("p_pathogenic", "ship_path", "max_abs_diff_path"),
    )
    errors = {label: [] for _, _, label in comparisons}
    for rd in sub.to_dict("records"):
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
        for field, column, label in comparisons:
            errors[label].append(abs(out[field] - float(rd[column])))

    maxima = {label: float(np.max(diffs)) for label, diffs in errors.items()}
    return {
        "passed": all(value < 1e-3 for value in maxima.values()),
        "n_unseen_variants_reexecuted": len(sub),
        **{label: round(value, 6) for label, value in maxima.items()},
    }


def _check_clinical(repo: Path, pred: SignFoldPredictor) -> dict[str, Any]:
    c401_p = repo / "data" / "shareable" / "unseen_clinical_401_predictions_cc_by.parquet"
    if not c401_p.is_file():
        return {"passed": False, "error": f"missing {c401_p}"}

    c401 = pd.read_parquet(c401_p)
    auc_sf = safe_auc(c401["y_dir"].values, c401["ship_full"].values)
    auc_wg = safe_auc(c401["y_dir"].values, c401["ship_wg"].values)
    eq_sf = paired_gene_cluster_bootstrap_metric_diff(
        c401["y_dir"].values,
        c401["ship_full"].values,
        c401["jennie_dir"].values,
        c401["gene"].values,
        metric="auroc",
        equal_gene_weight=True,
        n_boot=200,
        seed=42,
    )
    sel10 = pred.selective_calibrators["alpha_0.10"]
    sel_eval = sel10.evaluate(c401["y_dir"].values, c401["ship_full"].values)
    # compare the same selective rule before and after checking for conflicting scores.
    m_v32 = (c401["ship_full"].values <= sel10.tau_lof) & (
        c401["ship_wg"].values <= DEFAULT_CALIBRATION_GOF_BASE_RATE
    )
    v32_lof_ppv = float((c401["y_dir"].values[m_v32] == 0).mean()) if m_v32.any() else 0.0
    ok_401 = (
        abs(auc_sf - 0.7082) < 0.002
        and abs(auc_wg - 0.6817) < 0.002
        and abs(eq_sf["val_new"] - 0.7087) < 0.002
        and sel_eval["lof_precision_called"] >= 0.90
        and v32_lof_ppv >= sel_eval["lof_precision_called"]
        and sel_eval["n_called_gof"] == 0
    )
    return {
        "passed": bool(ok_401),
        "within_gene_auroc": round(auc_wg, 4),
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
    }


def _check_uniprot(repo: Path, pred: SignFoldPredictor) -> dict[str, Any]:
    up_p = repo / "data" / "shareable" / "uniprot_fresh_mutagenesis_cc_by_4.parquet"
    if not up_p.exists():
        up_p = repo / "results" / "v4_audit" / "v4_fresh_preds_uniprot_mutagen.parquet"
    if not up_p.is_file():
        return {"passed": False, "error": f"missing {up_p}"}

    up = pd.read_parquet(up_p)
    auc_wg = safe_auc(up["y_dir"].values, up["ship_wg"].values)
    auc_full = safe_auc(up["y_dir"].values, up["ship_full"].values)
    auc_esm = safe_auc(up["y_dir"].values, up["esm2_wt_llr"].values)
    sel_up = pred.selective_calibrators["alpha_0.10"].evaluate(up["y_dir"].values, up["ship_full"].values)
    ok_up = (
        abs(auc_wg - 0.7644) < 0.002
        and abs(auc_full - 0.6559) < 0.002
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
        details["official_logofunc_auroc"] = round(
            safe_auc(up.loc[m_lf, "y_dir"].values, up.loc[m_lf, "logofunc_dir"].values), 4
        )
    return {"passed": bool(ok_up), **details}


def _check_studies(repo: Path, strict: bool) -> dict[str, Any]:
    """match each blinded packet to its key, including the public web copy."""
    studies = repo / "results" / "v5_novelty_utility"
    live = repo / "docs" / "blinded_study" / "study_cases_blinded.json"
    packets = {
        "pilot1_v1_sha256_match": (studies / "study_cases_blinded.json", "study"),
        "pilot2_v2_live_sha256_match": (live, "pilot2"),
        "multimodel80_v21_sha256_match": (studies / "multimodel80_cases_blinded.json", "multimodel80"),
    }
    matches = {}
    missing = []
    for name, (packet, prefix) in packets.items():
        key = studies / f"{prefix}_answer_key_sealed.json"
        if not packet.is_file() or not key.is_file():
            missing.extend(str(p.relative_to(repo)) for p in (packet, key) if not p.is_file())
            matches[name] = None
            continue
        commitment = json.loads(packet.read_text()).get("answer_key_sha256_commitment")
        # the study builder hashes the serialized text with normalized line endings.
        matches[name] = commitment == hashlib.sha256(key.read_text().encode()).hexdigest()

    text = live.read_text() if live.is_file() else "{}"
    study = json.loads(text)
    clean = not any(field in text for field in ("y_true_gof", "true_mechanism", "expected_first_assay"))
    valid_live = not live.is_file() or study.get("n_cases") == len(study.get("cases", [])) == 40
    return {
        "passed": clean and valid_live and False not in matches.values() and (not strict or not missing),
        "live_protocol_version": study.get("protocol_version"),
        "n_cases": study.get("n_cases"),
        **matches,
        "zero_ground_truth_in_client_bundle": clean and live.is_file(),
        **({"missing": missing} if missing else {}),
    }


def run_automated_verification(root: Path | None = None, strict: bool = False) -> dict[str, Any]:
    """run the five release checks and return the cli report."""
    repo = root or ROOT
    files = _check_files(repo, strict)
    pred = SignFoldPredictor(artifact_dir=repo / "artifacts" / "models", device="cpu")
    checks = {
        "checksum_manifest": files,
        "live_checkpoint_inference_parity": _check_checkpoint(repo, pred),
        "recompute_401_unseen_clinical_and_selective_precision": _check_clinical(repo, pred),
        "recompute_1193_fresh_uniprot_mutagenesis": _check_uniprot(repo, pred),
        "blinded_study_cryptographic_integrity": _check_studies(repo, strict),
    }
    failures = [name for name, check in checks.items() if not check["passed"]]
    return {
        "all_passed": len(failures) == 0,
        "n_checks": len(checks),
        "n_failed": len(failures),
        "failed_checks": failures,
        "checks": checks,
    }
