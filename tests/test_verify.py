"""release checks and failure handling."""

from __future__ import annotations

import json
from pathlib import Path

from signfold.paths import ROOT
from signfold.verify import (
    _check_files,
    _check_studies,
    generate_checksum_manifest,
    run_automated_verification,
)


def test_automated_verification_runs():
    report = run_automated_verification(strict=True)
    assert report["all_passed"], report["failed_checks"]
    checks = report["checks"]
    assert checks["live_checkpoint_inference_parity"]["n_unseen_variants_reexecuted"] == 30

    # the readme uses pooled scores on both datasets.
    clinical = checks["recompute_401_unseen_clinical_and_selective_precision"]
    experimental = checks["recompute_1193_fresh_uniprot_mutagenesis"]
    assert clinical["pooled_auroc"] > clinical["within_gene_auroc"]
    assert experimental["full_clinical_prior_auroc"] < experimental["within_gene_auroc"]


def test_manifest_detects_changed_files(tmp_path: Path):
    share = tmp_path / "data" / "shareable"
    share.mkdir(parents=True)
    sample = share / "sample.txt"
    sample.write_text("original")
    (share / "SHA256_MANIFEST.json").write_text(json.dumps(generate_checksum_manifest(tmp_path)))
    assert _check_files(tmp_path, strict=True)["passed"]

    sample.write_text("changed")
    check = _check_files(tmp_path, strict=True)
    assert not check["passed"]
    assert check["mismatches"] == ["data/shareable/sample.txt"]


def test_strict_verification_requires_all_studies(tmp_path: Path):
    # copy only the two pilot studies. the third study must not pass by default.
    audit = Path("results/v5_novelty_utility")
    for path in (
        Path("docs/blinded_study/study_cases_blinded.json"),
        audit / "study_cases_blinded.json",
        audit / "study_answer_key_sealed.json",
        audit / "pilot2_answer_key_sealed.json",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes((ROOT / path).read_bytes())

    assert _check_studies(tmp_path, strict=False)["passed"]
    check = _check_studies(tmp_path, strict=True)
    assert not check["passed"]
    assert check["multimodel80_v21_sha256_match"] is None
    assert str(audit / "multimodel80_cases_blinded.json") in check["missing"]
