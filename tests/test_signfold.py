"""public prediction api and reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from signfold.cli import main as cli_main
from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_EDGE_DIM,
    NBR_NODE_DIM,
)
from signfold.predictor import (
    DEFAULT_ARTIFACT_DIR,
    SignFoldPredictor,
    parse_variant_string,
)
from signfold.report import render_variant_html_report


def test_parse_variant_string():
    assert parse_variant_string("R201H") == ("R", 201, "H")
    assert parse_variant_string("p.E442K") == ("E", 442, "K")
    with pytest.raises(ValueError):
        parse_variant_string("A10A")


def test_trained_checkpoint_inference_and_html_report(tmp_path: Path):
    """verify real production checkpoints load cleanly and separate gof-like vs lof-like physics."""
    manifest = DEFAULT_ARTIFACT_DIR / "manifest.json"
    if not manifest.exists():
        pytest.skip("trained model artifacts not present locally")

    assert cli_main(["info", "--artifact-dir", str(DEFAULT_ARTIFACT_DIR)]) == 0
    pred = SignFoldPredictor(artifact_dir=DEFAULT_ARTIFACT_DIR, device="cpu")
    assert pred.version in {"2.1", "3.0", "3.1"}
    if pred.version == "2.1":
        assert len(pred.nn_models) == 5

    rng = np.random.default_rng(10)
    h_wt = rng.normal(0, 0.2, size=1280).astype(np.float32)
    dh_s = rng.normal(0, 0.1, size=1280).astype(np.float32)
    dh_3 = rng.normal(0, 0.1, size=1280).astype(np.float32)
    h_pm = np.zeros(1280, dtype=np.float32)
    nbr_n = np.zeros((K_NEIGHBORS, NBR_NODE_DIM), dtype=np.float32)
    nbr_e = np.zeros((K_NEIGHBORS, NBR_EDGE_DIM), dtype=np.float32)
    nbr_m = np.ones(K_NEIGHBORS, dtype=bool)
    gene_f = {c: 0.0 for c in pred.gene_cols}

    # synthetic gof-like (intact fold, positive mpnn ctx llr, interface/exposed) vs lof-like (destabilized buried core)
    gof_f = {
        "ddg_pred": -0.2,
        "ddg_z_prot": -1.5,
        "ddg_site_mean_z": -1.0,
        "mpnn_ctx_llr": 1.0,
        "mpnn_ctx_llr_z_prot": 2.0,
        "esm2_wt_llr": -5.0,
        "esm2_llr_z_prot": -1.2,
        "saprot_llr": -4.8,
        "saprot_llr_z_prot": -1.1,
        "pesto_prot": 0.78,
        "pesto_lig": 0.62,
        "pesto_any_max": 0.78,
        "up_dist3d_any_func": 3.5,
        "up_dist3d_bind": 3.5,
        "rsa": 0.70,
        "rsa_z": 1.5,
        "plddt": 72.0,
        "plddt_z": -1.0,
        "cn8": 4.0,
        "cn8_z": -1.2,
        "biophys_struct_gof_index_zs": 1.8,
        "zs_3d_struct_index": 1.8,
    }
    lof_f = {
        "ddg_pred": 3.4,
        "ddg_z_prot": 2.8,
        "ddg_site_mean_z": 2.0,
        "mpnn_ctx_llr": -5.6,
        "mpnn_ctx_llr_z_prot": -2.5,
        "esm2_wt_llr": -11.0,
        "esm2_llr_z_prot": -2.5,
        "saprot_llr": -10.5,
        "saprot_llr_z_prot": -2.4,
        "pesto_prot": 0.02,
        "pesto_lig": 0.01,
        "pesto_any_max": 0.02,
        "up_dist3d_any_func": 32.0,
        "up_dist3d_bind": 35.0,
        "rsa": 0.01,
        "rsa_z": -1.5,
        "plddt": 98.0,
        "plddt_z": 1.2,
        "cn8": 15.0,
        "cn8_z": 1.8,
        "biophys_struct_gof_index_zs": -2.2,
        "zs_3d_struct_index": -2.2,
    }

    r_gof = pred.predict_from_precomputed_features(
        gof_f,
        gene_f,
        h_wt,
        dh_s,
        dh_3,
        h_pm,
        nbr_n,
        nbr_e,
        nbr_m,
        ref_aa="E",
        pos=442,
        alt_aa="K",
        gene="GCK",
        uniprot_id="P35557",
        alpha=0.10,
    )
    r_lof = pred.predict_from_precomputed_features(
        lof_f,
        gene_f,
        h_wt,
        dh_s,
        dh_3,
        h_pm,
        nbr_n,
        nbr_e,
        nbr_m,
        ref_aa="F",
        pos=260,
        alt_aa="S",
        gene="GCK",
        uniprot_id="P35557",
        alpha=0.10,
    )

    assert r_gof["p_gof_within_gene"] > r_lof["p_gof_within_gene"]
    assert r_gof["p_gof_site"] > r_lof["p_gof_site"]
    assert r_gof["conformal_call"] in {"CONFIDENT_GOF", "CONFIDENT_LOF", "DEFER_AMBIGUOUS", "NEUTRAL"}
    if pred.version == "3.1":
        # v3.1 exposes precision-controlled selective calling separately from mondrian coverage sets
        assert "selective_direction_call" in r_gof
        assert "mondrian_coverage_set" in r_gof
        assert "pathogenicity_call" in r_gof
        # verify shipped v3.1 calibrator refuses to emit CONFIDENT_GOF at p_gof=0.28 (the old bug)
        sel10 = pred.selective_calibrators["alpha_0.10"]
        assert sel10.predict_calls(np.array([0.2748, 0.2814])) == ["DEFER_AMBIGUOUS", "DEFER_AMBIGUOUS"]
    assert len(r_gof["rationale"]) >= 2

    html_out = tmp_path / "test_report.html"
    render_variant_html_report(
        r_gof, "ATOM      1  CA  GLU A 442       0.000   0.000   0.000  1.00 80.00           C\nEND\n", html_out
    )
    txt = html_out.read_text()
    assert "3Dmol" in txt and "GCK E442K" in txt


@pytest.mark.parametrize("version", ["2.1", "3.1"])
def test_prediction_dispatch_without_downloads(version, tmp_path, monkeypatch):
    """exercise both entry points while keeping external models offline."""
    from signfold._inference import features, legacy

    predictor = SignFoldPredictor(device="cpu", cache_dir=tmp_path / "cache")
    assert not predictor.cache_dir.exists()
    monkeypatch.setattr(predictor, "version", version)
    monkeypatch.setattr(predictor, "_ensure_foundation_models", lambda: None)
    pdb = tmp_path / "input.pdb"
    pdb.write_text("example")
    html = tmp_path / "report.html"

    def render(result, structure, path):
        assert structure == "example"
        path.write_text(result["version"])

    monkeypatch.setattr("signfold.predictor.render_variant_html_report", render)
    if version == "3.1":
        monkeypatch.setattr(features, "extract_v3_features", lambda *args: {"sample": version})
        method = "predict_v3_from_features"
    else:
        monkeypatch.setattr(legacy, "extract_legacy_features", lambda *args: {"sample": version})
        method = "predict_from_precomputed_features"

    def score(**inputs):
        assert inputs["pos"] == 1
        assert inputs["gene"] == "custom"
        return {"version": inputs["sample"]}

    monkeypatch.setattr(predictor, method, score)
    result = predictor.predict_variant("A1V", sequence="A", pdb_path=pdb, html_out=html)
    assert result == {"version": version, "html_report": str(html)}
    assert html.read_text() == version
