"""unit and mathematical invariant tests for signfold."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from signfold.biophysics import (
    blosum62_score,
    compute_aa_substitution_features,
    grantham_distance,
    within_protein_normalize,
)
from signfold.conformal import MondrianConformalCalibrator, SelectiveRiskCalibrator
from signfold.graph_features import (
    K_NEIGHBORS,
    NBR_EDGE_DIM,
    NBR_NODE_DIM,
    _backbone_frames,
    extract_knn_subgraph,
)
from pathlib import Path
from signfold.cli import main as cli_main
from signfold.metrics import (
    evaluate_within_gene_bidirectional,
    paired_gene_cluster_bootstrap_auc_diff,
    paired_gene_cluster_bootstrap_metric_diff,
    paired_within_gene_comparison,
)
from signfold.models import CompactSignFold3D, SignFoldNet, within_gene_pairwise_rank_loss
from signfold.predictor import DEFAULT_ARTIFACT_DIR, SignFoldPredictor, parse_variant_string
from signfold.report import render_variant_html_report


def test_aa_substitution_biophysics():
    f = compute_aa_substitution_features("R", "D")
    assert f["aa_charge_reversal"] == 1.0
    assert f["aa_charge_delta"] == -2.0
    assert blosum62_score("W", "W") == 11.0
    assert grantham_distance("A", "A") == 0.0
    assert grantham_distance("C", "W") > 200.0


def test_within_protein_normalize_invariance():
    x = np.array([1.0, 2.0, 3.0, 10.0, 20.0], dtype=np.float32)
    z1, p1 = within_protein_normalize(x)
    # affine shift + positive scaling leaves both z-score and percentile invariant
    z2, p2 = within_protein_normalize(3.5 * x + 100.0)
    assert np.allclose(z1, z2, atol=1e-5)
    assert np.allclose(p1, p2, atol=1e-5)
    assert p1.min() == 0.0 and p1.max() == 1.0


def test_knn_subgraph_strict_se3_invariance():
    """apply random 3d rotation + translation and assert exact invariance of graph edges."""
    rng = np.random.default_rng(7)
    L = 40
    resnums = np.arange(1, L + 1, dtype=np.int32)
    ca = np.cumsum(rng.normal(0.0, 3.8, size=(L, 3)), axis=0).astype(np.float32)
    n_xyz = ca + rng.normal(0.0, 1.2, size=(L, 3)).astype(np.float32)
    c_xyz = ca + rng.normal(0.0, 1.2, size=(L, 3)).astype(np.float32)
    cb = ca + rng.normal(0.0, 1.5, size=(L, 3)).astype(np.float32)
    node_feats = rng.normal(0.0, 1.0, size=(L, NBR_NODE_DIM)).astype(np.float32)

    frames1 = _backbone_frames(n_xyz, ca, c_xyz)
    nd1, ed1, mk1 = extract_knn_subgraph(15, resnums, ca, cb, frames1, node_feats, cKDTree(cb), k=K_NEIGHBORS)

    # random rigid motion (rotation R in SO(3) + translation t)
    R = Rotation.random(random_state=123).as_matrix().astype(np.float32)
    t = np.array([42.5, -19.3, 88.1], dtype=np.float32)
    ca2 = ca @ R.T + t
    n2 = n_xyz @ R.T + t
    c2 = c_xyz @ R.T + t
    cb2 = cb @ R.T + t

    frames2 = _backbone_frames(n2, ca2, c2)
    nd2, ed2, mk2 = extract_knn_subgraph(15, resnums, ca2, cb2, frames2, node_feats, cKDTree(cb2), k=K_NEIGHBORS)

    assert np.array_equal(mk1, mk2)
    assert np.allclose(nd1, nd2, atol=1e-5)
    assert np.allclose(ed1, ed2, atol=1e-4)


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
    gc_eq = paired_gene_cluster_bootstrap_metric_diff(y, s_good, s_rand, genes, metric="auroc", equal_gene_weight=True, n_boot=300, seed=2)
    gc_ap = paired_gene_cluster_bootstrap_metric_diff(y, s_good, s_rand, genes, metric="auprc", equal_gene_weight=True, n_boot=300, seed=3)
    wg = paired_within_gene_comparison(y, s_good, s_rand, genes, min_per_class=2, n_boot=300, seed=1)
    assert gc["n_genes"] == 20 and gc["delta"] > 0.25 and gc["p_value"] < 0.05
    assert gc_eq["n_genes"] == 20 and gc_eq["delta"] > 0.25 and gc_eq["p_value"] < 0.05
    assert gc_ap["n_genes"] == 20 and gc_ap["delta"] > 0.20 and gc_ap["p_value"] < 0.05
    assert wg["n_genes"] == 20 and wg["delta_mean"] > 0.25 and wg["wilcoxon_p"] < 0.01


def test_mondrian_conformal_class_conditional_coverage():
    """verify finite-sample mondrian coverage holds separately for rare gof and common lof."""
    rng = np.random.default_rng(42)
    n_cal, n_test = 4000, 4000
    y_cal = (rng.random(n_cal) < 0.12).astype(int)
    p_cal = np.clip(0.25 + 0.45 * y_cal + rng.normal(0, 0.22, n_cal), 0.01, 0.99)
    y_te = (rng.random(n_test) < 0.12).astype(int)
    p_te = np.clip(0.25 + 0.45 * y_te + rng.normal(0, 0.22, n_test), 0.01, 0.99)

    for alpha in (0.05, 0.10, 0.20):
        cal = MondrianConformalCalibrator.fit(y_cal, p_cal, alpha=alpha)
        ev = cal.evaluate(y_te, p_te)
        # finite-sample exchangeable coverage should sit within small sampling slack of 1 - alpha
        assert ev["empirical_coverage_lof"] >= (1.0 - alpha) - 0.025
        assert ev["empirical_coverage_gof"] >= (1.0 - alpha) - 0.035


def test_selective_risk_calibrator_prevents_false_confident_gof():
    """verify precision-controlled calibrator never calls p_gof=0.28 CONFIDENT_GOF and meets lof precision."""
    rng = np.random.default_rng(123)
    n_genes = 120
    genes = np.repeat([f"G{i}" for i in range(n_genes)], 20)
    # 88:12 imbalance mimicking glof with moderate gof score separation (tail max ~0.55)
    g_prob = rng.beta(0.4, 3.0, size=n_genes)
    y_cal = np.concatenate([(rng.random(20) < gp).astype(int) for gp in g_prob])
    p_cal = np.clip(0.06 + 0.28 * y_cal + rng.normal(0, 0.09, len(y_cal)), 0.005, 0.62)

    cal = SelectiveRiskCalibrator.fit(y_cal, p_cal, genes, alpha=0.10, min_genes=10, n_boot=300, seed=42)
    # lof threshold must obey variant-level posterior floor (<= 0.10 for 90% precision)
    assert cal.tau_lof <= 0.10
    # gof threshold must never fall below 0.50, and must abstain when precision cannot reach 0.90
    assert cal.tau_gof >= 0.50
    calls = cal.predict_calls(np.array([0.04, 0.275, 0.281, 0.49]))
    assert calls[1] != "CONFIDENT_GOF"
    assert calls[2] != "CONFIDENT_GOF"
    assert calls[3] != "CONFIDENT_GOF"
    # round-trip serialization preserves exact thresholds and flags
    cal2 = SelectiveRiskCalibrator.from_dict(cal.to_dict())
    assert cal2.tau_lof == cal.tau_lof and cal2.tau_gof == cal.tau_gof
    assert cal2.gof_calling_supported == cal.gof_calling_supported


def test_signfold_net_forward_backward_and_rank_loss():
    torch.manual_seed(0)
    B = 16
    net = SignFoldNet(site_scalar_dim=40, gene_scalar_dim=12, d_model=64, dropout=0.1)
    batch = {
        "site_scalars": torch.randn(B, 40),
        "gene_scalars": torch.randn(B, 12),
        "h_wt_site": torch.randn(B, 1280),
        "dh_site": torch.randn(B, 1280),
        "dh_3d": torch.randn(B, 1280),
        "h_prot_mean": torch.randn(B, 1280),
        "nbr_nodes": torch.randn(B, K_NEIGHBORS, NBR_NODE_DIM),
        "nbr_edges": torch.randn(B, K_NEIGHBORS, NBR_EDGE_DIM),
        "nbr_mask": torch.ones(B, K_NEIGHBORS, dtype=torch.bool),
        "mpnn_site": torch.randn(B, 128),
    }
    out = net(batch)
    y_dir = torch.tensor([1, 1, 0, 0] * 4, dtype=torch.float32)
    gene_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    loss_rank = within_gene_pairwise_rank_loss(out["logit_site"], y_dir, gene_ids)
    assert loss_rank.item() > 0.0
    total = loss_rank + out["logit_path"].pow(2).mean() + out["logit_gene"].pow(2).mean() + out["logit_full"].pow(2).mean()
    total.backward()
    # confirm gene_enc parameters received gradient and site head received gradient
    assert net.site_dir_head.weight.grad is not None
    assert net.gene_enc[-1].weight.grad is not None


def test_compact_signfold3d_forward_backward():
    torch.manual_seed(1)
    B = 8
    net = CompactSignFold3D(site_scalar_dim=40, svd_esm_dim=192, d_model=64, dropout=0.1)
    out = net({
        "site_scalars": torch.randn(B, 40),
        "esm_svd": torch.randn(B, 192),
        "nbr_nodes": torch.randn(B, K_NEIGHBORS, NBR_NODE_DIM),
        "nbr_edges": torch.randn(B, K_NEIGHBORS, NBR_EDGE_DIM),
        "nbr_mask": torch.ones(B, K_NEIGHBORS, dtype=torch.bool),
    })
    loss = out["logit_site"].pow(2).mean() + out["logit_path"].pow(2).mean()
    loss.backward()
    assert net.site_dir_head.weight.grad is not None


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
        "ddg_pred": -0.2, "ddg_z_prot": -1.5, "ddg_site_mean_z": -1.0,
        "mpnn_ctx_llr": 1.0, "mpnn_ctx_llr_z_prot": 2.0, "esm2_wt_llr": -5.0, "esm2_llr_z_prot": -1.2,
        "saprot_llr": -4.8, "saprot_llr_z_prot": -1.1,
        "pesto_prot": 0.78, "pesto_lig": 0.62, "pesto_any_max": 0.78, "up_dist3d_any_func": 3.5, "up_dist3d_bind": 3.5,
        "rsa": 0.70, "rsa_z": 1.5, "plddt": 72.0, "plddt_z": -1.0, "cn8": 4.0, "cn8_z": -1.2,
        "biophys_struct_gof_index_zs": 1.8, "zs_3d_struct_index": 1.8,
    }
    lof_f = {
        "ddg_pred": 3.4, "ddg_z_prot": 2.8, "ddg_site_mean_z": 2.0,
        "mpnn_ctx_llr": -5.6, "mpnn_ctx_llr_z_prot": -2.5, "esm2_wt_llr": -11.0, "esm2_llr_z_prot": -2.5,
        "saprot_llr": -10.5, "saprot_llr_z_prot": -2.4,
        "pesto_prot": 0.02, "pesto_lig": 0.01, "pesto_any_max": 0.02, "up_dist3d_any_func": 32.0, "up_dist3d_bind": 35.0,
        "rsa": 0.01, "rsa_z": -1.5, "plddt": 98.0, "plddt_z": 1.2, "cn8": 15.0, "cn8_z": 1.8,
        "biophys_struct_gof_index_zs": -2.2, "zs_3d_struct_index": -2.2,
    }

    r_gof = pred.predict_from_precomputed_features(
        gof_f, gene_f, h_wt, dh_s, dh_3, h_pm, nbr_n, nbr_e, nbr_m,
        ref_aa="E", pos=442, alt_aa="K", gene="GCK", uniprot_id="P35557", alpha=0.10,
    )
    r_lof = pred.predict_from_precomputed_features(
        lof_f, gene_f, h_wt, dh_s, dh_3, h_pm, nbr_n, nbr_e, nbr_m,
        ref_aa="F", pos=260, alt_aa="S", gene="GCK", uniprot_id="P35557", alpha=0.10,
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
    render_variant_html_report(r_gof, "ATOM      1  CA  GLU A 442       0.000   0.000   0.000  1.00 80.00           C\nEND\n", html_out)
    txt = html_out.read_text()
    assert "3Dmol" in txt and "GCK E442K" in txt


def test_blinded_study_crossover_and_unblinding(tmp_path: Path):
    """verify deterministic crossover assignment and paired unblinding statistics."""
    import json
    from signfold.blinded_study import assign_crossover_sequence, evaluate_blinded_submissions

    # deterministic sequence assignment should be stable and cover both AB and BA
    seqs = [assign_crossover_sequence(f"researcher_{i}") for i in range(20)]
    assert assign_crossover_sequence("researcher_0") == seqs[0]
    assert "AB" in seqs and "BA" in seqs

    # build a minimal sealed answer key for 10 cases (5 block A, 5 block B)
    answers = []
    for i in range(10):
        y = 1 if i % 2 == 0 else 0
        answers.append({
            "case_id": f"CASE-{i+1:02d}",
            "block": "A" if i < 5 else "B",
            "domain_type": "clinical_unseen_gene" if i < 6 else "experimental_mutagenesis_unseen_gene",
            "y_true_gof": y,
            "expected_first_assay": "activity_gating" if y == 1 else "stability_expression",
        })
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps({"answers": answers}))

    # two counterbalanced evaluators where treatment avoids wrong-direction errors
    subs = []
    for pid, seq in [("eval_1", "AB"), ("eval_2", "BA")]:
        resps = []
        for a in answers:
            arm = ("control" if a["block"] == "A" else "treatment") if seq == "AB" else ("treatment" if a["block"] == "A" else "control")
            y = a["y_true_gof"]
            if arm == "treatment":
                dec = "CALL_GOF" if y == 1 else "CALL_LOF"
                p_est = 0.85 if y == 1 else 0.10
                assay = a["expected_first_assay"]
            else:
                # control arm makes frequent wrong-direction errors
                dec = "CALL_LOF" if y == 1 else "CALL_GOF"
                p_est = 0.40 if y == 1 else 0.60
                assay = "interface_binding"
            resps.append({"case_id": a["case_id"], "arm": arm, "decision": dec, "p_gof_estimate": p_est, "first_assay": assay})
        subs.append({"participant_id": pid, "participant_type": "synthetic_test", "sequence": seq, "responses": resps})

    rep = evaluate_blinded_submissions(subs, key_path, n_boot=200, seed=7)
    assert rep["n_participants"] == 2
    assert rep["overall_treatment"]["net_benefit_H4"] > rep["overall_control"]["net_benefit_H4"]
    assert rep["overall_treatment"]["wrong_direction_error_rate"] < rep["overall_control"]["wrong_direction_error_rate"]
    assert rep["paired_case_level_tests"]["net_benefit_H4"]["improved"] is True
    assert rep["paired_case_level_tests"]["brier"]["improved"] is True
    assert rep["high_stakes_H9_summary"]["overall_treatment_nb_H9"] > rep["high_stakes_H9_summary"]["overall_control_nb_H9"]
    assert rep["assay_non_interface_control_test"]["improved"] is True


def test_bayes_prior_adjustment_and_site_vs_prior_conflict_guard():
    """verify exact prior-free bayes lr math and zero-parameter site-vs-prior conflict guard."""
    from signfold.conformal import (
        DEFAULT_CALIBRATION_GOF_BASE_RATE,
        adjust_probability_for_prior,
        bayes_likelihood_ratio,
        evaluate_conflict_and_prior_guard,
    )

    pi0 = DEFAULT_CALIBRATION_GOF_BASE_RATE
    # identity at calibration base rate
    assert bayes_likelihood_ratio(pi0, pi0) == pytest.approx(1.0, abs=1e-6)
    assert adjust_probability_for_prior(0.305, pi0, pi0) == pytest.approx(0.305, abs=1e-6)
    # p=0.305 under 11.8% base rate corresponds to lr ~3.28x (>75% under 50:50 prior)
    assert bayes_likelihood_ratio(0.305, pi0) > 3.0
    assert adjust_probability_for_prior(0.305, 0.50, pi0) > 0.75

    # idh1 g97d pattern: gene prior pulls p_full<=0.10 while 3d site favors gof (p_wg=0.170 > pi0)
    g_conflict = evaluate_conflict_and_prior_guard(
        p_gof_full=0.094, p_gof_within_gene=0.170, tau_lof=0.10, tau_gof=1.01,
        lof_supported=True, gof_supported=False, base_rate=pi0,
    )
    assert g_conflict["site_vs_prior_conflict"] is True
    assert g_conflict["prior_adjusted_selective_call"] == "DEFER_SITE_PRIOR_CONFLICT"

    # gli1 r113q pattern under 50:50 prior shift: p_full=0.073 has mild lr=0.59 -> must defer under 50:50 prior
    g_shift = evaluate_conflict_and_prior_guard(
        p_gof_full=0.073, p_gof_within_gene=0.097, tau_lof=0.10, tau_gof=1.01,
        lof_supported=True, gof_supported=False, base_rate=pi0, prior_gof=0.50,
    )
    assert g_shift["site_vs_prior_conflict"] is False
    assert g_shift["p_gof_full_prior_adjusted"] > 0.30
    assert g_shift["prior_adjusted_selective_call"] == "DEFER_AMBIGUOUS"

    # strong lof consensus under natural prior stays confident_lof
    g_lof = evaluate_conflict_and_prior_guard(
        p_gof_full=0.024, p_gof_within_gene=0.069, tau_lof=0.10, tau_gof=1.01,
        lof_supported=True, gof_supported=False, base_rate=pi0,
    )
    assert g_lof["site_vs_prior_conflict"] is False
    assert g_lof["prior_adjusted_selective_call"] == "CONFIDENT_LOF"


def test_automated_verification_runs():
    """verify signfold verify executes live checkpoint parity and metric recomputation."""
    from signfold.verify import run_automated_verification

    rep = run_automated_verification(strict=False)
    assert "live_checkpoint_inference_parity" in rep["checks"]
    assert rep["checks"]["live_checkpoint_inference_parity"]["passed"] is True
