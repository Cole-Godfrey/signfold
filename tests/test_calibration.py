"""coverage, selective precision and prior adjustment."""

from __future__ import annotations

import numpy as np
import pytest

from signfold.conformal import MondrianConformalCalibrator, SelectiveRiskCalibrator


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
        p_gof_full=0.094,
        p_gof_within_gene=0.170,
        tau_lof=0.10,
        tau_gof=1.01,
        lof_supported=True,
        gof_supported=False,
        base_rate=pi0,
    )
    assert g_conflict["site_vs_prior_conflict"] is True
    assert g_conflict["prior_adjusted_selective_call"] == "DEFER_SITE_PRIOR_CONFLICT"

    # gli1 r113q pattern under 50:50 prior shift: p_full=0.073 has mild lr=0.59 -> must defer under 50:50 prior
    g_shift = evaluate_conflict_and_prior_guard(
        p_gof_full=0.073,
        p_gof_within_gene=0.097,
        tau_lof=0.10,
        tau_gof=1.01,
        lof_supported=True,
        gof_supported=False,
        base_rate=pi0,
        prior_gof=0.50,
    )
    assert g_shift["site_vs_prior_conflict"] is False
    assert g_shift["p_gof_full_prior_adjusted"] > 0.30
    assert g_shift["prior_adjusted_selective_call"] == "DEFER_AMBIGUOUS"

    # strong lof consensus under natural prior stays confident_lof
    g_lof = evaluate_conflict_and_prior_guard(
        p_gof_full=0.024,
        p_gof_within_gene=0.069,
        tau_lof=0.10,
        tau_gof=1.01,
        lof_supported=True,
        gof_supported=False,
        base_rate=pi0,
    )
    assert g_lof["site_vs_prior_conflict"] is False
    assert g_lof["prior_adjusted_selective_call"] == "CONFIDENT_LOF"
