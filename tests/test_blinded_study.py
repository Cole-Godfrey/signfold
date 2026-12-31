"""blinded case assignments and scoring."""

from __future__ import annotations

from pathlib import Path


def test_blinded_study_crossover_and_unblinding(tmp_path: Path):
    """verify deterministic crossover assignment and paired unblinding statistics."""
    import json

    from signfold.blinded_study import (
        assign_crossover_sequence,
        evaluate_blinded_submissions,
    )

    # deterministic sequence assignment should be stable and cover both AB and BA
    seqs = [assign_crossover_sequence(f"researcher_{i}") for i in range(20)]
    assert assign_crossover_sequence("researcher_0") == seqs[0]
    assert "AB" in seqs and "BA" in seqs

    # build a minimal sealed answer key for 10 cases (5 block A, 5 block B)
    answers = []
    for i in range(10):
        y = 1 if i % 2 == 0 else 0
        answers.append(
            {
                "case_id": f"CASE-{i + 1:02d}",
                "block": "A" if i < 5 else "B",
                "domain_type": "clinical_unseen_gene" if i < 6 else "experimental_mutagenesis_unseen_gene",
                "y_true_gof": y,
                "expected_first_assay": "activity_gating" if y == 1 else "stability_expression",
            }
        )
    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps({"answers": answers}))

    # two counterbalanced evaluators where treatment avoids wrong-direction errors
    subs = []
    for pid, seq in [("eval_1", "AB"), ("eval_2", "BA")]:
        resps = []
        for a in answers:
            arm = (
                ("control" if a["block"] == "A" else "treatment")
                if seq == "AB"
                else ("treatment" if a["block"] == "A" else "control")
            )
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
            resps.append(
                {
                    "case_id": a["case_id"],
                    "arm": arm,
                    "decision": dec,
                    "p_gof_estimate": p_est,
                    "first_assay": assay,
                }
            )
        subs.append(
            {"participant_id": pid, "participant_type": "synthetic_test", "sequence": seq, "responses": resps}
        )

    rep = evaluate_blinded_submissions(subs, key_path, n_boot=200, seed=7)
    assert rep["n_participants"] == 2
    assert rep["overall_treatment"]["net_benefit_H4"] > rep["overall_control"]["net_benefit_H4"]
    assert (
        rep["overall_treatment"]["wrong_direction_error_rate"]
        < rep["overall_control"]["wrong_direction_error_rate"]
    )
    assert rep["paired_case_level_tests"]["net_benefit_H4"]["improved"] is True
    assert rep["paired_case_level_tests"]["brier"]["improved"] is True
    assert (
        rep["high_stakes_H9_summary"]["overall_treatment_nb_H9"]
        > rep["high_stakes_H9_summary"]["overall_control_nb_H9"]
    )
    assert rep["assay_non_interface_control_test"]["improved"] is True
