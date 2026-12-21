"""live end-to-end verification of exported signfold v3.0 portable checkpoints on
classic bidirectional clinical missense pairs (generating standalone 3d html reports).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for cand in ["/content/project/src", str(Path(__file__).resolve().parents[2] / "src")]:
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from signfold.predictor import SignFoldPredictor

WORK = Path("/content/work_v3")
EXPORT = WORK / "export_v3_models"
REP_DIR = WORK / "results" / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    ("KCNJ11", "Q14654", "R201H", "GOF", "neonatal diabetes (atp-binding pocket)"),
    ("KCNJ11", "Q14654", "R301C", "LOF", "congenital hyperinsulinism (core destabilizing)"),
    ("GCK", "P35557", "V455M", "GOF", "activating hyperinsulinism (allosteric switch)"),
    ("GCK", "P35557", "F260S", "LOF", "mody2 diabetes (hydrophobic core)"),
    ("CASR", "P41180", "A116T", "GOF", "autosomal dominant hypocalcemia"),
    ("CASR", "P41180", "R185Q", "LOF", "familial hypocalciuric hypercalcemia"),
    ("BRAF", "P15056", "V600E", "GOF", "oncogenic kinase activation loop"),
    ("TP53", "P04637", "R175H", "LOF", "structural core tumor suppressor loss"),
]


def main() -> None:
    pred = SignFoldPredictor(artifact_dir=EXPORT, thermompnn_dir="/content/ThermoMPNN")
    rows = []
    for gene, uid, var, truth, note in CASES:
        pdb_cands = list((WORK / "data" / "af2_pdb").glob(f"AF-{uid}-F1-model_*.pdb"))
        pdb_p = pdb_cands[0] if pdb_cands else None
        html_p = REP_DIR / f"report_{gene}_{var}.html"
        res = pred.predict_variant(
            variant=var, gene=gene, uniprot_id=uid,
            pdb_path=pdb_p, alpha=0.10, html_out=html_p,
        )
        res["expected_mechanism"] = truth
        res["clinical_note"] = note
        rows.append(res)
        print(
            f"  {gene:7s} {var:6s} [{truth:3s}] | path={res['p_pathogenic']:.3f} | "
            f"wg={res['p_gof_within_gene']:.3f} | site={res['p_gof_site']:.3f} | "
            f"full_noGN={res['p_gof_full_no_gnomad']:.3f} | full={res['p_gof_full']:.3f} | "
            f"call={res['conformal_call']}",
            flush=True,
        )

    out_json = WORK / "results" / "v3_live_clinical_verification.json"
    out_json.write_text(json.dumps(rows, indent=2))
    print(f"saved {out_json} and {len(rows)} interactive 3d html reports in {REP_DIR}", flush=True)


if __name__ == "__main__":
    main()
