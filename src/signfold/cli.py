"""command-line interface for signfold missense mechanism prediction, verification, and blinded studies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from signfold.predictor import DEFAULT_ARTIFACT_DIR, SignFoldPredictor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="signfold",
        description="disentangled 3d biophysical prediction of gain-of-function vs loss-of-function missense variants",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser("predict", help="predict mechanism for a single missense variant")
    p_pred.add_argument("--gene", type=str, default=None, help="human hgnc gene symbol (e.g. KCNJ11)")
    p_pred.add_argument("--uniprot", type=str, default=None, help="uniprot accession (e.g. Q14654)")
    p_pred.add_argument("--variant", type=str, required=True, help="missense substitution (e.g. R201H)")
    p_pred.add_argument("--pdb", type=str, default=None, help="optional custom pdb path")
    p_pred.add_argument("--alpha", type=float, default=0.10, choices=[0.05, 0.10, 0.15, 0.20], help="conformal error target")
    p_pred.add_argument("--prior-gof", type=float, default=None, help="optional cohort gof prior (default: 0.118 calibration base rate)")
    p_pred.add_argument("--html", type=str, default=None, help="optional output path for interactive 3d html report")
    p_pred.add_argument("--json-out", type=str, default=None, help="optional output json file")
    p_pred.add_argument("--artifact-dir", type=str, default=str(DEFAULT_ARTIFACT_DIR))
    p_pred.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu")

    p_info = sub.add_parser("info", help="show loaded model manifest and conformal thresholds")
    p_info.add_argument("--artifact-dir", type=str, default=str(DEFAULT_ARTIFACT_DIR))

    p_ver = sub.add_parser("verify", help="run automated reproducibility and checksum verification")
    p_ver.add_argument("--strict", action="store_true", help="require checksum manifest and blinded study integrity")
    p_ver.add_argument("--json-out", type=str, default=None, help="optional output json path")

    p_study = sub.add_parser("study", help="manage or unblind double-blinded crossover researcher evaluations")
    study_sub = p_study.add_subparsers(dest="study_cmd", required=True)
    p_seval = study_sub.add_parser("evaluate", help="unblind and statistically evaluate submission json files")
    p_seval.add_argument("--submissions", type=str, nargs="+", required=True, help="submission json files or directories")
    p_seval.add_argument("--answer-key", type=str, required=True, help="sealed study_answer_key_sealed.json path")
    p_seval.add_argument("--json-out", type=str, default=None, help="optional output summary json path")

    args = parser.parse_args(argv)

    if args.cmd == "info":
        mpath = Path(args.artifact_dir) / "manifest.json"
        if not mpath.exists():
            print(f"manifest not found at {mpath}", file=sys.stderr)
            return 1
        data = json.loads(mpath.read_text())
        info = {
            "version": data.get("version", "1.0"),
            "n_site_features": len(data.get("site_cols", [])),
            "n_prot_features": len(data.get("prot_cols", data.get("gene_cols", []))),
            "n_gnomad_features": len(data.get("gnomad_cols", [])),
            "n_nn_folds": len(data.get("nn_checkpoints", [])),
            "selective_calibrators": data.get("selective_calibrators", {}),
            "mondrian_coverage_calibrators": data["conformal_calibrators"],
        }
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "verify":
        from signfold.verify import run_automated_verification

        rep = run_automated_verification(strict=bool(args.strict))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_passed"] else 1

    if args.cmd == "study" and args.study_cmd == "evaluate":
        from signfold.blinded_study import evaluate_blinded_submissions

        subs = []
        for s_arg in args.submissions:
            p = Path(s_arg)
            if p.is_dir():
                for fp in sorted(p.glob("*.json")):
                    subs.append(json.loads(fp.read_text()))
            else:
                subs.append(json.loads(p.read_text()))
        rep = evaluate_blinded_submissions(subs, Path(args.answer_key))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "predict":
        if not args.gene and not args.uniprot:
            parser.error("provide --gene or --uniprot")
        pred = SignFoldPredictor(artifact_dir=args.artifact_dir, device=args.device)
        res = pred.predict_variant(
            variant=args.variant,
            gene=args.gene,
            uniprot_id=args.uniprot,
            pdb_path=args.pdb,
            alpha=args.alpha,
            prior_gof=args.prior_gof,
            html_out=args.html,
        )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
