"""command-line interface for signfold missense mechanism prediction, verification, and blinded studies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from signfold.paths import DEFAULT_ARTIFACT_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signfold",
        description="predict gain or loss of function for human missense variants",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser("predict", help="predict mechanism for a single missense variant")
    p_pred.add_argument("--gene", help="human hgnc gene symbol (e.g. KCNJ11)")
    p_pred.add_argument("--uniprot", help="uniprot accession (e.g. Q14654)")
    p_pred.add_argument("--variant", required=True, help="missense substitution (e.g. R201H)")
    p_pred.add_argument("--pdb", help="optional custom pdb path")
    p_pred.add_argument(
        "--alpha", type=float, default=0.10, choices=[0.05, 0.10, 0.15, 0.20], help="conformal error target"
    )
    p_pred.add_argument(
        "--prior-gof",
        type=float,
        default=None,
        help="optional cohort gof prior (default: 0.118 calibration base rate)",
    )
    p_pred.add_argument("--html", help="optional output path for interactive 3d html report")
    p_pred.add_argument("--json-out", help="optional output json file")
    p_pred.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p_pred.add_argument("--device", help="cuda, mps, or cpu")

    p_info = sub.add_parser("info", help="show loaded model manifest and conformal thresholds")
    p_info.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))

    p_ver = sub.add_parser("verify", help="verify model files and benchmark results")
    p_ver.add_argument(
        "--strict", action="store_true", help="require checksum manifest and blinded study integrity"
    )
    p_ver.add_argument("--json-out", help="optional output json path")

    p_study = sub.add_parser("study", help="evaluate blinded study submissions")
    study_sub = p_study.add_subparsers(dest="study_cmd", required=True)
    p_seval = study_sub.add_parser("evaluate", help="unblind and statistically evaluate submission json files")
    p_seval.add_argument("--submissions", nargs="+", required=True, help="submission json files or directories")
    p_seval.add_argument("--answer-key", required=True, help="sealed study_answer_key_sealed.json path")
    p_seval.add_argument("--json-out", help="optional output summary json path")

    return parser


def _read_submissions(paths: list[str]) -> list[dict]:
    """read each directory in a stable order, preserving command-line order."""
    submissions = []
    for path in map(Path, paths):
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        submissions.extend(json.loads(file.read_text()) for file in files)
    return submissions


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    status = 0

    if args.cmd == "info":
        mpath = Path(args.artifact_dir) / "manifest.json"
        if not mpath.exists():
            print(f"manifest not found at {mpath}", file=sys.stderr)
            return 1
        data = json.loads(mpath.read_text())
        report = {
            "version": data.get("version", "1.0"),
            "n_site_features": len(data.get("site_cols", [])),
            "n_prot_features": len(data.get("prot_cols", data.get("gene_cols", []))),
            "n_gnomad_features": len(data.get("gnomad_cols", [])),
            "n_nn_folds": len(data.get("nn_checkpoints", [])),
            "selective_calibrators": data.get("selective_calibrators", {}),
            "mondrian_coverage_calibrators": data["conformal_calibrators"],
        }

    elif args.cmd == "verify":
        from signfold.verify import run_automated_verification

        report = run_automated_verification(strict=args.strict)
        status = 0 if report["all_passed"] else 1

    elif args.cmd == "study":
        from signfold.blinded_study import evaluate_blinded_submissions

        report = evaluate_blinded_submissions(_read_submissions(args.submissions), Path(args.answer_key))

    else:
        if not args.gene and not args.uniprot:
            parser.error("provide --gene or --uniprot")

        # help, study and manifest commands don't need the model runtime.
        from signfold.predictor import SignFoldPredictor

        pred = SignFoldPredictor(artifact_dir=args.artifact_dir, device=args.device)
        report = pred.predict_variant(
            variant=args.variant,
            gene=args.gene,
            uniprot_id=args.uniprot,
            pdb_path=args.pdb,
            alpha=args.alpha,
            prior_gof=args.prior_gof,
            html_out=args.html,
        )

    output = json.dumps(report, indent=2)
    if getattr(args, "json_out", None):
        Path(args.json_out).write_text(output)
    print(output)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
