"""command-line interface for signfold missense mechanism prediction and 3d reports."""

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
    p_pred.add_argument("--html", type=str, default=None, help="optional output path for interactive 3d html report")
    p_pred.add_argument("--json-out", type=str, default=None, help="optional output json file")
    p_pred.add_argument("--artifact-dir", type=str, default=str(DEFAULT_ARTIFACT_DIR))
    p_pred.add_argument("--device", type=str, default=None, help="cuda, mps, or cpu")

    p_info = sub.add_parser("info", help="show loaded model manifest and conformal thresholds")
    p_info.add_argument("--artifact-dir", type=str, default=str(DEFAULT_ARTIFACT_DIR))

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
            html_out=args.html,
        )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
