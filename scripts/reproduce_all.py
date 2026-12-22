"""one-command automated reproduction and verification runner for signfold v3.2.

runs all deterministic verification stages from local artifacts without requiring a gpu:
  1. pytest unit, se(3)-invariance, conformal, selective-risk, and blinded-study tests
  2. signfold verify --strict (sha-256 checksums, live checkpoint parity, metric recomputation)
  3. novelty & added-value audit (if external baseline caches are present)
  4. quantitative clinical & wet-lab decision-utility evaluation
  5. publication figure regeneration directly from verified json artifacts.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"failed step '{label}' with exit code {res.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="reproduce and verify signfold results end-to-end")
    parser.add_argument("--full-audits", action="store_true", help="also rerun novelty and decision-utility audits (requires data/external_baselines)")
    args = parser.parse_args()

    py = sys.executable
    run_step([py, "-m", "pytest", "-v", "tests/test_signfold.py"], "1. automated test suite")
    run_step([py, "-m", "signfold.cli", "verify", "--strict"], "2. checksum, live checkpoint parity & benchmark verification")
    run_step([py, "scripts/evaluate_decision_utility.py"], "3. standalone clinical & wet-lab decision-utility evaluation")
    run_step([py, "scripts/generate_figures.py"], "4. regenerate all 6 figures from verified json artifacts")

    if args.full_audits:
        run_step([py, "scripts/audit_novelty_and_added_value.py"], "5. novelty, methodological ablation & orthogonal added-value audit")

    print("\nall requested signfold verification steps passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
