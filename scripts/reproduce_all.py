"""run the release checks, recompute the decision analysis and regenerate figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, *args: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    result = subprocess.run([sys.executable, *args], cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-audits",
        action="store_true",
        help="also compare models using the original v3, v4 and external baseline tables",
    )
    args = parser.parse_args()

    run_step("tests", "-m", "pytest", "-q", "tests")
    run_step("verification", "-m", "signfold.cli", "verify", "--strict")
    if args.full_audits:
        run_step("model comparisons", "scripts/audit_novelty_and_added_value.py")

    # render last so the plots always use the latest audit.
    run_step("decision analysis", "scripts/evaluate_decision_utility.py")
    run_step("figures", "scripts/generate_figures.py")


if __name__ == "__main__":
    main()
