"""shared defaults for a local checkout and its download cache."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = ROOT / "artifacts" / "models"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "signfold"
