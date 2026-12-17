"""Where the raw and processed tables of KIT, CMU, Stanford NCA and NASA live, and their datasheet facts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw"              # files exactly as downloaded
PROCESSED_DIR = REPO_ROOT / "data" / "processed"  # one standardized parquet per cell
DATASETS_YAML = REPO_ROOT / "configs" / "datasets.yaml"
