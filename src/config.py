"""Centralized configuration for HPA to TS."""

from pathlib import Path

# Project root (parent of src/)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / 'data'
EXT_DIR = PROJECT_ROOT / "external_data"

# Default data paths
RES_DIR = PROJECT_ROOT / "results"
ML_DIR = PROJECT_ROOT / "results" / "ml"


# Thresholds
MIN_CELLS = 50
MIN_GENES_PER_TISSUE = 100

# IHC score mapping
SCORE_MAP = {"High": 3, "Medium": 2, "Low": 1, "Not detected": 0}

# Brain tissues
BRAIN_TISSUES = frozenset({
    "Caudate", "Cerebellum", "Cerebral cortex", "Hippocampus", "Hypothalamus"
})

# Reliability values to exclude
EXCLUDED_RELIABILITY = {"Uncertain"}

# Reliability ordinal encoding
RELIABILITY_MAP = {"Approved": 0, "Supported": 1, "Enhanced": 2}

ORD_LABELS = ["Not detected", "Low", "Medium", "High"]

