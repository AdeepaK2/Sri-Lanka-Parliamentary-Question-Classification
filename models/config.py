"""Paths and settings shared by every script in this folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"

PARAMS_FILE = RESULTS / "best_params.json"
TUNING_FILE = RESULTS / "tuning.csv"
COMPARISON_FILE = RESULTS / "cv_comparison.csv"
MODEL_FILE = ARTIFACTS / "gp_model.joblib"
METADATA_FILE = ARTIFACTS / "gp_model.json"

SEED = 42
FOLDS = 5
JOBS = 4                      # model fits run at the same time during tuning and comparison
COMPARISON_REPEATS = 2        # 2 x 5 folds for the comparison with the baselines

# Tuning grid. Variance and length-scale are chosen by marginal likelihood,
# and the word/letter mix by cross-validated macro F1. The grid stops at length-scale 3:
# past it the likelihood rises only slightly as the kernel becomes almost linear, and F1 stays the same.
VARIANCES = (50.0, 100.0, 200.0)
LENGTH_SCALES = (1.0, 2.0, 3.0)
CHAR_WEIGHTS = (0.0, 0.3, 0.5, 0.7)

REVIEW_SHARE = 0.30           # the least certain 30% of questions are flagged as unsure
BOOTSTRAP_SAMPLES = 2000
