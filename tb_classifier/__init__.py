"""
tb_classifier — Leak-free scikit-learn Pipeline engine for NCBI GEO GSE19491
Active Pulmonary Tuberculosis (PTB) vs. Latent TB Infection (LTBI) whole-blood microarray classification.
"""

__version__ = "2.0.0"

from .engine import (
    BASE_DIR,
    BIOMARKER_META_PATH,
    DATA_DIR,
    HELDOUT_COHORT_PATH,
    TRAIN_COHORT_PATH,
    GEOTranscriptomicAutoML,
    load_biomarker_descriptions,
)

__all__ = [
    "__version__",
    "BASE_DIR",
    "DATA_DIR",
    "TRAIN_COHORT_PATH",
    "HELDOUT_COHORT_PATH",
    "BIOMARKER_META_PATH",
    "GEOTranscriptomicAutoML",
    "load_biomarker_descriptions",
]
