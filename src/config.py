"""
Central configuration for the Deep Pharma pipeline.
All paths, column names, constants, and default hyperparameters live here.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import json

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"
MODELS_DIR = ROOT_DIR / "models"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
LOGS_DIR = ROOT_DIR / "logs"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"

# ─── Column Names ─────────────────────────────────────────────────────────────
ID_COL = "Pair_ID"
SEVERITY_COL = "Severity"
SEVERITY_CLASSES = ["Minor", "Moderate", "Major", "Contraindication"]

# Side effects: the 50 binary target columns and 50 PRR columns
SIDE_EFFECTS = [
    "Abdominal_pain", "Anaemia", "Anxiety", "Arthralgia", "Asthenia",
    "Atrial_fibrillation", "Back_pain", "Chest_pain", "Condition_aggravated",
    "Confusional_state", "Constipation", "Cough", "Death", "Decreased_appetite",
    "Dehydration", "Depression", "Diarrhoea", "Dizziness", "Drug_ineffective",
    "Drug_interaction", "Dyspnoea", "Fall", "Fatigue", "Gait_disturbance",
    "General_physical_health_deterioration", "Haemoglobin_decreased", "Headache",
    "Hypertension", "Hypoaesthesia", "Hypotension", "Insomnia",
    "Loss_of_consciousness", "Malaise", "Myocardial_infarction", "Nausea",
    "Oedema_peripheral", "Pain", "Pain_in_extremity", "Pneumonia", "Pruritus",
    "Pyrexia", "Rash", "Renal_failure", "Renal_failure_acute", "Somnolence",
    "Tremor", "Urinary_tract_infection", "Vomiting", "Weight_decreased",
    "Weight_increased",
]

BINARY_TARGET_COLS = [f"Target_Binary_{se}" for se in SIDE_EFFECTS]
PRR_TARGET_COLS = [f"Target_PRR_{se}" for se in SIDE_EFFECTS]
ALL_TARGET_COLS = [SEVERITY_COL] + BINARY_TARGET_COLS + PRR_TARGET_COLS

# Feature columns for each drug (A and B)
TEXT_FEATURE_SUFFIXES = [
    "Mechanism", "Pharmacodynamics", "Metabolism", "Absorption",
    "Toxicity", "Indication", "Warning",
]
NUMERIC_FEATURE_SUFFIXES = ["Half_Life", "Protein_Binding"]
CATEGORICAL_FEATURE_SUFFIXES = ["Elimination_Route", "CYP450_Enzymes"]
SMILES_SUFFIXES = ["SMILES"]

# Expand to full column names with _A / _B
def _expand(suffixes: list, sides=("A", "B")) -> list:
    return [f"{s}_{side}" for s in suffixes for side in sides]

TEXT_COLS = _expand(TEXT_FEATURE_SUFFIXES)
NUMERIC_COLS = _expand(NUMERIC_FEATURE_SUFFIXES)
CATEGORICAL_COLS = _expand(CATEGORICAL_FEATURE_SUFFIXES)
SMILES_COLS = [f"SMILES_{s}" for s in ("A", "B")]

# ─── Scoring Weights ─────────────────────────────────────────────────────────
WEIGHT_SEVERITY = 0.4
WEIGHT_SIDE_EFFECTS = 0.3
WEIGHT_PRR = 0.3

# ─── Default Experiment Config ────────────────────────────────────────────────
@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    name: str = "baseline"
    description: str = ""
    seed: int = 42
    n_folds: int = 5
    # Feature engineering
    use_morgan_fp: bool = True
    morgan_radius: int = 2
    morgan_nbits: int = 1024
    use_rdkit_descriptors: bool = True
    use_tfidf: bool = True
    tfidf_max_features: int = 200
    tfidf_svd_components: int = 50
    use_cyp_overlap: bool = True
    # Model choices: "lightgbm", "catboost", "xgboost"
    severity_model: str = "lightgbm"
    side_effect_model: str = "lightgbm"
    prr_model: str = "lightgbm"
    # LightGBM defaults
    lgbm_params: dict = field(default_factory=lambda: {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "n_jobs": -1,
    })
    # CatBoost defaults
    catboost_params: dict = field(default_factory=lambda: {
        "iterations": 2000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 3.0,
        "verbose": 0,
        "thread_count": -1,
    })
    # XGBoost defaults
    xgboost_params: dict = field(default_factory=lambda: {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbosity": 0,
        "n_jobs": -1,
    })
    # Threshold optimization for side effects
    optimize_thresholds: bool = True

    def save(self, path: Path):
        """Save config to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2, default=str)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        """Load config from JSON."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)
