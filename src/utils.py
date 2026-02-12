"""
Utilities for data loading, quick EDA stats, and submission validation.
"""
import pandas as pd
import numpy as np
from pathlib import Path

from .config import (
    TRAIN_CSV, TEST_CSV, SAMPLE_SUB, ID_COL, SEVERITY_COL,
    BINARY_TARGET_COLS, PRR_TARGET_COLS, SIDE_EFFECTS,
)


def load_data():
    """Load train and test DataFrames."""
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    return train_df, test_df


def load_sample_submission():
    return pd.read_csv(SAMPLE_SUB)


def validate_submission(submission: pd.DataFrame) -> bool:
    """Validate a submission DataFrame against the sample format."""
    sample = load_sample_submission()

    errors = []
    if list(submission.columns) != list(sample.columns):
        errors.append(f"Column mismatch. Expected {len(sample.columns)} cols, got {len(submission.columns)}")
        missing = set(sample.columns) - set(submission.columns)
        extra = set(submission.columns) - set(sample.columns)
        if missing:
            errors.append(f"  Missing: {missing}")
        if extra:
            errors.append(f"  Extra: {extra}")

    if len(submission) != len(sample):
        errors.append(f"Row count mismatch. Expected {len(sample)}, got {len(submission)}")

    # Check Pair_IDs match
    if ID_COL in submission.columns:
        if not (submission[ID_COL].values == sample[ID_COL].values).all():
            errors.append("Pair_ID values don't match sample submission")

    # Check Severity values
    if SEVERITY_COL in submission.columns:
        valid_classes = {"Minor", "Moderate", "Major", "Contraindication"}
        actual = set(submission[SEVERITY_COL].unique())
        invalid = actual - valid_classes
        if invalid:
            errors.append(f"Invalid Severity values: {invalid}")

    # Check binary columns are 0/1
    for col in BINARY_TARGET_COLS:
        if col in submission.columns:
            vals = submission[col].unique()
            if not set(vals).issubset({0, 1}):
                errors.append(f"{col} has non-binary values: {vals}")
                break

    if errors:
        for e in errors:
            print(f"❌ {e}")
        return False

    print("✅ Submission is valid!")
    return True


def quick_eda(train_df: pd.DataFrame):
    """Print quick EDA stats about the training data."""
    print(f"Shape: {train_df.shape}")
    print(f"\nSeverity distribution:")
    print(train_df[SEVERITY_COL].value_counts())

    binary_cols = [c for c in BINARY_TARGET_COLS if c in train_df.columns]
    if binary_cols:
        positivity = train_df[binary_cols].mean().sort_values(ascending=False)
        print(f"\nTop 10 most common side effects:")
        print(positivity.head(10))
        print(f"\nBottom 10 rarest side effects:")
        print(positivity.tail(10))

    prr_cols = [c for c in PRR_TARGET_COLS if c in train_df.columns]
    if prr_cols:
        prr_vals = train_df[prr_cols].values
        print(f"\nPRR stats (where > 0):")
        pos_mask = prr_vals > 0
        print(f"  Non-zero rate: {pos_mask.mean():.4f}")
        if pos_mask.any():
            print(f"  Mean (where > 0): {prr_vals[pos_mask].mean():.4f}")
            print(f"  Median (where > 0): {np.median(prr_vals[pos_mask]):.4f}")
            print(f"  Max: {prr_vals[pos_mask].max():.4f}")

    # Missing data
    print(f"\nMissing values (top 10):")
    missing = train_df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing.head(10))


def compare_experiments(experiments_dir: Path = None):
    """Load and display the experiment leaderboard."""
    if experiments_dir is None:
        from .config import EXPERIMENTS_DIR
        experiments_dir = EXPERIMENTS_DIR

    lb_path = experiments_dir / "leaderboard.csv"
    if not lb_path.exists():
        print("No experiments found yet. Run an experiment first!")
        return None

    df = pd.read_csv(lb_path)
    # Sort by total score
    score_cols = [c for c in df.columns if "total_score" in c]
    if score_cols:
        df = df.sort_values(score_cols[0], ascending=False)

    print("\n📋 EXPERIMENT LEADERBOARD")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)
    return df
