#!/usr/bin/env python3
"""
Deep Pharma Challenge 2026 - Experiment Runner

Usage:
    python run_experiment.py                          # Run with defaults
    python run_experiment.py --name my_exp            # Custom experiment name
    python run_experiment.py --model catboost          # Use CatBoost for all tasks
    python run_experiment.py --no-tfidf               # Disable TF-IDF features
    python run_experiment.py --folds 3                # 3-fold CV (faster iteration)

All results, models, and submissions are saved automatically under experiments/.
Check experiments/leaderboard.csv for a summary of all runs.
"""
import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    ExperimentConfig, TRAIN_CSV, TEST_CSV, SAMPLE_SUB,
    ID_COL, SEVERITY_COL, BINARY_TARGET_COLS, PRR_TARGET_COLS,
)
from src.features import FeatureBuilder
from src.training import MultiTaskTrainer
from src.evaluation import print_score_report
from src.logger import ExperimentTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Deep Pharma Experiment Runner")
    parser.add_argument("--name", type=str, default="baseline",
                        help="Experiment name")
    parser.add_argument("--description", type=str, default="",
                        help="Experiment description")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5,
                        help="Number of CV folds")

    # Model selection
    parser.add_argument("--model", type=str, default=None,
                        choices=["lightgbm", "catboost", "xgboost"],
                        help="Set the same model for all tasks")
    parser.add_argument("--severity-model", type=str, default=None,
                        choices=["lightgbm", "catboost", "xgboost"])
    parser.add_argument("--se-model", type=str, default=None,
                        choices=["lightgbm", "catboost", "xgboost"])
    parser.add_argument("--prr-model", type=str, default=None,
                        choices=["lightgbm", "catboost", "xgboost"])

    # Feature toggles
    parser.add_argument("--no-tfidf", action="store_true",
                        help="Disable TF-IDF text features")
    parser.add_argument("--no-morgan", action="store_true",
                        help="Disable Morgan fingerprints")
    parser.add_argument("--no-rdkit", action="store_true",
                        help="Disable RDKit descriptors")
    parser.add_argument("--no-cyp", action="store_true",
                        help="Disable CYP450 overlap features")
    parser.add_argument("--no-threshold-opt", action="store_true",
                        help="Disable threshold optimization")

    # Feature params
    parser.add_argument("--morgan-bits", type=int, default=1024)
    parser.add_argument("--tfidf-features", type=int, default=200)
    parser.add_argument("--tfidf-components", type=int, default=50)

    # LightGBM overrides
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate override")
    parser.add_argument("--n-estimators", type=int, default=None,
                        help="Number of estimators override")
    parser.add_argument("--num-leaves", type=int, default=None,
                        help="LightGBM num_leaves override")

    return parser.parse_args()


def build_config(args) -> ExperimentConfig:
    """Build ExperimentConfig from command line args."""
    config = ExperimentConfig(
        name=args.name,
        description=args.description,
        seed=args.seed,
        n_folds=args.folds,
        use_morgan_fp=not args.no_morgan,
        morgan_nbits=args.morgan_bits,
        use_rdkit_descriptors=not args.no_rdkit,
        use_tfidf=not args.no_tfidf,
        tfidf_max_features=args.tfidf_features,
        tfidf_svd_components=args.tfidf_components,
        use_cyp_overlap=not args.no_cyp,
        optimize_thresholds=not args.no_threshold_opt,
    )

    # Model selection
    if args.model:
        config.severity_model = args.model
        config.side_effect_model = args.model
        config.prr_model = args.model
    if args.severity_model:
        config.severity_model = args.severity_model
    if args.se_model:
        config.side_effect_model = args.se_model
    if args.prr_model:
        config.prr_model = args.prr_model

    # Hyperparameter overrides
    if args.lr is not None:
        config.lgbm_params["learning_rate"] = args.lr
        config.catboost_params["learning_rate"] = args.lr
        config.xgboost_params["learning_rate"] = args.lr
    if args.n_estimators is not None:
        config.lgbm_params["n_estimators"] = args.n_estimators
        config.catboost_params["iterations"] = args.n_estimators
        config.xgboost_params["n_estimators"] = args.n_estimators
    if args.num_leaves is not None:
        config.lgbm_params["num_leaves"] = args.num_leaves

    return config


def main():
    args = parse_args()
    config = build_config(args)

    # ── Initialize experiment tracker ─────────────────────────
    tracker = ExperimentTracker(config.name, config)

    try:
        # ── Load Data ─────────────────────────────────────────
        tracker.start_timer("data_loading")
        tracker.logger.info("Loading data...")
        train_df = pd.read_csv(TRAIN_CSV)
        test_df = pd.read_csv(TEST_CSV)
        tracker.logger.info(f"Train: {train_df.shape} | Test: {test_df.shape}")
        tracker.stop_timer("data_loading")

        # ── Extract Targets ───────────────────────────────────
        y_severity = train_df[SEVERITY_COL].values
        y_binary = train_df[BINARY_TARGET_COLS].values.astype(np.float32)
        y_prr = train_df[PRR_TARGET_COLS].values.astype(np.float32)
        test_ids = test_df[ID_COL].values

        tracker.logger.info(f"Severity distribution:\n{pd.Series(y_severity).value_counts()}")
        tracker.logger.info(f"Side effects positivity rate: {y_binary.mean():.4f}")
        tracker.logger.info(f"PRR > 0 rate: {(y_prr > 0).mean():.4f}")

        # ── Feature Engineering ───────────────────────────────
        tracker.start_timer("feature_engineering")
        feature_builder = FeatureBuilder(config)
        X_train = feature_builder.fit_transform(train_df)
        X_test = feature_builder.transform(test_df)
        tracker.stop_timer("feature_engineering")

        # Save feature builder for reproducibility
        feature_builder.save(tracker.run_dir / "feature_builder.pkl")

        # ── Training ──────────────────────────────────────────
        tracker.start_timer("training")
        trainer = MultiTaskTrainer(config, tracker)
        results = trainer.train_and_evaluate(
            X_train, y_severity, y_binary, y_prr, X_test,
        )
        tracker.stop_timer("training")

        # ── Save OOF Predictions ──────────────────────────────
        oof_df = pd.DataFrame()
        oof_df[ID_COL] = train_df[ID_COL]
        oof_df["severity_pred"] = trainer.severity_le.inverse_transform(
            results["oof_severity_proba"].argmax(axis=1)
        )
        oof_df["severity_true"] = y_severity
        for i, se in enumerate(BINARY_TARGET_COLS):
            oof_df[f"{se}_proba"] = results["oof_binary_proba"][:, i]
        for i, se in enumerate(PRR_TARGET_COLS):
            oof_df[f"{se}_pred"] = results["oof_prr"][:, i]
        tracker.save_oof_predictions(oof_df)

        # ── Generate Submission ───────────────────────────────
        if "test_severity_proba" in results:
            submission = trainer.make_submission(
                test_ids,
                results["test_severity_proba"],
                results["test_binary_proba"],
                results["test_prr"],
            )

            # Validate submission format
            sample = pd.read_csv(SAMPLE_SUB)
            assert list(submission.columns) == list(sample.columns), \
                f"Column mismatch! Expected {list(sample.columns)[:5]}..."
            assert len(submission) == len(sample), \
                f"Row count mismatch! {len(submission)} vs {len(sample)}"

            tracker.save_submission(submission)
            tracker.logger.info(f"✅ Submission validated: {submission.shape}")

        # ── Finalize ──────────────────────────────────────────
        tracker.finish()
        tracker.logger.info("🎉 Experiment complete!")

    except Exception as e:
        tracker.logger.error(f"❌ Experiment failed: {e}", exc_info=True)
        tracker.finish()
        raise


if __name__ == "__main__":
    main()
