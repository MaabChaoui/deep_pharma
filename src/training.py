"""
Multi-task training pipeline for the Deep Pharma challenge.
Supports LightGBM, CatBoost, and XGBoost for each of the 3 tasks:
  1. Severity classification (multiclass)
  2. Side effect prediction (50 binary classifiers)
  3. PRR regression (50 regressors, masked loss)
"""
import logging
import warnings
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from .config import (
    ExperimentConfig, SEVERITY_COL, SEVERITY_CLASSES,
    BINARY_TARGET_COLS, PRR_TARGET_COLS, SIDE_EFFECTS, ID_COL,
)
from .evaluation import (
    hardcore_clinical_score, micro_f1_side_effects,
    optimize_thresholds_micro_f1, optimize_thresholds_per_class,
    print_score_report,
)
from .logger import ExperimentTracker

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Factory
# ═══════════════════════════════════════════════════════════════════════════════

def create_classifier(model_type: str, params: dict, task: str = "multiclass", n_classes: int = 3):
    """Create a classifier instance."""
    if model_type == "lightgbm":
        objective = "multiclass" if task == "multiclass" else "binary"
        p = {**params, "objective": objective, "random_state": params.get("random_state", 42)}
        if task == "multiclass":
            p["num_class"] = n_classes
            p["metric"] = "multi_logloss"
        else:
            p["metric"] = "binary_logloss"
        return lgb.LGBMClassifier(**p)

    elif model_type == "catboost":
        loss = "MultiClass" if task == "multiclass" else "Logloss"
        p = {**params, "loss_function": loss, "random_seed": params.get("random_seed", 42)}
        return cb.CatBoostClassifier(**p)

    elif model_type == "xgboost":
        objective = "multi:softprob" if task == "multiclass" else "binary:logistic"
        p = {**params, "objective": objective, "random_state": params.get("random_state", 42)}
        if task == "multiclass":
            p["num_class"] = n_classes
            p["eval_metric"] = "mlogloss"
        else:
            p["eval_metric"] = "logloss"
        return xgb.XGBClassifier(**p)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def create_regressor(model_type: str, params: dict):
    """Create a regressor instance."""
    if model_type == "lightgbm":
        p = {**params, "objective": "regression", "metric": "rmse",
             "random_state": params.get("random_state", 42)}
        return lgb.LGBMRegressor(**p)

    elif model_type == "catboost":
        p = {**params, "loss_function": "RMSE",
             "random_seed": params.get("random_seed", 42)}
        return cb.CatBoostRegressor(**p)

    elif model_type == "xgboost":
        p = {**params, "objective": "reg:squarederror", "eval_metric": "rmse",
             "random_state": params.get("random_state", 42)}
        return xgb.XGBRegressor(**p)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _get_params(config: ExperimentConfig, model_type: str) -> dict:
    """Get hyperparameters for the given model type."""
    if model_type == "lightgbm":
        return config.lgbm_params.copy()
    elif model_type == "catboost":
        return config.catboost_params.copy()
    elif model_type == "xgboost":
        return config.xgboost_params.copy()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _fit_with_early_stopping(model, X_train, y_train, X_val, y_val, model_type: str):
    """Fit a model with early stopping using the validation set."""
    if model_type == "lightgbm":
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
    elif model_type == "catboost":
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=100,
            verbose=0,
        )
    elif model_type == "xgboost":
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    return model


# ═══════════════════════════════════════════════════════════════════════════════
#  Cross-Validation Training
# ═══════════════════════════════════════════════════════════════════════════════

class MultiTaskTrainer:
    """
    Trains all 3 tasks with K-Fold cross-validation.
    Produces:
      - OOF predictions for local scoring
      - Fold models saved to disk
      - Test predictions (averaged across folds)
    """

    def __init__(self, config: ExperimentConfig, tracker: ExperimentTracker):
        self.config = config
        self.tracker = tracker
        self.severity_le = LabelEncoder()
        self._severity_fitted = False
        self.thresholds: Optional[np.ndarray] = None
        self.n_severity_classes: int = 0

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_severity: np.ndarray,
        y_binary: np.ndarray,
        y_prr: np.ndarray,
        X_test: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Full training pipeline with K-Fold CV.

        Returns:
            dict with oof_predictions, test_predictions, scores, thresholds
        """
        n_folds = self.config.n_folds
        n_samples = X_train.shape[0]
        n_side_effects = y_binary.shape[1]

        # Encode severity labels (fit on actual data)
        self.severity_le.fit(y_severity)
        self._severity_fitted = True
        y_sev_enc = self.severity_le.transform(y_severity)
        self.n_severity_classes = len(self.severity_le.classes_)
        logger.info(f"Severity classes ({self.n_severity_classes}): {list(self.severity_le.classes_)}")

        # OOF containers
        oof_severity_proba = np.zeros((n_samples, self.n_severity_classes), dtype=np.float32)
        oof_binary_proba = np.zeros((n_samples, n_side_effects), dtype=np.float32)
        oof_prr = np.zeros((n_samples, n_side_effects), dtype=np.float32)

        # Test containers
        if X_test is not None:
            test_severity_proba = np.zeros((X_test.shape[0], self.n_severity_classes), dtype=np.float32)
            test_binary_proba = np.zeros((X_test.shape[0], n_side_effects), dtype=np.float32)
            test_prr = np.zeros((X_test.shape[0], n_side_effects), dtype=np.float32)

        fold_scores = []
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.config.seed)

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_sev_enc)):
            self.tracker.start_timer(f"fold_{fold_idx}")
            logger.info(f"\n{'─'*50}")
            logger.info(f"  FOLD {fold_idx} / {n_folds}")
            logger.info(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")
            logger.info(f"{'─'*50}")

            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_sev_tr, y_sev_val = y_sev_enc[train_idx], y_sev_enc[val_idx]
            y_bin_tr, y_bin_val = y_binary[train_idx], y_binary[val_idx]
            y_prr_tr, y_prr_val = y_prr[train_idx], y_prr[val_idx]

            # ── Task 1: Severity ──────────────────────────────
            logger.info("  Training Severity classifier...")
            sev_model = create_classifier(
                self.config.severity_model,
                _get_params(self.config, self.config.severity_model),
                task="multiclass",
                n_classes=self.n_severity_classes,
            )
            sev_model = _fit_with_early_stopping(
                sev_model, X_tr, y_sev_tr, X_val, y_sev_val,
                self.config.severity_model,
            )
            oof_severity_proba[val_idx] = sev_model.predict_proba(X_val)
            self.tracker.save_model(sev_model, "severity", fold=fold_idx)

            if X_test is not None:
                test_severity_proba += sev_model.predict_proba(X_test) / n_folds

            # ── Task 2: Side Effects (50 binary classifiers) ──
            logger.info("  Training Side Effect classifiers (50)...")
            se_params = _get_params(self.config, self.config.side_effect_model)
            for j in range(n_side_effects):
                se_model = create_classifier(
                    self.config.side_effect_model, se_params, task="binary",
                )
                se_model = _fit_with_early_stopping(
                    se_model, X_tr, y_bin_tr[:, j], X_val, y_bin_val[:, j],
                    self.config.side_effect_model,
                )
                proba = se_model.predict_proba(X_val)
                oof_binary_proba[val_idx, j] = proba[:, 1] if proba.shape[1] == 2 else proba[:, 0]

                if X_test is not None:
                    t_proba = se_model.predict_proba(X_test)
                    test_binary_proba[:, j] += (t_proba[:, 1] if t_proba.shape[1] == 2 else t_proba[:, 0]) / n_folds

                self.tracker.save_model(se_model, f"se_{j}", fold=fold_idx)

            # ── Task 3: PRR Regression (50 regressors) ────────
            logger.info("  Training PRR regressors (50)...")
            prr_params = _get_params(self.config, self.config.prr_model)
            for j in range(n_side_effects):
                prr_model = create_regressor(self.config.prr_model, prr_params)

                # Only train on samples where the side effect is present (PRR > 0)
                # But include some negatives to anchor the model
                mask_pos_tr = y_prr_tr[:, j] > 0
                if mask_pos_tr.sum() < 5:
                    # Too few positives: predict 0 for this side effect
                    oof_prr[val_idx, j] = 0.0
                    if X_test is not None:
                        test_prr[:, j] += 0.0
                    continue

                prr_model = _fit_with_early_stopping(
                    prr_model, X_tr, y_prr_tr[:, j], X_val, y_prr_val[:, j],
                    self.config.prr_model,
                )
                preds = prr_model.predict(X_val)
                oof_prr[val_idx, j] = np.clip(preds, 0, None)  # PRR >= 0

                if X_test is not None:
                    t_preds = prr_model.predict(X_test)
                    test_prr[:, j] += np.clip(t_preds, 0, None) / n_folds

                self.tracker.save_model(prr_model, f"prr_{j}", fold=fold_idx)

            # ── Fold Score ────────────────────────────────────
            sev_pred = self.severity_le.inverse_transform(
                oof_severity_proba[val_idx].argmax(axis=1)
            )
            bin_pred = (oof_binary_proba[val_idx] >= 0.5).astype(int)

            fold_score = hardcore_clinical_score(
                y_severity[val_idx], sev_pred,
                y_bin_val, bin_pred,
                y_prr_val, oof_prr[val_idx],
            )
            fold_scores.append(fold_score["total_score"])
            self.tracker.log_score("total_score", fold_score["total_score"], fold=fold_idx)
            self.tracker.log_score("severity_f1", fold_score["severity_f1"], fold=fold_idx)
            self.tracker.log_score("side_effect_f1", fold_score["side_effect_f1"], fold=fold_idx)
            self.tracker.log_score("prr_score", fold_score["prr_score"], fold=fold_idx)
            print_score_report(fold_score)

            self.tracker.stop_timer(f"fold_{fold_idx}")

        # ── Overall CV Score ──────────────────────────────────
        logger.info("\n" + "=" * 55)
        logger.info("  OVERALL CV RESULTS")
        logger.info("=" * 55)

        # Threshold optimization on full OOF
        if self.config.optimize_thresholds:
            logger.info("Optimizing side effect thresholds on OOF predictions...")
            thresholds_global, f1_global = optimize_thresholds_micro_f1(
                y_binary, oof_binary_proba
            )
            thresholds_per_class, f1_per_class = optimize_thresholds_per_class(
                y_binary, oof_binary_proba
            )
            logger.info(f"  Global threshold F1: {f1_global:.4f} (t={thresholds_global[0]:.3f})")
            logger.info(f"  Per-class threshold F1: {f1_per_class:.4f}")

            if f1_per_class > f1_global:
                self.thresholds = thresholds_per_class
                logger.info("  → Using per-class thresholds")
            else:
                self.thresholds = thresholds_global
                logger.info("  → Using global threshold")
        else:
            self.thresholds = np.full(50, 0.5)

        # Final OOF score with optimized thresholds
        oof_sev_pred = self.severity_le.inverse_transform(
            oof_severity_proba.argmax(axis=1)
        )
        oof_bin_pred = (oof_binary_proba >= self.thresholds[None, :]).astype(int)

        overall_score = hardcore_clinical_score(
            y_severity, oof_sev_pred,
            y_binary, oof_bin_pred,
            y_prr, oof_prr,
        )

        self.tracker.log_cv_summary("total_score", fold_scores)
        self.tracker.log_score("total_score_optimized", overall_score["total_score"])
        self.tracker.log_score("severity_f1_overall", overall_score["severity_f1"])
        self.tracker.log_score("side_effect_f1_overall", overall_score["side_effect_f1"])
        self.tracker.log_score("prr_score_overall", overall_score["prr_score"])
        print_score_report(overall_score)

        # Build results
        results = {
            "oof_severity_proba": oof_severity_proba,
            "oof_binary_proba": oof_binary_proba,
            "oof_prr": oof_prr,
            "scores": overall_score,
            "fold_scores": fold_scores,
            "thresholds": self.thresholds,
        }

        if X_test is not None:
            results["test_severity_proba"] = test_severity_proba
            results["test_binary_proba"] = test_binary_proba
            results["test_prr"] = test_prr

        return results

    def make_submission(
        self,
        test_ids: np.ndarray,
        test_severity_proba: np.ndarray,
        test_binary_proba: np.ndarray,
        test_prr: np.ndarray,
    ) -> pd.DataFrame:
        """Create a submission DataFrame from test predictions."""
        # Severity
        severity_pred = self.severity_le.inverse_transform(
            test_severity_proba.argmax(axis=1)
        )

        # Binary side effects with optimized thresholds
        thresholds = self.thresholds if self.thresholds is not None else np.full(50, 0.5)
        binary_pred = (test_binary_proba >= thresholds[None, :]).astype(int)

        # PRR (clipped to >= 0)
        prr_pred = np.clip(test_prr, 0, None)

        # Assemble
        sub = pd.DataFrame()
        sub[ID_COL] = test_ids
        sub[SEVERITY_COL] = severity_pred
        for i, col in enumerate(BINARY_TARGET_COLS):
            sub[col] = binary_pred[:, i]
        for i, col in enumerate(PRR_TARGET_COLS):
            sub[col] = prr_pred[:, i]

        return sub
