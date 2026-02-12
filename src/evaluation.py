"""
Exact implementation of the Hardcore Clinical Score metric.
Also includes per-component metrics and threshold optimization.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from typing import Tuple, Dict, Optional, List
from scipy.optimize import differential_evolution

from .config import (
    SEVERITY_COL, SEVERITY_CLASSES, BINARY_TARGET_COLS, PRR_TARGET_COLS,
    SIDE_EFFECTS, WEIGHT_SEVERITY, WEIGHT_SIDE_EFFECTS, WEIGHT_PRR,
)


def macro_f1_severity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 for severity classification."""
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def micro_f1_side_effects(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Micro F1 for multi-label side effects.
    y_true, y_pred: (n_samples, 50) binary arrays.
    """
    return f1_score(y_true.ravel(), y_pred.ravel(), average="binary", zero_division=0)


def masked_rmse_prr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Masked RMSE for PRR: only compute error where y_true > 0.
    Returns the RMSE value (lower is better).
    """
    mask = y_true > 0
    if mask.sum() == 0:
        return 0.0
    errors = (y_true[mask] - y_pred[mask]) ** 2
    return np.sqrt(errors.mean())


def sprr_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """S_PRR = 1 / (1 + RMSE_masked)."""
    rmse = masked_rmse_prr(y_true, y_pred)
    return 1.0 / (1.0 + rmse)


def hardcore_clinical_score(
    severity_true: np.ndarray,
    severity_pred: np.ndarray,
    binary_true: np.ndarray,
    binary_pred: np.ndarray,
    prr_true: np.ndarray,
    prr_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute the full Hardcore Clinical Score.

    Returns dict with:
        - severity_f1: Macro F1 for severity
        - side_effect_f1: Micro F1 for side effects
        - prr_rmse: Masked RMSE for PRR
        - prr_score: S_PRR (inverse RMSE)
        - total_score: Weighted final score
    """
    sev_f1 = macro_f1_severity(severity_true, severity_pred)
    se_f1 = micro_f1_side_effects(binary_true, binary_pred)
    prr_rmse = masked_rmse_prr(prr_true, prr_pred)
    prr_s = 1.0 / (1.0 + prr_rmse)

    total = (WEIGHT_SEVERITY * sev_f1 +
             WEIGHT_SIDE_EFFECTS * se_f1 +
             WEIGHT_PRR * prr_s)

    return {
        "severity_f1": sev_f1,
        "side_effect_f1": se_f1,
        "prr_rmse": prr_rmse,
        "prr_score": prr_s,
        "total_score": total,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Threshold Optimization for Side Effects
# ═══════════════════════════════════════════════════════════════════════════════

def optimize_thresholds_micro_f1(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_thresholds: int = 100,
) -> Tuple[np.ndarray, float]:
    """
    Find a single global threshold that maximizes Micro F1.
    Fast grid search approach.

    Args:
        y_true: (n_samples, 50) binary ground truth
        y_proba: (n_samples, 50) predicted probabilities

    Returns:
        optimal_thresholds: array of shape (50,) (same threshold for all)
        best_f1: the corresponding Micro F1
    """
    best_f1 = 0.0
    best_thresh = 0.5

    for thresh in np.linspace(0.05, 0.95, n_thresholds):
        preds = (y_proba >= thresh).astype(int)
        f1 = micro_f1_side_effects(y_true, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    return np.full(50, best_thresh), best_f1


def optimize_thresholds_per_class(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_thresholds: int = 100,
) -> Tuple[np.ndarray, float]:
    """
    Optimize threshold for EACH of the 50 side effects independently,
    then evaluate the combined Micro F1.
    """
    n_classes = y_true.shape[1]
    thresholds = np.full(n_classes, 0.5)

    # Per-class optimization
    for j in range(n_classes):
        best_f1_j = 0.0
        best_t_j = 0.5
        for thresh in np.linspace(0.05, 0.95, n_thresholds):
            preds_j = (y_proba[:, j] >= thresh).astype(int)
            f1_j = f1_score(y_true[:, j], preds_j, average="binary", zero_division=0)
            if f1_j > best_f1_j:
                best_f1_j = f1_j
                best_t_j = thresh
        thresholds[j] = best_t_j

    # Evaluate combined
    preds = (y_proba >= thresholds[None, :]).astype(int)
    final_f1 = micro_f1_side_effects(y_true, preds)

    return thresholds, final_f1


def print_score_report(scores: Dict[str, float]):
    """Pretty-print the score breakdown."""
    print("\n" + "=" * 55)
    print("  🏥 HARDCORE CLINICAL SCORE REPORT")
    print("=" * 55)
    print(f"  Severity Macro-F1:    {scores['severity_f1']:.4f}  (×0.4 = {0.4*scores['severity_f1']:.4f})")
    print(f"  Side Effect Micro-F1: {scores['side_effect_f1']:.4f}  (×0.3 = {0.3*scores['side_effect_f1']:.4f})")
    print(f"  PRR Masked RMSE:      {scores['prr_rmse']:.4f}")
    print(f"  PRR Score (S_PRR):    {scores['prr_score']:.4f}  (×0.3 = {0.3*scores['prr_score']:.4f})")
    print("-" * 55)
    print(f"  ⭐ TOTAL SCORE:        {scores['total_score']:.4f}")
    print("=" * 55 + "\n")
