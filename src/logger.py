"""
Logging & experiment tracking utilities.
- Timestamped experiment folders
- Model artifact saving/loading
- Score logging to CSV
"""
import logging
import sys
import json
import pickle
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np

from .config import MODELS_DIR, LOGS_DIR, EXPERIMENTS_DIR, SUBMISSIONS_DIR


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logger(name: str, log_file: Optional[Path] = None, level=logging.INFO) -> logging.Logger:
    """Create a logger that writes to both console and file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


class ExperimentTracker:
    """
    Manages a single experiment run:
    - Creates a unique folder under experiments/
    - Saves config, models, OOF predictions, scores, and submissions
    - Logs everything to a file
    """

    def __init__(self, experiment_name: str, config: Any = None):
        self.timestamp = get_timestamp()
        self.run_name = f"{experiment_name}_{self.timestamp}"
        self.run_dir = EXPERIMENTS_DIR / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Sub-dirs
        self.models_dir = self.run_dir / "models"
        self.models_dir.mkdir(exist_ok=True)
        self.preds_dir = self.run_dir / "predictions"
        self.preds_dir.mkdir(exist_ok=True)

        # Logger
        self.logger = setup_logger(
            self.run_name,
            log_file=self.run_dir / "run.log",
        )

        # Save config
        if config is not None:
            config_path = self.run_dir / "config.json"
            if hasattr(config, "save"):
                config.save(config_path)
            else:
                with open(config_path, "w") as f:
                    json.dump(config if isinstance(config, dict) else config.__dict__,
                              f, indent=2, default=str)
            self.logger.info(f"Config saved to {config_path}")

        self.scores: Dict[str, Any] = {}
        self.timings: Dict[str, float] = {}
        self._timer_start: Dict[str, float] = {}

        self.logger.info(f"{'='*60}")
        self.logger.info(f"Experiment: {self.run_name}")
        self.logger.info(f"Directory:  {self.run_dir}")
        self.logger.info(f"{'='*60}")

    # ── Timing ─────────────────────────────────────────────────
    def start_timer(self, label: str):
        self._timer_start[label] = time.time()
        self.logger.info(f"⏱  Started: {label}")

    def stop_timer(self, label: str) -> float:
        elapsed = time.time() - self._timer_start.pop(label, time.time())
        self.timings[label] = elapsed
        self.logger.info(f"⏱  Finished: {label} ({elapsed:.1f}s)")
        return elapsed

    # ── Model saving / loading ─────────────────────────────────
    def save_model(self, model: Any, name: str, fold: Optional[int] = None):
        """Save a model to disk. Supports sklearn-like, LightGBM, CatBoost, XGBoost."""
        suffix = f"_fold{fold}" if fold is not None else ""
        path = self.models_dir / f"{name}{suffix}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        self.logger.info(f"💾 Model saved: {path.name}")
        return path

    def load_model(self, name: str, fold: Optional[int] = None) -> Any:
        suffix = f"_fold{fold}" if fold is not None else ""
        path = self.models_dir / f"{name}{suffix}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)

    # ── Predictions ────────────────────────────────────────────
    def save_oof_predictions(self, df: pd.DataFrame, name: str = "oof"):
        path = self.preds_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        self.logger.info(f"💾 OOF predictions saved: {path.name}")
        return path

    def save_test_predictions(self, df: pd.DataFrame, name: str = "test_preds"):
        path = self.preds_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        self.logger.info(f"💾 Test predictions saved: {path.name}")
        return path

    # ── Scores ─────────────────────────────────────────────────
    def log_score(self, metric_name: str, value: float, fold: Optional[int] = None):
        key = f"{metric_name}_fold{fold}" if fold is not None else metric_name
        self.scores[key] = value
        if fold is not None:
            self.logger.info(f"📊 Fold {fold} | {metric_name}: {value:.6f}")
        else:
            self.logger.info(f"📊 {metric_name}: {value:.6f}")

    def log_cv_summary(self, metric_name: str, fold_scores: list):
        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        self.scores[f"{metric_name}_mean"] = mean_score
        self.scores[f"{metric_name}_std"] = std_score
        self.logger.info(
            f"📊 CV {metric_name}: {mean_score:.6f} ± {std_score:.6f} "
            f"(folds: {[f'{s:.4f}' for s in fold_scores]})"
        )

    def save_scores(self):
        """Save all scores + timings to JSON."""
        result = {"scores": self.scores, "timings": self.timings}
        path = self.run_dir / "results.json"
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        self.logger.info(f"📊 Results saved to {path.name}")

        # Also append to global leaderboard CSV
        self._update_leaderboard()

    def _update_leaderboard(self):
        """Append this run's headline scores to a global leaderboard."""
        lb_path = EXPERIMENTS_DIR / "leaderboard.csv"
        row = {
            "run_name": self.run_name,
            "timestamp": self.timestamp,
            **{k: v for k, v in self.scores.items() if "fold" not in k},
        }
        df = pd.DataFrame([row])
        if lb_path.exists():
            existing = pd.read_csv(lb_path)
            df = pd.concat([existing, df], ignore_index=True)
        df.to_csv(lb_path, index=False)
        self.logger.info(f"📋 Leaderboard updated: {lb_path}")

    # ── Submission ─────────────────────────────────────────────
    def save_submission(self, df: pd.DataFrame, tag: str = ""):
        """Save a submission CSV to both the run dir and submissions/."""
        suffix = f"_{tag}" if tag else ""
        fname = f"submission_{self.run_name}{suffix}.csv"

        # Run dir
        path1 = self.run_dir / fname
        df.to_csv(path1, index=False)

        # Global submissions dir
        path2 = SUBMISSIONS_DIR / fname
        df.to_csv(path2, index=False)

        self.logger.info(f"📤 Submission saved: {path2.name}")
        return path2

    def finish(self):
        """Finalize the experiment: save scores and log summary."""
        self.save_scores()
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Experiment finished: {self.run_name}")
        self.logger.info(f"{'='*60}")
