# Deep Pharma Challenge 2026 🏥

Production-grade Kaggle competition pipeline for Drug-Drug Interaction prediction.

**Current Status**: 🥉 **3rd Place** with score 0.55509 (minimal features sanity test)

---

## Quick Start

### Run an Experiment
```bash
# Full baseline (recommended)
python run_experiment.py --name baseline_full_v1 --folds 3 --n-estimators 500

# Quick test (2-3 minutes)
python run_experiment.py --name quick_test --folds 2 --no-tfidf --morgan-bits 256 --n-estimators 100

# CatBoost experiment
python run_experiment.py --name catboost_v1 --model catboost --folds 3

# Custom mix
python run_experiment.py --name mixed_v1 \
  --severity-model catboost \
  --se-model lightgbm \
  --prr-model xgboost \
  --folds 3 \
  --n-estimators 800
```

### View Results
```bash
# Leaderboard
cat experiments/leaderboard.csv

# Latest submission
ls -lh submissions/

# Monitor training
tail -f experiments/*/run.log
```

---

## Pipeline Features

✅ **Multi-task learning**: Severity (multiclass) + 50 Side Effects (binary) + 50 PRR (regression)  
✅ **3 model backends**: LightGBM, CatBoost, XGBoost (switchable per task)  
✅ **Rich features**: Morgan FP, RDKit descriptors, TF-IDF+SVD text, CYP450 overlap  
✅ **Threshold optimization**: Maximizes Micro-F1 for side effects  
✅ **Auto-logging**: Timestamped experiments, model saving, global leaderboard  
✅ **CV framework**: K-Fold with stratification, OOF predictions  
✅ **Exact metric**: Hardcore Clinical Score implementation  

---

## Project Structure

```
├── src/
│   ├── config.py          # Config, paths, hyperparameters
│   ├── features.py        # Feature engineering
│   ├── training.py        # Multi-task CV trainer
│   ├── evaluation.py      # Metrics + threshold optimization
│   ├── logger.py          # ExperimentTracker
│   └── utils.py           # Data loading, validation
├── run_experiment.py      # CLI experiment runner
├── workflow.md            # Detailed workflow & strategy
├── experiments/           # Auto-generated per run
│   ├── leaderboard.csv    # Global leaderboard
│   └── <run_name>/
│       ├── config.json
│       ├── models/        # 101+ models × n_folds
│       ├── predictions/
│       ├── results.json
│       ├── run.log
│       └── submission_*.csv
└── submissions/           # All submissions
```

---

## CLI Options

```bash
# Experiment
--name <name>                           # Experiment name
--description "<text>"                  # Description
--seed <int>                            # Random seed (default: 42)
--folds <int>                           # CV folds (default: 5)

# Models
--model <lightgbm|catboost|xgboost>     # Use for all tasks
--severity-model <...>                  # Severity-specific
--se-model <...>                        # Side effects-specific
--prr-model <...>                       # PRR-specific

# Features (default: all enabled)
--no-tfidf                              # Disable text features
--no-morgan                             # Disable Morgan fingerprints
--no-rdkit                              # Disable RDKit descriptors
--no-cyp                                # Disable CYP450 overlap
--no-threshold-opt                      # Disable threshold tuning

# Feature params
--morgan-bits <int>                     # FP size (default: 1024)
--tfidf-features <int>                  # Vocabulary (default: 200)
--tfidf-components <int>                # SVD dims (default: 50)

# Hyperparameters
--lr <float>                            # Learning rate
--n-estimators <int>                    # Trees/iterations
--num-leaves <int>                      # LightGBM complexity
```

---

## Metric Breakdown

**Hardcore Clinical Score** = 0.4×Severity_F1 + 0.3×SideEffect_F1 + 0.3×PRR_Score

- **Severity**: Macro F1 (Minor, Moderate, Major)
- **Side Effects**: Micro F1 across 50 binary labels
- **PRR**: S_PRR = 1/(1 + RMSE_masked) where RMSE only on PRR>0

---

## Example Results

### Sanity Test (minimal features, 2-fold)
```
Local CV:  0.5361
Public LB: 0.55509 → 3rd Place
Features:  256-bit Morgan FP + CYP450 only
Time:      7 minutes
```

**Breakdown**:
- Severity F1: 0.693
- Side Effect F1: 0.702 (threshold-optimized)
- PRR Score: 0.161

---

## Strategy Roadmap

### Phase 1: Baseline ✅
- Morgan fingerprints
- RDKit descriptors  
- TF-IDF text features
- CYP450 overlap
- Gradient boosting
- Threshold optimization

### Phase 2: Improvements (Next)
- PRR-specific modeling (Huber loss, quantile regression)
- Model ensembling (stacking, weighted averaging)
- Hyperparameter tuning (Optuna)
- Advanced text features (BioBERT embeddings)

### Phase 3: Deep Learning (If needed)
- Graph Neural Networks on molecular graphs
- Transformer-based text encoding
- Multi-modal fusion

---

## Dependencies

All installed in `../.venv/`:
- pandas, numpy, scipy
- scikit-learn
- lightgbm, catboost, xgboost
- rdkit (2025.09.4)
- torch (optional, for future GNN)

---

## Tips

1. **Fast iteration**: Use `--folds 2-3` and `--n-estimators 300-500`
2. **Monitor PRR**: This is the bottleneck (current: 0.16, need 0.25+)
3. **Text is gold**: Mechanism/Pharmacodynamics contain interaction clues
4. **Ensemble**: Blend top 3-5 runs weighted by CV score
5. **Track everything**: Check `experiments/leaderboard.csv`

---

**Let's get to 1st place! 🚀**

See `workflow.md` for detailed next steps and strategy.
