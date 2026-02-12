# Deep Pharma Challenge 2026 - Workflow

## 🎯 Current Status
- **Leaderboard Position**: 3rd Place
- **Current Score**: 0.55509 (Public LB)
- **Local CV Score**: 0.5361 (sanity test with minimal features)
- **Submission**: `experiments/sanity_test_20260212_231947/submission_sanity_test_20260212_231947.csv`

---

## 📦 What Was Implemented

### Complete End-to-End Pipeline
A production-grade Kaggle pipeline with:

#### 1. **Core Modules** (`src/`)
- **`config.py`**: Central configuration, paths, hyperparameters, ExperimentConfig dataclass
- **`features.py`**: Feature engineering with:
  - Morgan fingerprints (ECFP4) using RDKit's new MorganGenerator API
  - RDKit physicochemical descriptors (MolWt, LogP, TPSA, etc.)
  - TF-IDF + SVD on text columns (Mechanism, Pharmacodynamics, etc.)
  - CYP450 enzyme overlap features (Jaccard similarity, intersection counts)
  - Numeric extraction from messy text (Half_Life, Protein_Binding)
  - Categorical encoding
- **`training.py`**: Multi-task trainer with:
  - 3 separate task pipelines (Severity, Side Effects, PRR)
  - K-Fold cross-validation
  - Support for LightGBM, CatBoost, XGBoost (per task)
  - Early stopping
  - Model persistence (saved per fold)
- **`evaluation.py`**: Exact Hardcore Clinical Score implementation:
  - Macro F1 for severity
  - Micro F1 for side effects
  - Masked RMSE → S_PRR for PRR regression
  - Threshold optimization (global + per-class)
- **`logger.py`**: ExperimentTracker for:
  - Timestamped experiment folders
  - Model/prediction saving
  - Score tracking + global leaderboard CSV
  - Full logging to file + console
- **`utils.py`**: Data loading, EDA, submission validation

#### 2. **Experiment Runner** (`run_experiment.py`)
CLI-driven experiment execution with argparse:
```bash
python run_experiment.py [options]
```

#### 3. **Auto-Organization**
Every experiment creates:
```
experiments/<name>_<timestamp>/
├── config.json              # Exact hyperparams used
├── feature_builder.pkl      # Fitted feature engineering pipeline
├── models/                  # All 101 models × n_folds (severity + 50 SE + 50 PRR)
├── predictions/
│   └── oof.parquet          # Out-of-fold predictions for analysis
├── results.json             # Scores + timings
├── run.log                  # Full execution log
└── submission_*.csv         # Ready-to-submit file
```

---

## 🚀 The Sanity Test Run

### Command Executed
```bash
python run_experiment.py \
  --name sanity_test \
  --folds 2 \
  --no-tfidf \
  --no-rdkit \
  --morgan-bits 256 \
  --n-estimators 100 \
  --lr 0.1
```

### What It Did
- **2-Fold CV** (fast iteration)
- **Minimal features**: Only 256-bit Morgan fingerprints + CYP450 overlap + numeric
- **100 estimators** per model (vs default 2000)
- **Fast learning rate** (0.1 vs 0.05)
- **LightGBM** for all tasks (default)

### Results
- **Local CV**: 0.5361
- **Public LB**: 0.55509 → **3rd Place** 🔥
- **Breakdown**:
  - Severity Macro-F1: 0.693
  - Side Effect Micro-F1: 0.702 (threshold optimization helped!)
  - PRR Score: 0.161 ← **BIGGEST OPPORTUNITY**

### Time Taken
- Feature engineering: ~10s
- Training: ~374s (6 min)
- **Total runtime**: ~7 minutes

---

## 🎯 Next Steps (20 Minutes to Next Submission)

### **IMMEDIATE ACTION: Full Baseline**
Run with ALL features enabled + more estimators:

```bash
python run_experiment.py \
  --name baseline_full_v1 \
  --folds 3 \
  --n-estimators 500 \
  --lr 0.05
```

**Why this will work:**
- Adds RDKit descriptors (10 physicochemical features)
- Adds TF-IDF+SVD on 7 text columns (rich pharmacology info)
- More estimators = better learning
- 3 folds = faster than 5, still robust
- **ETA**: ~12-15 minutes

**Expected improvement**: 0.56-0.58 (text features are GOLD for this domain)

---

## 🔥 Quick Wins for Future Submissions

### 1. **Boost PRR Score** (Current: 0.16, Target: 0.25+)
The PRR regression is killing our score. Try:

```bash
# Separate PRR model with different objective
python run_experiment.py \
  --name prr_boost_v1 \
  --folds 3 \
  --prr-model xgboost \
  --n-estimators 800
```

Or add custom PRR objective (Huber loss, quantile regression).

### 2. **Model Mixing**
```bash
python run_experiment.py \
  --name mixed_models_v1 \
  --severity-model catboost \
  --se-model lightgbm \
  --prr-model xgboost \
  --folds 3 \
  --n-estimators 600
```

### 3. **Hyperparameter Tuning**
```bash
# More leaves for complexity
python run_experiment.py \
  --name tuned_v1 \
  --num-leaves 127 \
  --lr 0.03 \
  --n-estimators 1000 \
  --folds 3
```

### 4. **CatBoost Experiment** (handles categorical text well)
```bash
python run_experiment.py \
  --name catboost_v1 \
  --model catboost \
  --folds 3 \
  --n-estimators 600
```

### 5. **Ensemble Previous Runs**
After you have 3-4 good submissions, blend them:
- Load OOF predictions from `experiments/*/predictions/oof.parquet`
- Weight by CV score
- Average probabilities/predictions
- Retrain meta-model

---

## 📊 Tracking Progress

### View Leaderboard
```bash
cat experiments/leaderboard.csv
```

### Quick Python Analysis
```python
import pandas as pd

# Compare all runs
df = pd.read_csv('experiments/leaderboard.csv')
df = df.sort_values('total_score_optimized', ascending=False)
print(df[['run_name', 'total_score_optimized', 'severity_f1_overall', 
          'side_effect_f1_overall', 'prr_score_overall']])
```

---

## 🎓 Implementation Plan (from `artifacts/implementation_plan.md`)

We've completed **Phase 1: Robust Baseline**:
- ✅ Morgan Fingerprints
- ✅ RDKit Descriptors
- ✅ TF-IDF+SVD on text
- ✅ CYP450 features
- ✅ Gradient Boosting (LightGBM/CatBoost/XGBoost)
- ✅ Exact metric implementation
- ✅ Threshold optimization

### Next Phases to Implement

#### **Phase 2: Deep Learning on Molecules** (If time permits)
- Graph Neural Networks (GNN) with PyTorch Geometric
- SMILES → Graph conversion
- Message Passing Neural Networks
- Requires: ~2-3 hours of implementation

#### **Phase 3: NLP & Multi-Modal** (Medium priority)
- BioClinicalBERT / PubMedBERT for text encoding
- Transformer-based text features
- Late fusion with tabular models
- Requires: ~1-2 hours

#### **Phase 4: SOTA "Bonkers" Mode** (Later)
- Graphormer
- ChemBERTa pre-training
- Stacking ensembles
- Bayesian optimization

---

## 🛠️ Available CLI Options

```bash
# Experiment naming
--name <name>                    # Experiment name (required)
--description "<text>"           # Optional description
--seed <int>                     # Random seed (default: 42)
--folds <int>                    # CV folds (default: 5)

# Model selection
--model <lightgbm|catboost|xgboost>    # Use same model for all tasks
--severity-model <...>                  # Specific model for severity
--se-model <...>                        # Specific model for side effects
--prr-model <...>                       # Specific model for PRR

# Feature toggles (default: all ON)
--no-tfidf                       # Disable text features
--no-morgan                      # Disable Morgan fingerprints
--no-rdkit                       # Disable RDKit descriptors
--no-cyp                         # Disable CYP450 overlap
--no-threshold-opt               # Disable threshold optimization

# Feature parameters
--morgan-bits <int>              # Morgan FP size (default: 1024)
--tfidf-features <int>           # TF-IDF vocabulary (default: 200)
--tfidf-components <int>         # SVD dimensions (default: 50)

# Hyperparameters (apply to all models)
--lr <float>                     # Learning rate
--n-estimators <int>             # Number of trees/iterations
--num-leaves <int>               # LightGBM tree complexity
```

---

## 📈 Strategy for Climbing the Leaderboard

### Next 20 Minutes
1. ✅ **Run baseline_full_v1** (command above) → Expected ~0.57
2. While training, review leaderboard patterns
3. Submit immediately when ready

### Next Hour
1. Run 2-3 model variants (CatBoost, XGBoost, mixed)
2. Implement PRR-specific improvements (custom loss, more data augmentation)
3. Create a simple ensemble notebook

### Next 3 Hours
1. Feature engineering deep dive:
   - Drug-drug interaction features (combine both drugs' features)
   - Graph distances in molecular space
   - Extract more from text (NER for enzyme names, regex for dosages)
2. Optuna hyperparameter tuning
3. Build a stacking model

### Next Day
1. Implement GNN if gradient boosting plateaus
2. Transformer-based text encoding
3. Advanced ensembling (weighted blending, meta-learning)

---

## 🎬 GO COMMAND (RIGHT NOW)

```bash
cd /home/maab/Documents/datahack/4-deep_pharma

# Full baseline with all features (12-15 min ETA)
python run_experiment.py \
  --name baseline_full_v1 \
  --folds 3 \
  --n-estimators 500 \
  --lr 0.05 \
  --description "Full features baseline - all RDKit + TF-IDF + CYP"
```

Then submit:
```
experiments/baseline_full_v1_<timestamp>/submission_baseline_full_v1_<timestamp>.csv
```

**Expected score**: 0.565-0.580 (top 2-3 on leaderboard)

---

## 🔑 Key Insights

1. **Threshold optimization is HUGE**: Jumped side effect F1 from 0.664 → 0.702
2. **PRR is the bottleneck**: Only 0.16 score, massive room for improvement
3. **Text features likely critical**: Drug interactions are described in Mechanism/Pharmacodynamics
4. **Fast iteration is key**: 2-3 folds + 500 estimators = sweet spot for speed vs performance
5. **The pipeline is SOLID**: Automatic logging, model saving, reproducibility ✅

---

## 🚨 Critical Files

- **Leaderboard**: `experiments/leaderboard.csv`
- **Latest submission**: Auto-saved to `submissions/` folder
- **Config of best run**: `experiments/<best_run>/config.json`
- **Logs**: `experiments/<run>/run.log`

---

## 💡 Pro Tips

1. **Monitor during training**: `tail -f experiments/*/run.log | grep "SCORE"`
2. **Quick config check**: `cat experiments/*/config.json | jq .`
3. **Compare submissions**: Load multiple OOF files and analyze differences
4. **Ensembling**: Average predictions from top 3 runs weighted by CV score
5. **Time management**: 3-fold CV is your friend for rapid iteration

---

**NOW GO GET THAT 1ST PLACE! 🏆**
