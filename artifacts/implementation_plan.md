# Strategy Plan: Deep Pharma Challenge 2026

This document outlines a progressive strategy to climb the leaderboard, starting from a robust baseline to "bonkers" State-of-the-Art (SOTA) techniques.

Use venv in /home/maab/Documents/datahack/.venv

it has these packages:
numpy: 2.3.5
pandas: 2.3.3
sklearn: 1.8.0
lightgbm: 4.6.0
catboost: 1.2.8
xgboost: 3.1.3
torch: 2.10.0+cu128
rdkit: 2025.09.4
scipy: 1.17.0
joblib: 1.5.3
optuna: 4.7.0
tqdm: 4.67.3

## Phase 1: Robust Baseline (Tabular Focus)

**Goal:** Establish a strong benchmark using Gradient Boosting on structured features.

### Data Processing

- **Numerical**: `Half_Life`, `Molecular_Weight` (computed from SMILES), `LogP` (from SMILES).
- **Categorical**: `Elimination_Route`, `CYP450_Enzymes`. Use Target Encoding or CatBoost internal encoding.
- **Text (Simple)**: TF-IDF/SVD on `Mechanism`, `Pharmacodynamics`.
- **Fingerprints**: Generate Morgan Fingerprints (ECFP4) from `SMILES` (using RDKit).

### Models

1. **Severity**: LightGBM / CatBoost (Multi-class).
2. **Side Effects**: Chain of Binary Classifiers (predict most frequent first).
3. **PRR**: Regressor with custom objective (Masked MSE - only penalize if True > 0).

### Evaluation

- Implement the exact **Hardcore Clinical Score** locally.
- 5-Fold Stratified Cross-Validation (stratified by Severity or Drug Clusters).

---

## Phase 2: Deep Learning on Molecules (Graph Neural Networks)

**Goal:** Capture structural dependencies that fingerprints miss.

### Architecture

- **Input**: SMILES strings converted to Graphs (Nodes=Atoms, Edges=Bonds).
- **Encoder**:
  - **GATv2** (Graph Attention Network) or **MPNN** (Message Passing Neural Network).
  - Siamese Network: Share weights for Drug A and Drug B encoders.
- **Fusion**: Concatenate Embedding A + Embedding B + Tabular Features.
- **Heads**:
  - `Severity_Head`: Softmax.
  - `SideEffect_Head`: Sigmoid (50 outputs).
  - `PRR_Head`: ReLU (Positive only) or Linear.

### Training Hygiene

- **Loss**: Weighted sum of CrossEntropy (Severity), BCE (SideEffects), and MaskedMSE (PRR).
- **Optimizer**: AdamW with Cosine Annealing.

---

## Phase 3: NLP & Multi-Modal (Transformers)

**Goal:** Exploit the rich text descriptions (Mechanism, Pharmacodynamics).

### Text Encoder

- **Model**: **PubMedBERT** or **BioClinicalBERT** (HuggingFace).
- **Input**: Concatenate `Mechanism` + `Pharmacodynamics` + `Metabolism` for Drug A and B.
- **Pooling**: [CLS] token or Mean Pooling.

### Multi-Modal Fusion

- **Late Fusion**: Train GNN (Phase 2) and BERT separately, concatenate embeddings, train a small MLP head.
- **Cross-Attention**: Use a Transformer Decoder to attend to Graph Nodes (Keys/Values) using Text Embeddings (Queries).

---

## Phase 4: SOTA "Bonkers" Mode

**Goal:** Absolute peak performance using cutting-edge techniques.

### 1. Graphormer (Graph Transformers)

- Replace GNNs with **Graphormer** (SOTA for molecular representation).
- Add **3D Conformer** features (generate 3D coordinates using RDKit, use SchNet/DimNet).

### 2. Pre-training / Transfer Learning

- **ChemBERTa**: Use a Transformer pre-trained on 10M+ SMILES strings (Masked Language Modeling on SMILES).
- **Contrastive Learning (CLIP-style)**:
  - Train an encoder to maximize similarity between (Drug A, Drug B, Interaction) triplets and minimize for negative pairs.
  - Use this pre-trained interaction encoder as the backbone.

### 3. Metric Hacking & Post-Processing

- **PRR Calibration**: Fit a localized regression model (e.g., kNN or Gaussian Process) on the errors of the main model to correct PRR predictions.
- **Threshold Optimization**: Use Differential Evolution or Bayesian Optimization to find the optimal probability threshold for *each* of the 50 side effects to maximize Micro-F1.
- **Ensemble**: Stacking Model (Logistic Regression / MLP as meta-learner) assessing predictions from GNN, Gradient Boosting, and BERT models.

## Execution Roadmap

1. **Step 1:** Implement **Phase 1 (Baseline)** to get a score on the board.
2. **Step 2:** Generate RDKit features (Fingerprints, Physicochemical props) to boost Phase 1.
3. **Step 3:** Implement **Phase 2 (GNN)** in PyTorch Geometric / DGL.
4. **Step 4:** Analyze errors. If text is informative (e.g., specific enzymes mentioned), move to **Phase 3 (NLP)**.
5. **Step 5:** Ensemble everything.
