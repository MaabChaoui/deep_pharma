# Deep Pharma Challenge 2026: Problem Description

## 🎯 Goal
The objective is to predict the safety profile of drug pairs (Drug-Drug Interactions - DDIs). Specifically, for each pair of drugs (Drug A and Drug B), the model must predict:
1.  **Severity**: The clinical severity of the interaction (Minor, Moderate, Major).
2.  **Side Effects**: Which of 50 specific side effects will occur (Binary Classification).
3.  **Risk (PRR)**: The Proportional Reporting Ratio for each side effect (Regression).

## 📂 Dataset Overview
The dataset contains drug pairs with rich multimodal features:
-   **Chemical Structure**: SMILES strings for both drugs.
-   **Pharmacology**: Text descriptions of Mechanism of Action (MoA), Pharmacodynamics.
-   **Pharmacokinetics (ADME)**: Absorption, Metabolism, Excretion details, Half-Life, Protein Binding.
-   **Metabolic Enzymes**: CYP450 enzymes involved in metabolism.
-   **Clinical Info**: Indications, Warnings, Toxicity.

### Files
-   `train.csv`: ~15,000 labeled pairs.
-   `test.csv`: ~4,000 unlabeled pairs (Cold Start / New Scaffolds).
-   `sample_submission.csv`: Format for submission.

## 🧬 Input Features
For each drug (A and B), we have:
-   `SMILES`: Chemical structure (e.g., `COc1cc2c3cc1...`).
-   `Mechanism`, `Pharmacodynamics`: Detailed text descriptions.
-   `Metabolism`, `Half_Life`, `Absorption`, `Elimination_Route`: PK parameters.
-   `Toxicity`, `Warning`, `Indication`: Clinical text.
-   `CYP450_Enzymes`: Specific enzymes (critical for DDI prediction).

## 🎯 Target Variables (Output)
1.  **`Severity`** (Multiclass):
    -   `Minor`, `Moderate`, `Major`, `Contraindication`.
    -   **Evaluation**: Macro F1-Score.

2.  **`Target_Binary_[SideEffect]`** (Multi-label Binary):
    -   50 columns (e.g., `Target_Binary_Nausea`).
    -   `1` if side effect occurs, `0` otherwise.
    -   **Evaluation**: Micro F1-Score.

3.  **`Target_PRR_[SideEffect]`** (Regression):
    -   50 columns (e.g., `Target_PRR_Nausea`).
    -   Predict the PRR value (float).
    -   **Evaluation**: Inverse RMSE on Masked Data (calculated only when True PRR > 0).

## 📊 Evaluation Metric (Hardcore Clinical Score)
The final score (0.0 - 1.0) is a weighted sum:
$$ Score = 0.4 \times F1_{Severity}^{(Macro)} + 0.3 \times F1_{SideEffects}^{(Micro)} + 0.3 \times S_{PRR} $$

Where $S_{PRR} = \frac{1}{1 + RMSE_{masked}}$.

## 📝 Submission Format
A CSV file with the following columns:
-   `Pair_ID`
-   `Severity` (String predictions)
-   `Target_Binary_[SideEffect]` (0/1) for all 50 side effects.
-   `Target_PRR_[SideEffect]` (Float) for all 50 side effects.
