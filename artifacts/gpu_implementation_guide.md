# GPU Optimization Guide: Deep Pharma Challenge

This document provides a technical roadmap for optimizing the Deep Pharma pipeline using an NVIDIA RTX 3050 (6GB VRAM). It covers two distinct strategies: GPU-accelerated Gradient Boosting (Strategy A) and a new Multi-Task Neural Network (Strategy B).

---

## Strategy A: GBM GPU acceleration
**Goal:** Offload the current 505-model training pipeline (5 folds x 101 models) to the GPU.

### 1. Configuration Updates (`src/config.py`)
Add a `device` parameter to `ExperimentConfig` and update the model dictionaries:

```python
# Add to ExperimentConfig
use_gpu: bool = True

# Update params
self.lgbm_params.update({"device": "gpu", "gpu_use_dp": False}) # dp=False for speed
self.catboost_params.update({"task_type": "GPU", "devices": "0"})
self.xgboost_params.update({"tree_method": "gpu_hist", "predictor": "gpu_predictor"})
```

### 2. Trainer Modifications (`src/training.py`)
Update `create_classifier` and `create_regressor` to pass the GPU flags.
> [!IMPORTANT]
> **Memory Cleanup:** To prevent "Out of Memory" (OOM) errors during the 50-model loop, explicitly delete model objects and call `gc.collect()` after each model finishes training.

---

## Strategy B: Multi-Task Neural Network (New Model)
**Goal:** Replace the 101 separate models with a single "Three-Headed" PyTorch architecture.

### 1. New File: `src/models_torch.py`
Implement a shared backbone with task-specific heads.

```python
import torch.nn as nn

class MultiTaskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU()
        )
        
        # Head 1: Severity (4 classes)
        self.severity_head = nn.Linear(512, 4)
        
        # Head 2: Side Effects (50 binary)
        self.binary_head = nn.Linear(512, 50)
        
        # Head 3: PRR (50 values)
        self.prr_head = nn.Linear(512, 50)

    def forward(self, x):
        features = self.backbone(x)
        return {
            'severity': self.severity_head(features),
            'binary': torch.sigmoid(self.binary_head(features)),
            'prr': torch.relu(self.prr_head(features)) # PRR is always >= 0
        }
```

### 2. Integration: `src/training_torch.py`
Create a new trainer class `MultiTaskTorchTrainer`.
*   **Loss Function:** Weighted sum of `CrossEntropyLoss` (Severity), `BCELoss` (Binary), and `MSELoss` (PRR).
*   **Masking:** For PRR, only calculate loss where the ground truth exists or is significant.
*   **Optimization:** Use `AdamW` with a `OneCycleLR` scheduler for fast convergence on GPU.

### 3. Execution Plan for Claude
1.  **Environment Check:** Verify `torch.cuda.is_available()`.
2.  **Dataset Transformation:** Convert large NumPy feature matrices to `torch.Tensor` using `DataLoader(pin_memory=True)`.
3.  **Batch Size:** Use `512` or `1024` for the RTX 3050.
4.  **Validation:** Use the `hardcore_clinical_score` after each epoch to monitor performance.

---

## Hardware Tips for RTX 3050 (6GB)
*   **Mixed Precision:** Use `torch.cuda.amp.autocast()` to reduce VRAM usage and speed up Strategy B.
*   **Monitoring:** Use `nvidia-smi -l 1` in the terminal to watch VRAM usage during the 101-model loops of Strategy A.
