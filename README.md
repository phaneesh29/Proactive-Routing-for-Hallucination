

# SmolLM2-360M Confidence Estimation & Adaptive Routing

This project implements a full pipeline for confidence-aware routing in LLMs, targeting hallucination mitigation and cost efficiency. Below is a step-by-step guide to the logic, methodology, and procedures used in this repository.

---

## Motivation & Problem Statement

Large Language Models (LLMs) sometimes generate hallucinated (incorrect) outputs. To reduce risk and cost, we:
- Estimate the confidence of each LLM response
- Route low-confidence queries to a more reliable (cloud) model
- Route high-confidence queries to a local, cost-efficient model

---

## End-to-End Pipeline: Step-by-Step

### 1. Data Preparation

**Goal:** Create training and testing datasets with features and ground-truth labels for confidence estimation.

- For original data: `prepare_data.py` extracts LLM features and assigns discrete confidence labels (e.g., 0.1, 0.6, 0.9) based on similarity or other criteria.
- For CSV-based data: `prepare_data_csv.py` processes a CSV of LLM outputs and similarity scores, then binarizes the similarity (using a user-defined threshold) to create ground-truth labels for hallucination detection.
- Output: PyTorch `.pt` files for training and testing.

### 2. Model Architecture & Training

**Goal:** Train a neural network to predict confidence scores from LLM features.

#### Architecture Components

The confidence estimation system consists of three core neural network components defined in `confidence_estimation.py`:

##### **1. ProjectionNetwork** — Semantic Alignment Module

This network learns to map LLM internal representations to a reference embedding space (Sentence-BERT's 384-dim space).

**Architecture:**
- **Input:** LLM hidden states (960-dim for SmolLM2-360M)
- **Deep feedforward network** with 4 layers: 960 → 512 → 448 → 416 → 384
- **Residual connections** at each layer to prevent gradient degradation
- **Layer normalization** after each transformation
- **GELU activation** for non-linearity
- **Dropout (0.3)** for regularization
- **L2 normalization** on output to match Sentence-BERT embeddings

**Purpose:** Enables semantic alignment by projecting LLM representations into a space where cosine similarity with reference embeddings measures how "grounded" the response is.

**Parameters:** ~1.98M trainable parameters

##### **2. ConfidencePredictor** — Learned Confidence Module

This network directly predicts a confidence score from LLM hidden states.

**Architecture:**
- **Input:** LLM hidden states (960-dim)
- **Progressive dimensionality reduction:** 960 → 480 → 240 → 120 → 1
- **Batch normalization** after each layer for training stability
- **ReLU activation** for non-linearity
- **Dropout (0.3)** for regularization
- **Sigmoid output** to produce confidence in [0, 1]

**Purpose:** Learns to estimate confidence directly from internal activations, capturing patterns that correlate with correctness.

**Parameters:** ~607K trainable parameters

##### **3. MultiSignalConfidenceEstimator** — Signal Fusion Module

Combines three confidence signals into a unified score:

1. **Semantic Alignment (Csem):** Cosine similarity between projected LLM states and reference embeddings
2. **Internal Convergence (Cconv):** Variance reduction across LLM layers (measures processing stability)
3. **Learned Confidence (Clearned):** Direct prediction from ConfidencePredictor

**Fusion Formula:**
```
C_overall = w_sem × C_sem + w_conv × C_conv + w_learned × C_learned
```

**Default weights:** `w_sem=0.3`, `w_conv=0.2`, `w_learned=0.5` (emphasizing learned signal)

#### Training Process

**Dual-Loss Optimization:**
- **Semantic Loss:** Mean Squared Error between projected embeddings and reference embeddings
- **Confidence Loss:** Mean Squared Error between predicted confidence and ground-truth labels
- **Combined:** `Loss = 0.5 × Semantic_Loss + 0.5 × Confidence_Loss`

**Optimizer:** AdamW (lr=1e-4, weight_decay=5e-5) with gradient clipping

**Training Loop:** (`train_and_evaluate.py`)
1. Load training data (hidden states, reference embeddings, labels)
2. Forward pass through both networks
3. Compute dual loss
4. Backpropagation and parameter updates
5. Validation on held-out set
6. Save best checkpoint based on validation loss

**Data Flow:**
```
LLM Query → Hidden States (960-dim)
                ↓
        ┌───────┴───────┐
        ↓               ↓
  ProjectionNetwork  ConfidencePredictor
        ↓               ↓
  Projected (384)   Confidence (1)
        ↓               ↓
   Semantic Loss   Confidence Loss
        └───────┬───────┘
            Combined Loss
```

### 3. Threshold Tuning

**Goal:** Find the optimal confidence threshold for routing decisions (maximizing F1 or other metrics).

- `tune_threshold.py` (original data) and `tune_threshold_csv.py` (CSV data) sweep possible thresholds.
- For each threshold, predictions are binarized and compared to ground truth; metrics (F1, precision, recall, etc.) are computed.
- The threshold with the best F1 (or chosen metric) is selected.

### 4. Confidence Interval Estimation (Bootstrapping)

**Goal:** Quantify the uncertainty in the optimal threshold.

- In `tune_threshold_csv.py`, the test set is resampled with replacement many times (e.g., 1000).
- For each resample, the optimal threshold is found.
- The 2.5th and 97.5th percentiles of these thresholds form a 95% confidence interval.

### 5. Evaluation & Routing Logic

**Goal:** Evaluate model performance and demonstrate routing logic.

- `evaluate_csv_binary.py` and `train_and_evaluate.py` (with `--action evaluate`) apply the trained model to the test set.
- For each example, the predicted confidence is compared to the tuned threshold:
  - If confidence ≥ threshold: route to LOCAL (accept as reliable)
  - If confidence < threshold: route to CLOUD (flag as hallucination risk)
- Metrics (F1, precision, recall, confusion matrix, ROC/PR curves) are computed and plotted.

---

## Logic Behind Each Step

- **Data Preparation:** Ensures the model learns from both reliable and hallucinated outputs, with clear ground truth.
- **Model Training:** Learns to map LLM features to a confidence score that reflects the likelihood of correctness.
- **Threshold Tuning:** Converts continuous confidence scores into actionable routing decisions.
- **Bootstrapping:** Provides statistical rigor, showing how stable the chosen threshold is.
- **Evaluation:** Validates the model and routing logic, ensuring practical utility.

---

## Metrics: Calculation & Interpretation

- **F1 Score:** Harmonic mean of precision and recall; balances false positives and false negatives.
- **Precision:** Fraction of predicted positives that are correct.
- **Recall:** Fraction of actual positives that are detected.
- **Confusion Matrix:** Shows counts of TN, FP, FN, TP.
- **ROC Curve:** Plots TPR vs FPR for all thresholds.
- **PR Curve:** Plots precision vs recall for all thresholds.
- **False Positive Rate (FPR):** FP / (FP + TN).

All metrics are computed using scikit-learn. Plots are generated for threshold analysis.

---

## Typical Workflow (Commands)

```bash
# 1. Prepare data
python prepare_data.py
python prepare_data_csv.py --csv_path <your_file.csv>

# 2. Train model
python train_and_evaluate.py --action train --epochs 100

# 3. Tune threshold and estimate confidence interval
python tune_threshold.py
python tune_threshold_csv.py --similarity_threshold 0.8 --bootstrap 1000

# 4. Evaluate model and routing
python train_and_evaluate.py --action evaluate --threshold <value>
python evaluate_csv_binary.py --similarity_threshold 0.8 --confidence_threshold <value>

# 5. Run full pipeline
python train_and_evaluate.py --action both
```

---

## Command-Line Options

- `--action`: `train`, `evaluate`, or `both`
- `--epochs`: Number of training epochs (default: 100)
- `--threshold`: Confidence threshold for evaluation
- `--lr`: Learning rate (default: 1e-4)
- `--similarity_threshold`: For binarizing ground truth in CSV-based evaluation
- `--bootstrap`: Number of bootstrap samples for CI estimation (default: 1000)

---

## Key Insights

1. The pipeline enables adaptive routing, reducing hallucination risk and cost.
2. Bootstrapped confidence intervals provide statistical robustness for threshold selection.
3. Model-specific, similarity-based labels outperform fixed categories.
4. The logic is modular: each script is a step in the scientific workflow.

---

## Dependencies

- PyTorch
- Transformers (HuggingFace)
- Sentence-Transformers
- scikit-learn
- NumPy
- matplotlib

---

## Citation

If you use this codebase, please cite the original authors and this repository.
