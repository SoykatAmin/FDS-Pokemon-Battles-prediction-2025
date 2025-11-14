# FDS Pokémon Battles Prediction 2025

<<<<<<< HEAD
This repository contains code for predicting Pokémon battle outcomes from a dataset of simulated VGC-style battles. It includes feature extraction, model training/evaluation, ensemble methods, and utilities to generate competition-ready submissions.

Purpose
- Reproducible feature extraction (static and interaction features).
- Train and compare multiple models with consistent preprocessing.
- Build ensembles (voting/stacking) and generate binary submissions.

Repository structure (important files)
- `features.py` — feature engineering utilities (`create_simple_features`, `add_interaction_features`).
- `load_data.py` — dataset loading helpers for train/test JSONL files.
- `train_compare_models.py` — run cross-validation, compare models, and save trained artifacts to `models/`.
- `models.py` — programmatic model definitions and `get_models()` helper (pipelines with preprocessor).
- `submission.py` — `make_submission(model_path, feature_list, ...)` helper and CLI to create binary `submission.csv`.
- `dataset/` — input `train.jsonl`, `test.jsonl`, and `sample_submission.csv`.
- `models/` — directory where trained `.joblib` artifacts are saved.
- `reports/` — generated CSVs with feature lists, learning curves, and other reports.

Quickstart
1. Create and activate a Python virtual environment (Python 3.8+ recommended).
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Train and compare models (runs cross-validation and saves models):

```powershell
python train_compare_models.py --top-k 0
```

Feature lists
- If you want to control exactly which features are used in production submissions, create a CSV (e.g. `feature_list.csv`) with a column named `feature` (or the first column will be used). The `submission.py` script and other helpers will read features from this CSV to ensure training and test use the same columns.

Generating a binary submission
- The repository includes `submission.py` which exposes `make_submission(model_path, feature_list, output_path, add_interactions=True)` and a CLI wrapper. The function always writes binary predictions (0/1) by thresholding probabilities at 0.5.

Command-line example (uses CSV feature list):

```powershell
python submission.py --model models/lgb.joblib --features-csv feature_list.csv --output submission.csv
```

If you don't pass `--features-csv`, submission.py tries to load a saved features file alongside the model (e.g. `models/lgb_features.joblib`).

Ensembles
- `models.py` contains `get_models()` which returns model pipelines and ensemble definitions (stacking, voting). You can import this in notebooks or scripts to get consistent pipelines.

Notes & troubleshooting
- Early stopping message like "Early stopping failed, falling back to standard fit: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'" is harmless: the training code attempts to call `fit` with early stopping when a fitted preprocessor pipeline is involved, and falls back to a standard `fit()` if the signature doesn't accept that argument. Models still train correctly.
- If any model lacks `predict_proba`, we use `decision_function` and normalize to [0,1] as a fallback for ensemble combinations.

Recommended workflow for Kaggle or production
1. Run `train_compare_models.py` to produce tuned models in `models/`.
2. Prepare a stable `feature_list.csv` listing all feature names in the order you want used in production.
3. Use `submission.py` to generate a binary `submission.csv` using the model and `feature_list.csv`.

Contributing
- Open issues / PRs for improvements. Follow code style in repository and include tests or small reproducible examples for complex changes.

License: MIT

Contact
- If you need anything else (e.g., a smaller importable API for Kaggle kernels), open an issue describing exactly which functions you want imported.
=======
This project is a complete machine learning pipeline designed to predict the winner of Pokémon battles. It uses detailed battle data, including team composition and turn-by-turn timeline events, to engineer a robust set of features. The pipeline handles feature extraction, model training, cross-validation, and submission generation.

## Project Structure

```
.
├── train.py                # Main script to run the full training & evaluation pipeline
├── submission.py           # Script to generate submission.csv from a trained model
├── features.py             # Core feature engineering logic
├── models.py               # Definitions for all model pipelines
├── evaluation.py           # Cross-validation, metrics, and plotting logic
├── training.py             # Final model training and saving logic
├── data_processing.py      # Data loading, preprocessing, and feature selection
├── config.py               # Path configuration, GPU detection, hyperparameter loading
│
├── dataset/
│   ├── train.jsonl         # Raw training data
│   └── test.jsonl          # Raw test data
│
├── config/                 # Stores .json files with tuned hyperparameters
│   ├── lgb_tuning_results.json
│   └── ...
│
├── tuning/                 # Scripts for hyperparameter tuning
│   ├── tune_lgb.py
│   └── ...
│
├── models/                 # (Output) Saved .joblib model files
│   ├── lgb_best.joblib
│   └── lgb_best_features.joblib
│
└── reports/                # (Output) CSV reports and plots
    ├── model_comparison.csv
    ├── learning_curves.csv
    └── lgb_learning_curve_roc_auc.png
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd FDS-Pokemon-Battles-prediction-2025
    ```

2.  **Install dependencies:**
    This project requires Python 3.x and several packages. You can install them using `pip`:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Data:**
    The `dataset/` directory should contain `train.jsonl` and `test.jsonl`.

## Usage

### 1. Training and Evaluating Models

The main entry point is `train.py`. You can run it from your terminal.

**To train and evaluate all models using all features:**
```bash
python train.py
```

**To run a single model (e.g., LightGBM):**
```bash
python train.py --model lgb
```
*Available models: `logreg`, `lgb`, `xgb`, `catboost`, `gradientboost`, `linearsvc`, `stacking`, `voting`*

**To train using a subset of top features:**
This requires a feature importance file (e.g., `feature_importances.csv`) to exist in the `reports/` directory.

```bash
# Train all models on the top 100 features
python train.py --top-k 100

# Train a single model on the top 150 features
python train.py --model lgb --top-k 150

# Specify a custom feature list file
python train.py --top-k 50 --feature-list my_custom_features.csv
```

**To disable interaction features:**
```bash
python train.py --no-interactions
```

This script will:
1.  Load and process data, creating all features.
2.  Perform 5-fold cross-validation on the selected models.
3.  Print a comparison table to the console.
4.  Save the full comparison to `reports/model_comparison.csv`.
5.  Save learning curve plots to `reports/`.
6.  Re-train the selected models on the *full* dataset.
7.  Save the final models (e.g., `models/lgb.joblib`) and the "best" model (e.g., `models/lgb_best.joblib` and `models/lgb_best_features.joblib`).

### 2. Generating a Submission

After running `train.py`, you can use `submission.py` to generate predictions on the test set.

This script automatically finds the saved feature list associated with the best model.

```bash
# Generate submission using the 'lgb_best.joblib' model
python submission.py --model models/lgb_best.joblib --output submission_lgb.csv

# Generate submission using a different model
python submission.py --model models/xgb_best.joblib --output submission_xgb.csv
```

This will create `submission_lgb.csv` in the root directory, ready for submission.
>>>>>>> 8a2b6fbb7fa1160d50f159f07567d5aece84fb0b
