# FDS Pokémon Battles Prediction 2025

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