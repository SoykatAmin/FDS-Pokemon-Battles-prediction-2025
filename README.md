# Pokemon Battle Outcome Prediction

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