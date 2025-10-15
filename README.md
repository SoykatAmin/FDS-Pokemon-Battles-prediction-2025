# Pokemon Battle Outcome Prediction

This repository contains code for predicting Pokémon battle outcomes from a dataset of simulated VGC-style battles. The project includes feature extraction (static and timeline/live features), model training and evaluation, and scripts to generate submissions.

Structure

- `features.py` - feature extraction utilities (static team features, lead matchup, timeline features)
- `load_data.py` - dataset loading helpers
- `main.py` - end-to-end training/evaluation and submission generator
- `train_compare_models.py` - compare multiple classifiers via cross-validation
- `generate_submission.py` - script to make predictions on the test set using a saved model
- `dataset/` - input JSONL files and sample submission
- `models/` - saved model artifacts
- `reports/` - CSV reports and evaluation outputs

Quick start

1. Create and activate a Python 3.11+ virtual environment.
2. Install requirements: `pip install -r requirements.txt`.
3. Run model comparison: `python train_compare_models.py`.

Notes

- Timeline/live features are enabled by default in `features.py`. If you want to run experiments without timeline features, use the `features.create_simple_features` function after modifying it or use the `train_compare_models.py` script variant included in `experiments/`.

License: MIT



## Cristian
### Step 1: Train and compare all models
```
python train_compare_models.py
```
### Step 2: Generate list of top features

```
python evaluate_top_features.py
```
### Step 3: Generate submission 

```
python make_submission_top_features.py --model-path models/*.joblib
```


When you run train_compare_models.py, it evaluates all six models and saves only the best one:​

* If LightGBM is best → models/lgb_best.joblib

* If XGBoost is best → models/xgb_best.joblib

* If RandomForest is best → models/rf_best.joblib

* If Stacking is best → models/stacking_best.joblib

* If Voting is best → models/voting_best.joblib

* If LogisticRegression is best → models/logreg_best.joblib

The script automatically:

Finds whatever *_best.joblib file exists​

Loads that model

Shows you the model comparison results from reports/model_comparison.csv​

Generates predictions with the best model

Names the submission file after the model (e.g., submission_lgb.csv)