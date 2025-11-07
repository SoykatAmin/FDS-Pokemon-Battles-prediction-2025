"""
Hyperparameter tuning for GradientBoosting using Optuna
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import optuna
from optuna.samplers import TPESampler
import joblib
from load_data import load_train_data
from features import create_simple_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')

# Load and featurize
print('Loading data...')
train_data = load_train_data(TRAIN_PATH)
print('Creating features...')
train_df = create_simple_features(train_data)
features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X_train = train_df[features].values
y_train = train_df['player_won'].values

# Build preprocessor
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define objective function
def objective(trial):
    # Hyperparameters to tune
    n_estimators = trial.suggest_int('n_estimators', 100, 600)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.2, log=True)
    max_depth = trial.suggest_int('max_depth', 3, 10)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 30)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
    subsample = trial.suggest_float('subsample', 0.6, 1.0)
    max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.7, 0.9])
    
    # Create pipeline
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            subsample=subsample,
            max_features=max_features,
            random_state=42
        ))
    ])
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=1)
    
    return scores.mean()

# Create study
study = optuna.create_study(
    direction='maximize',
    sampler=TPESampler(seed=42)
)

# Optimize
print("Starting GradientBoosting hyperparameter optimization...")
study.optimize(objective, n_trials=30, show_progress_bar=True)

# Print results
print(f"\nBest trial: {study.best_trial.number}")
print(f"Best CV score: {study.best_value:.4f}")
print(f"Best parameters: {study.best_params}")

# Save results
results_df = study.trials_dataframe()
results_df.to_csv('tuning/gradientboost_search_results.csv', index=False)
print(f"\nResults saved to tuning/gradientboost_search_results.csv")

# Save best model
best_pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', GradientBoostingClassifier(**study.best_params, random_state=42))
])
best_pipeline.fit(X_train, y_train)
joblib.dump(best_pipeline, 'tuning/gradientboost_best_subset.joblib')
print(f"Best model saved to tuning/gradientboost_best_subset.joblib")
