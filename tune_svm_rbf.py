"""
Hyperparameter tuning for SVM-RBF using Optuna
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import SVC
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
    C = trial.suggest_float('C', 0.01, 100, log=True)
    gamma = trial.suggest_categorical('gamma', ['scale', 'auto'])
    
    # Create pipeline
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', SVC(
            C=C,
            gamma=gamma,
            kernel='rbf',
            probability=True,
            random_state=42,
            cache_size=1000
        ))
    ])
    
    # Cross-validation (use fewer folds due to computational cost)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=1)
    
    return scores.mean()

# Create study
study = optuna.create_study(
    direction='maximize',
    sampler=TPESampler(seed=42)
)

# Optimize (fewer trials due to computational cost)
print("Starting SVM-RBF hyperparameter optimization...")
print("Note: This may take a while due to SVM's computational complexity...")
study.optimize(objective, n_trials=20, show_progress_bar=True)

# Print results
print(f"\nBest trial: {study.best_trial.number}")
print(f"Best CV score: {study.best_value:.4f}")
print(f"Best parameters: {study.best_params}")

# Save results
results_df = study.trials_dataframe()
results_df.to_csv('tuning/svm_rbf_search_results.csv', index=False)
print(f"\nResults saved to tuning/svm_rbf_search_results.csv")

# Save best model
best_pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', SVC(**study.best_params, kernel='rbf', probability=True, random_state=42))
])
best_pipeline.fit(X_train, y_train)
joblib.dump(best_pipeline, 'tuning/svm_rbf_best_subset.joblib')
print(f"Best model saved to tuning/svm_rbf_best_subset.joblib")
