"""
Hyperparameter tuning for LinearSVC using Optuna
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import optuna
from optuna.samplers import TPESampler
import joblib
from load_data import load_train_data
from features import create_simple_features
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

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
    loss = trial.suggest_categorical('loss', ['hinge', 'squared_hinge'])
    penalty = trial.suggest_categorical('penalty', ['l2'])
    class_weight = trial.suggest_categorical('class_weight', [None, 'balanced'])
    
    # Create pipeline with calibration for probability estimates
    base_clf = LinearSVC(
        C=C,
        loss=loss,
        penalty=penalty,
        class_weight=class_weight,
        dual=True,
        max_iter=50000,
        random_state=42
    )
    
    # Wrap in CalibratedClassifierCV for probability estimates
    clf = CalibratedClassifierCV(base_clf, cv=3, method='sigmoid')
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', clf)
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
print("Starting LinearSVC hyperparameter optimization...")
study.optimize(objective, n_trials=30, show_progress_bar=True)

# Print results
print(f"\nBest trial: {study.best_trial.number}")
print(f"Best CV score: {study.best_value:.4f}")
print(f"Best parameters: {study.best_params}")

# Save results
results_df = study.trials_dataframe()
results_df.to_csv('tuning/linearsvc_search_results.csv', index=False)
print(f"\nResults saved to tuning/linearsvc_search_results.csv")

# Save best model
base_clf = LinearSVC(**study.best_params, dual=True, max_iter=50000, random_state=42)
best_clf = CalibratedClassifierCV(base_clf, cv=3, method='sigmoid')
best_pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', best_clf)
])
best_pipeline.fit(X_train, y_train)
joblib.dump(best_pipeline, 'tuning/linearsvc_best_subset.joblib')
print(f"Best model saved to tuning/linearsvc_best_subset.joblib")
