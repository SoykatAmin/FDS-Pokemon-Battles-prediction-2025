"""
Hyperparameter tuning for KNN using Optuna
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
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
    n_neighbors = trial.suggest_int('n_neighbors', 3, 50)
    weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
    p = trial.suggest_int('p', 1, 2)  # 1=manhattan, 2=euclidean
    leaf_size = trial.suggest_int('leaf_size', 10, 50)
    algorithm = trial.suggest_categorical('algorithm', ['auto', 'ball_tree', 'kd_tree', 'brute'])
    
    # Create pipeline
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            p=p,
            leaf_size=leaf_size,
            algorithm=algorithm,
            n_jobs=-1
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
print("Starting KNN hyperparameter optimization...")
study.optimize(objective, n_trials=30, show_progress_bar=True)

# Print results
print(f"\nBest trial: {study.best_trial.number}")
print(f"Best CV score: {study.best_value:.4f}")
print(f"Best parameters: {study.best_params}")

# Save results
results_df = study.trials_dataframe()
results_df.to_csv('tuning/knn_search_results.csv', index=False)
print(f"\nResults saved to tuning/knn_search_results.csv")

# Save best model
best_pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', KNeighborsClassifier(**study.best_params, n_jobs=-1))
])
best_pipeline.fit(X_train, y_train)
joblib.dump(best_pipeline, 'tuning/knn_best_subset.joblib')
print(f"Best model saved to tuning/knn_best_subset.joblib")
