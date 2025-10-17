"""
Optimized Weighted Ensemble - Find optimal weights for model combination

This script trains base models and uses optimization to find the best
weights for combining their predictions.

Usage:
    python train_optimized_weights.py --top-k 300
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn import metrics
from scipy.optimize import minimize, differential_evolution
import argparse
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
train_data = load_train_data(TRAIN_PATH)
parser = argparse.ArgumentParser()
parser.add_argument('--top-k', type=int, default=0)
args = parser.parse_args()

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)
train_df = add_interaction_features(train_df)

# Feature selection
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
features = all_features
if args.top_k > 0:
    FEATURE_IMPORTANCE_CSV = 'reports/feature_importances.csv'
    if os.path.exists(FEATURE_IMPORTANCE_CSV):
        df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
        if 'feature' in df_imp.columns:
            top_features = df_imp['feature'].tolist()[:args.top_k]
            features = [f for f in top_features if f in all_features]
            print(f'Using top {len(features)} features')
    else:
        print('Using all features')
else:
    print(f'Using all {len(features)} features')

X = train_df[features].values
y = train_df['player_won'].values

# Preprocessing
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

print(f'\nTraining base models for optimized ensemble...\n')

# Define base models
base_models = {
    'logreg': Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000))
    ]),
    'rf': Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                       max_depth=10, min_samples_split=20))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(n_estimators=700, learning_rate=0.05,
                                   verbosity=-1, random_state=42, n_jobs=-1,
                                   reg_alpha=1.5, reg_lambda=2.0, num_leaves=25, max_depth=5))
    ]),
    'xgb': Pipeline([
        ('pre', preprocessor),
        ('clf', xgb.XGBClassifier(n_estimators=400, learning_rate=0.05,
                                  verbosity=0, random_state=42, n_jobs=4,
                                  max_depth=5, min_child_weight=14))
    ]),
    'catboost': Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(iterations=600, learning_rate=0.04, depth=6,
                                   random_state=42, verbose=0, thread_count=4,
                                   l2_leaf_reg=2.0, bagging_temperature=1.5))
    ])
}

# Generate out-of-fold predictions for weight optimization
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_predictions = np.zeros((len(X), len(base_models)))
model_names = list(base_models.keys())

print('Generating out-of-fold predictions...\n')
for i, (name, model) in enumerate(base_models.items()):
    print(f'Training {name}...')
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model_clone = Pipeline([
            ('pre', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', model.named_steps['clf'].__class__(**model.named_steps['clf'].get_params()))
        ])
        
        model_clone.fit(X_train, y_train)
        oof_predictions[val_idx, i] = model_clone.predict_proba(X_val)[:, 1]

print('\n' + '='*70)
print('OPTIMIZING ENSEMBLE WEIGHTS')
print('='*70 + '\n')

# Objective function for optimization
def objective(weights):
    """Negative AUC score (to minimize)"""
    weights = np.array(weights)
    weights = weights / weights.sum()  # Normalize
    weighted_preds = np.dot(oof_predictions, weights)
    auc = metrics.roc_auc_score(y, weighted_preds)
    return -auc  # Negative because we minimize

# Constraints: weights sum to 1 and are non-negative
n_models = len(base_models)
bounds = [(0, 1) for _ in range(n_models)]
initial_weights = np.ones(n_models) / n_models

print('Method 1: Nelder-Mead optimization...')
result_nm = minimize(
    objective,
    initial_weights,
    method='Nelder-Mead',
    options={'maxiter': 1000}
)
weights_nm = result_nm.x / result_nm.x.sum()
auc_nm = -result_nm.fun

print('Method 2: Differential Evolution...')
result_de = differential_evolution(
    objective,
    bounds,
    strategy='best1bin',
    maxiter=100,
    seed=42
)
weights_de = result_de.x / result_de.x.sum()
auc_de = -result_de.fun

# Choose best method
if auc_de > auc_nm:
    optimal_weights = weights_de
    optimal_auc = auc_de
    method = 'Differential Evolution'
else:
    optimal_weights = weights_nm
    optimal_auc = auc_nm
    method = 'Nelder-Mead'

print(f'\n{"="*70}')
print('OPTIMIZATION RESULTS')
print(f'{"="*70}')
print(f'\nBest method: {method}')
print(f'Optimal AUC: {optimal_auc:.6f}')
print(f'\nOptimal weights:')
for name, weight in zip(model_names, optimal_weights):
    print(f'  {name:15s}: {weight:.4f}')

# Compare with equal weights
equal_weights = np.ones(n_models) / n_models
equal_weighted_preds = np.dot(oof_predictions, equal_weights)
equal_auc = metrics.roc_auc_score(y, equal_weighted_preds)

print(f'\nEqual weights AUC: {equal_auc:.6f}')
print(f'Improvement: +{(optimal_auc - equal_auc)*100:.3f}% AUC')
print('='*70 + '\n')

# Train final models on full dataset
print('Training final models on full dataset...')
trained_models = {}
for name, model in base_models.items():
    print(f'  Training {name}...')
    model.fit(X, y)
    trained_models[name] = model
    joblib.dump(model, os.path.join(MODEL_DIR, f'{name}_optimized.joblib'))

# Save optimal weights
weights_dict = {
    'model_names': model_names,
    'optimal_weights': optimal_weights.tolist(),
    'optimal_auc': optimal_auc,
    'method': method
}

import json
with open(os.path.join(MODEL_DIR, 'optimal_weights.json'), 'w') as f:
    json.dump(weights_dict, f, indent=2)

print(f'\n✓ Optimal weights saved to {MODEL_DIR}/optimal_weights.json')
print('✓ All models saved with "_optimized" suffix')
print('\nDone! Use these weights for final predictions.')
