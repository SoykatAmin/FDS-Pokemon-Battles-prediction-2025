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
import json
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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

def load_tuning_params(model_name='logistic'):
    """Load tuned parameters from JSON files, with fallback to defaults."""
    tuning_files = [
        os.path.join('tuning', f'{model_name}_tuning_results.json'),
        os.path.join('tuning', f'{model_name.lower()}_tuning_results.json'),
    ]
    
    for tuning_file in tuning_files:
        if os.path.exists(tuning_file):
            try:
                with open(tuning_file, 'r') as f:
                    data = json.load(f)
                    params = data.get('best_performance', {}).get('best_params', {})
                    
                    if model_name == 'logistic':
                        # Extract LogisticRegression parameters and remove clf__ prefix
                        lr_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                lr_params[param_name] = value
                        
                        # Set default values for required parameters
                        lr_params.setdefault('random_state', 42)
                        lr_params.setdefault('solver', 'saga')
                        lr_params.setdefault('max_iter', 10000)
                        
                        # Handle None values properly
                        if lr_params.get('class_weight') is None:
                            lr_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return lr_params
                        
                    elif model_name in ['lgb', 'lightgbm']:
                        # Extract LightGBM parameters and remove clf__ prefix
                        lgb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                lgb_params[param_name] = value
                        
                        # Set default values for required parameters
                        lgb_params.setdefault('random_state', 42)
                        lgb_params.setdefault('verbosity', -1)
                        lgb_params.setdefault('n_jobs', -1)
                        
                        # Handle None values properly
                        if lgb_params.get('class_weight') is None:
                            lgb_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return lgb_params
                        
                    elif model_name in ['xgb', 'xgboost']:
                        # Extract XGBoost parameters and remove clf__ prefix
                        xgb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                xgb_params[param_name] = value
                        
                        # Set default values for required parameters
                        xgb_params.setdefault('random_state', 42)
                        xgb_params.setdefault('eval_metric', 'logloss')
                        xgb_params.setdefault('verbosity', 0)
                        xgb_params.setdefault('n_jobs', 4)
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return xgb_params
                        
                    elif model_name in ['catboost', 'catboostclassifier']:
                        # Extract CatBoost parameters and remove clf__ prefix
                        cat_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                cat_params[param_name] = value
                        
                        # Set default values for required parameters
                        cat_params.setdefault('random_state', 42)
                        cat_params.setdefault('verbose', 0)
                        cat_params.setdefault('thread_count', 4)
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return cat_params
                        
                    elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
                        # Extract GradientBoosting parameters and remove clf__ prefix
                        gb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                gb_params[param_name] = value
                        
                        # Set default values for required parameters
                        gb_params.setdefault('random_state', 42)
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return gb_params
                        
                    elif model_name in ['linearsvc', 'svm_linear']:
                        # Extract LinearSVC parameters and remove clf__ prefix
                        svm_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                svm_params[param_name] = value
                        
                        # Set default values for required parameters
                        svm_params.setdefault('random_state', 42)
                        svm_params.setdefault('max_iter', 10000)
                        
                        # Handle None values properly
                        if svm_params.get('class_weight') is None:
                            svm_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        return svm_params
                        
            except Exception as e:
                print(f"Warning: Could not load parameters from {tuning_file}: {e}")
                continue
    
    # Fallback to default parameters
    print(f"⚠️  No tuning results found for {model_name}, using default parameters")
    if model_name == 'logistic':
        return {
            'random_state': 42,
            'solver': 'saga',
            'max_iter': 10000,
            'n_jobs': -1,
            'penalty': 'elasticnet',
            'C': 0.1,
            'l1_ratio': 0.3
        }
    elif model_name in ['lgb', 'lightgbm']:
        return {
            'random_state': 42,
            'verbosity': -1,
            'n_jobs': -1,
            'force_col_wise': True,
            'n_estimators': 300,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'max_depth': -1
        }
    elif model_name in ['xgb', 'xgboost']:
        return {
            'random_state': 42,
            'eval_metric': 'logloss',
            'verbosity': 0,
            'n_jobs': 4,
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'max_depth': 6
        }
    elif model_name in ['catboost', 'catboostclassifier']:
        return {
            'random_state': 42,
            'verbose': 0,
            'thread_count': 4,
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6
        }
    elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
        return {
            'random_state': 42,
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 3
        }
    elif model_name in ['linearsvc', 'svm_linear']:
        return {
            'random_state': 42,
            'max_iter': 10000,
            'C': 1.0,
            'dual': 'auto'
        }
    return {}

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
    FEATURE_IMPORTANCE_CSV = 'reports/greedy_features/feature_importance_rankings.csv'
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

# Load tuned parameters dynamically (same as train_compare_models.py)
logreg_params = load_tuning_params('logistic')
lgb_params = load_tuning_params('lgb')
xgb_params = load_tuning_params('xgb')
catboost_params = load_tuning_params('catboost')
gradientboosting_params = load_tuning_params('gradientboosting')
linearsvc_params = load_tuning_params('linearsvc')

# Define base models with TUNED parameters
base_models = {
    'logreg': Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(**logreg_params))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(**lgb_params))
    ]),
    'xgb': Pipeline([
        ('pre', preprocessor),
        ('clf', xgb.XGBClassifier(n_estimators=341, learning_rate=0.0324, eval_metric='logloss',
                              verbosity=0, random_state=42, n_jobs=4,
                              reg_alpha=1.67, reg_lambda=2.89, subsample=0.733, colsample_bytree=0.666,
                              max_depth=7, min_child_weight=13, gamma=0.0694))
    ]),
    'catboost': Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(iterations=495, learning_rate=0.0373, depth=6,
                               random_state=42, verbose=0, thread_count=4,
                               l2_leaf_reg=2.56, bagging_temperature=1.40,
                               random_strength=0.90))
    ]),
    'gradient_boosting': Pipeline([
    ('pre', preprocessor),
    ('clf', GradientBoostingClassifier(n_estimators=400, learning_rate=0.06572929284732229,
                                    max_depth=3, max_features='sqrt', min_impurity_decrease=0.005,
                                    min_samples_leaf=2, min_samples_split=22,
                                    subsample=0.7238915822865458, random_state=42)),
    ]),
    'linearsvc': Pipeline([ 
            ('pre', preprocessor),
            ('clf', CalibratedClassifierCV(
                LinearSVC(**linearsvc_params),
                cv=3, method='sigmoid'
            ))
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
        
        # Use sklearn's clone function to properly handle all model types including CalibratedClassifierCV
        model_clone = clone(model)
        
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
