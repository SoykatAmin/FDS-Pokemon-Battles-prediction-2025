import os
import joblib
import numpy as np
import pandas as pd
import argparse
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import optuna
from optuna.samplers import TPESampler
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Parse arguments
parser = argparse.ArgumentParser(description='Tune models with Optuna. Use --top-k N to tune on top N features (requires reports/feature_importances.csv). Use 0 for all features (default).')
parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = all)')
parser.add_argument('--no-interactions', action='store_true', help='Disable interaction features')
parser.add_argument('--feature-importance-method', type=str, default='feature_importances.csv',
                    help='Feature importance file to use (e.g., feature_importances.csv, model_feature_importances.csv)')
parser.add_argument('--subset-size', type=int, default=2000, help='Number of samples to use for tuning (0 = all data)')
parser.add_argument('--n-trials', type=int, default=30, help='Number of Optuna trials per model')
args = parser.parse_args()

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
TUNE_DIR = 'tuning'
os.makedirs(TUNE_DIR, exist_ok=True)

# Load and featurize
print('Loading data...')
train_data = load_train_data(TRAIN_PATH)
print('Creating features...')
train_df = create_simple_features(train_data)

# Add interaction features
if not args.no_interactions:
    train_df = add_interaction_features(train_df)
else:
    print('Skipping interaction features (--no-interactions flag set)')

# All available features in dataframe
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]

# Feature selection logic
FEATURE_IMPORTANCE_CSV = os.path.join('reports', args.feature_importance_method)
TOP_K_FEATURES = args.top_k if args.top_k and args.top_k > 0 else None
features = None

if TOP_K_FEATURES:
    top_features = None
    if os.path.exists(FEATURE_IMPORTANCE_CSV):
        try:
            df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
            if 'feature' in df_imp.columns:
                if 'selected' in df_imp.columns and 'ranking' in df_imp.columns:
                    sel = df_imp[df_imp['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
                elif 'importance' in df_imp.columns:
                    df_top = df_imp.sort_values('importance', ascending=False)
                    top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
                elif 'mean' in df_imp.columns:
                    df_top = df_imp.sort_values('mean', ascending=False)
                    top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
                else:
                    top_features = df_imp['feature'].tolist()[:TOP_K_FEATURES]
        except Exception as e:
            print(f"Warning: couldn't read feature importances file: {e}")
    if top_features:
        features = [f for f in top_features if f in all_features]
        if len(features) == 0:
            print('Warning: top features file found but none match available features; using all features instead.')
            features = all_features
        else:
            print(f'Using top {len(features)} features from {FEATURE_IMPORTANCE_CSV}')
    else:
        print('Top-K requested but feature importances file missing or invalid; falling back to all features')
        features = all_features
else:
    features = all_features
    print(f'Using all {len(features)} features (no --top-k or top-k=0)')

X_full = train_df[features]
y_full = train_df['player_won']

# Use a random subset to speed up tuning
RANDOM_SEED = 42
SUBSET_N = args.subset_size if args.subset_size > 0 else len(X_full)
if len(X_full) > SUBSET_N:
    np.random.seed(RANDOM_SEED)
    idx = np.random.choice(len(X_full), size=SUBSET_N, replace=False)
    X = X_full.iloc[idx].copy()
    y = y_full.iloc[idx].copy()
    print(f'Using subset of {SUBSET_N} samples for tuning')
else:
    X = X_full.copy()
    y = y_full.copy()
    print(f'Using all {len(X)} samples for tuning')

# convert to numpy arrays to avoid LightGBM warnings about feature names
X = X.values if hasattr(X, 'values') else X
y = y.values if hasattr(y, 'values') else y

def to_numpy_func(X):
    return X.values if hasattr(X, 'values') else X

preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(to_numpy_func, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

# Detect GPU availability
try:
    import torch
    USE_GPU = torch.cuda.is_available()
    if USE_GPU:
        print("GPU detected! Will use GPU acceleration for compatible models.")
    else:
        print("No GPU detected. Using CPU.")
except ImportError:
    USE_GPU = False
    print("PyTorch not installed. Using CPU.")

# ================== LOGISTIC REGRESSION TUNING ==================
print('\n=== Tuning Logistic Regression with Optuna ===')

def objective_logreg(trial):
    solver = trial.suggest_categorical('solver', ['saga', 'lbfgs'])
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2', 'elasticnet', None])
    C = trial.suggest_float('C', 0.001, 10.0, log=True)
    
    # Handle incompatible combinations
    if penalty == 'l1' and solver == 'lbfgs':
        raise optuna.TrialPruned()
    if penalty == 'elasticnet' and solver != 'saga':
        raise optuna.TrialPruned()
    if penalty is None and solver == 'saga':
        raise optuna.TrialPruned()
    
    params = {
        'solver': solver,
        'penalty': penalty,
        'C': C,
        'random_state': RANDOM_SEED,
        'max_iter': 10000
    }
    
    if penalty == 'elasticnet':
        params['l1_ratio'] = trial.suggest_float('l1_ratio', 0.1, 0.9)
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(**params))
    ])
    
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=1).mean()
    return score

study_logreg = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
study_logreg.optimize(objective_logreg, n_trials=args.n_trials, show_progress_bar=True)

print(f'Best LogReg params: {study_logreg.best_params}')
print(f'Best LogReg score: {study_logreg.best_value:.4f}')

# Save best model
best_logreg_params = study_logreg.best_params.copy()
best_logreg = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(**best_logreg_params, random_state=RANDOM_SEED, max_iter=10000))
])
best_logreg.fit(X, y)
joblib.dump(best_logreg, os.path.join(TUNE_DIR, 'logreg_best_subset.joblib'))

# Save results
results_df = study_logreg.trials_dataframe()
results_df.to_csv(os.path.join(TUNE_DIR, 'logreg_search_results.csv'), index=False)

# ================== LIGHTGBM TUNING ==================
print('\n=== Tuning LightGBM with Optuna ===')

def objective_lgb(trial):
    params = {
        'objective': 'binary',
        'random_state': RANDOM_SEED,
        'verbosity': -1,
        'force_col_wise': True,
        'n_estimators': trial.suggest_int('n_estimators', 400, 800),
        'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.06),
        'num_leaves': trial.suggest_int('num_leaves', 15, 40),
        'max_depth': trial.suggest_int('max_depth', 4, 7),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 35),
        'subsample': trial.suggest_float('subsample', 0.6, 0.75),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.75),
        'reg_alpha': trial.suggest_float('reg_alpha', 1.0, 2.5),
        'reg_lambda': trial.suggest_float('reg_lambda', 2.0, 3.5),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.01, 0.02),
        'device': 'gpu' if USE_GPU else 'cpu'
    }
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(**params))
    ])
    
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=1).mean()
    return score

study_lgb = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
study_lgb.optimize(objective_lgb, n_trials=30, show_progress_bar=True)

print(f'Best LGB params: {study_lgb.best_params}')
print(f'Best LGB score: {study_lgb.best_value:.4f}')

# Save best model
best_lgb_params = study_lgb.best_params.copy()
best_lgb_params.update({'objective': 'binary', 'random_state': RANDOM_SEED, 'verbosity': -1, 
                        'force_col_wise': True, 'device': 'gpu' if USE_GPU else 'cpu'})
best_lgb = Pipeline([
    ('pre', preprocessor),
    ('clf', lgb.LGBMClassifier(**best_lgb_params))
])
best_lgb.fit(X, y)
joblib.dump(best_lgb, os.path.join(TUNE_DIR, 'lgb_best_subset.joblib'))

results_df = study_lgb.trials_dataframe()
results_df.to_csv(os.path.join(TUNE_DIR, 'lgb_search_results.csv'), index=False)

# ================== XGBOOST TUNING ==================
print('\n=== Tuning XGBoost with Optuna ===')

def objective_xgb(trial):
    params = {
        'eval_metric': 'logloss',
        'verbosity': 0,
        'random_state': RANDOM_SEED,
        'n_estimators': trial.suggest_int('n_estimators', 300, 600),
        'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.06),
        'max_depth': trial.suggest_int('max_depth', 4, 7),
        'subsample': trial.suggest_float('subsample', 0.6, 0.75),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.75),
        'reg_alpha': trial.suggest_float('reg_alpha', 1.0, 2.5),
        'reg_lambda': trial.suggest_float('reg_lambda', 2.0, 3.5),
        'min_child_weight': trial.suggest_int('min_child_weight', 10, 16),
        'gamma': trial.suggest_float('gamma', 0.03, 0.1),
        'tree_method': 'gpu_hist' if USE_GPU else 'hist'
    }
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', xgb.XGBClassifier(**params))
    ])
    
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=1).mean()
    return score

study_xgb = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
study_xgb.optimize(objective_xgb, n_trials=30, show_progress_bar=True)

print(f'Best XGB params: {study_xgb.best_params}')
print(f'Best XGB score: {study_xgb.best_value:.4f}')

# Save best model
best_xgb_params = study_xgb.best_params.copy()
best_xgb_params.update({'eval_metric': 'logloss', 'verbosity': 0, 'random_state': RANDOM_SEED,
                        'tree_method': 'gpu_hist' if USE_GPU else 'hist'})
best_xgb = Pipeline([
    ('pre', preprocessor),
    ('clf', xgb.XGBClassifier(**best_xgb_params))
])
best_xgb.fit(X, y)
joblib.dump(best_xgb, os.path.join(TUNE_DIR, 'xgb_best_subset.joblib'))

results_df = study_xgb.trials_dataframe()
results_df.to_csv(os.path.join(TUNE_DIR, 'xgb_search_results.csv'), index=False)

# ================== RANDOMFOREST TUNING ==================
print('\n=== Tuning RandomForest with Optuna ===')

def objective_rf(trial):
    max_depth = trial.suggest_categorical('max_depth', [5, 6, 7, 8, 9, 10, 12, 15, None])
    max_features = trial.suggest_categorical('max_features', [0.5, 0.6, 0.7, 0.8, 0.9, 'sqrt', 'log2'])
    
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 600),
        'max_depth': max_depth,
        'min_samples_split': trial.suggest_int('min_samples_split', 10, 30),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 2, 8),
        'max_features': max_features,
        'bootstrap': True,
        'min_impurity_decrease': trial.suggest_float('min_impurity_decrease', 0.0, 0.01),
        'random_state': RANDOM_SEED,
        'n_jobs': -1
    }
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(**params))
    ])
    
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=1).mean()
    return score

study_rf = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
study_rf.optimize(objective_rf, n_trials=args.n_trials, show_progress_bar=True)

print(f'Best RF params: {study_rf.best_params}')
print(f'Best RF score: {study_rf.best_value:.4f}')

# Save best model
best_rf_params = study_rf.best_params.copy()
best_rf = Pipeline([
    ('pre', preprocessor),
    ('clf', RandomForestClassifier(**best_rf_params))
])
best_rf.fit(X, y)
joblib.dump(best_rf, os.path.join(TUNE_DIR, 'rf_best_subset.joblib'))

results_df = study_rf.trials_dataframe()
results_df.to_csv(os.path.join(TUNE_DIR, 'rf_search_results.csv'), index=False)

# ================== CATBOOST TUNING ==================
print('\n=== Tuning CatBoost with Optuna ===')

def objective_cat(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 400, 700),
        'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.06),
        'depth': trial.suggest_int('depth', 4, 7),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 2.0, 4.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.5),
        'random_strength': trial.suggest_float('random_strength', 0.5, 1.5),
        'verbose': 0,
        'random_state': RANDOM_SEED,
        'task_type': 'GPU' if USE_GPU else 'CPU'
    }
    
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(**params))
    ])
    
    score = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=1).mean()
    return score

study_cat = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
study_cat.optimize(objective_cat, n_trials=30, show_progress_bar=True)

print(f'Best CatBoost params: {study_cat.best_params}')
print(f'Best CatBoost score: {study_cat.best_value:.4f}')

# Save best model
best_cat_params = study_cat.best_params.copy()
best_cat = Pipeline([
    ('pre', preprocessor),
    ('clf', CatBoostClassifier(**best_cat_params))
])
best_cat.fit(X, y)
joblib.dump(best_cat, os.path.join(TUNE_DIR, 'cat_best_subset.joblib'))

results_df = study_cat.trials_dataframe()
results_df.to_csv(os.path.join(TUNE_DIR, 'cat_search_results.csv'), index=False)

print('\n=== Optuna Tuning Complete ===')
print('All best models saved to tuning/ directory')

