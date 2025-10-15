import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb
from load_data import load_train_data
from features import create_simple_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
TUNE_DIR = 'tuning'
os.makedirs(TUNE_DIR, exist_ok=True)

# Load and featurize (use subset for quick tuning)
print('Loading data...')
train_data = load_train_data(TRAIN_PATH)
print('Creating features...')
train_df = create_simple_features(train_data)
features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X_full = train_df[features]
y_full = train_df['player_won']

# Use a random subset to speed up tuning
RANDOM_SEED = 42
SUBSET_N = 2000
if len(X_full) > SUBSET_N:
    np.random.seed(RANDOM_SEED)
    idx = np.random.choice(len(X_full), size=SUBSET_N, replace=False)
    X = X_full.iloc[idx].copy()
    y = y_full.iloc[idx].copy()
else:
    X = X_full.copy()
    y = y_full.copy()

# convert to numpy arrays to avoid LightGBM warnings about feature names
X = X.values if hasattr(X, 'values') else X
y = y.values if hasattr(y, 'values') else y

preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(lambda X: X.values if hasattr(X, 'values') else X, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

# LightGBM Randomized Search space
lgb_pipeline = Pipeline([('pre', preprocessor), ('clf', lgb.LGBMClassifier(objective='binary', random_state=RANDOM_SEED, min_child_samples=10, verbosity=-1))])
lgb_param_dist = {
    'clf__n_estimators': [100, 300, 500, 800],
    'clf__learning_rate': [0.01, 0.03, 0.05, 0.1],
    'clf__num_leaves': [31, 50, 100, 200],
    'clf__max_depth': [-1, 3, 6, 10],
    'clf__min_child_samples': [5, 10, 20, 50],
    'clf__subsample': [0.6, 0.8, 1.0],
}

lgb_search = RandomizedSearchCV(lgb_pipeline, param_distributions=lgb_param_dist, n_iter=20, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning LightGBM (subset)...')
lgb_search.fit(X, y)
print('Best LGB params:', lgb_search.best_params_)
joblib.dump(lgb_search.best_estimator_, os.path.join(TUNE_DIR, 'lgb_best_subset.joblib'))
pd.DataFrame([lgb_search.cv_results_]).to_csv(os.path.join(TUNE_DIR, 'lgb_search_results.csv'))

# XGBoost Randomized Search space
xgb_pipeline = Pipeline([('pre', preprocessor), ('clf', xgb.XGBClassifier(eval_metric='logloss', verbosity=0, random_state=RANDOM_SEED))])
xgb_param_dist = {
    'clf__n_estimators': [100, 200, 300, 500],
    'clf__learning_rate': [0.01, 0.03, 0.05, 0.1],
    'clf__max_depth': [3, 6, 10, 15],
    'clf__subsample': [0.6, 0.8, 1.0],
    'clf__colsample_bytree': [0.6, 0.8, 1.0],
}

xgb_search = RandomizedSearchCV(xgb_pipeline, param_distributions=xgb_param_dist, n_iter=20, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning XGBoost (subset)...')
xgb_search.fit(X, y)
print('Best XGB params:', xgb_search.best_params_)
joblib.dump(xgb_search.best_estimator_, os.path.join(TUNE_DIR, 'xgb_best_subset.joblib'))
pd.DataFrame([xgb_search.cv_results_]).to_csv(os.path.join(TUNE_DIR, 'xgb_search_results.csv'))

# RandomForest quick grid
rf_pipeline = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1))])
rf_param_dist = {
    'clf__n_estimators': [100, 200, 400],
    'clf__max_depth': [None, 10, 20],
    'clf__min_samples_split': [2, 5, 10]
}
rf_search = RandomizedSearchCV(rf_pipeline, param_distributions=rf_param_dist, n_iter=10, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning RandomForest (subset)...')
rf_search.fit(X, y)
print('Best RF params:', rf_search.best_params_)
joblib.dump(rf_search.best_estimator_, os.path.join(TUNE_DIR, 'rf_best_subset.joblib'))
pd.DataFrame([rf_search.cv_results_]).to_csv(os.path.join(TUNE_DIR, 'rf_search_results.csv'))

print('Tuning complete. Best models saved to tuning/')
