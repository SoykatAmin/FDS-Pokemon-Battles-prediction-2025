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
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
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

def to_numpy_func(X):
    return X.values if hasattr(X, 'values') else X

preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(to_numpy_func, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

# Logistic Regression Randomized Search space
print('Tuning Logistic Regression (subset)...')
logreg_pipeline = Pipeline([('pre', preprocessor), ('clf', LogisticRegression(random_state=RANDOM_SEED, max_iter=10000))])
logreg_param_dist = {
    'clf__solver': ['saga', 'lbfgs'],
    'clf__penalty': ['l1', 'l2', 'elasticnet', None],
    'clf__C': [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    'clf__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],  # Only used with elasticnet penalty
}
logreg_search = RandomizedSearchCV(logreg_pipeline, param_distributions=logreg_param_dist, n_iter=40, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2, error_score='raise')

try:
    logreg_search.fit(X, y)
    print('Best LogReg params:', logreg_search.best_params_)
    print('Best LogReg score:', logreg_search.best_score_)
    joblib.dump(logreg_search.best_estimator_, os.path.join(TUNE_DIR, 'logreg_best_subset.joblib'))
    pd.DataFrame(logreg_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'logreg_search_results.csv'))
except Exception as e:
    print(f'LogReg tuning failed: {e}')
    # Fallback to simpler parameter space
    logreg_param_dist_simple = {
        'clf__solver': ['saga'],
        'clf__penalty': ['l2'],
        'clf__C': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    }
    logreg_search = RandomizedSearchCV(logreg_pipeline, param_distributions=logreg_param_dist_simple, n_iter=20, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)
    logreg_search.fit(X, y)
    print('Best LogReg params (simplified):', logreg_search.best_params_)
    print('Best LogReg score:', logreg_search.best_score_)
    joblib.dump(logreg_search.best_estimator_, os.path.join(TUNE_DIR, 'logreg_best_subset.joblib'))
    pd.DataFrame(logreg_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'logreg_search_results.csv'))

# LightGBM Randomized Search space - refined ranges based on current best
lgb_pipeline = Pipeline([('pre', preprocessor), ('clf', lgb.LGBMClassifier(objective='binary', random_state=RANDOM_SEED, verbosity=-1, force_col_wise=True))])
lgb_param_dist = {
    'clf__n_estimators': [400, 500, 600, 700, 800],
    'clf__learning_rate': [0.03, 0.04, 0.05, 0.06],
    'clf__num_leaves': [15, 20, 25, 30, 40],
    'clf__max_depth': [4, 5, 6, 7],
    'clf__min_child_samples': [20, 25, 30, 35],
    'clf__subsample': [0.6, 0.65, 0.7, 0.75],
    'clf__colsample_bytree': [0.6, 0.65, 0.7, 0.75],
    'clf__reg_alpha': [1.0, 1.5, 2.0, 2.5],
    'clf__reg_lambda': [2.0, 2.5, 3.0, 3.5],
    'clf__min_split_gain': [0.01, 0.015, 0.02],
}

lgb_search = RandomizedSearchCV(lgb_pipeline, param_distributions=lgb_param_dist, n_iter=30, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning LightGBM (subset)...')
lgb_search.fit(X, y)
print('Best LGB params:', lgb_search.best_params_)
print('Best LGB score:', lgb_search.best_score_)
joblib.dump(lgb_search.best_estimator_, os.path.join(TUNE_DIR, 'lgb_best_subset.joblib'))
pd.DataFrame(lgb_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'lgb_search_results.csv'))

# XGBoost Randomized Search space - refined ranges
xgb_pipeline = Pipeline([('pre', preprocessor), ('clf', xgb.XGBClassifier(eval_metric='logloss', verbosity=0, random_state=RANDOM_SEED))])
xgb_param_dist = {
    'clf__n_estimators': [300, 400, 500, 600],
    'clf__learning_rate': [0.03, 0.04, 0.05, 0.06],
    'clf__max_depth': [4, 5, 6, 7],
    'clf__subsample': [0.6, 0.65, 0.7, 0.75],
    'clf__colsample_bytree': [0.6, 0.65, 0.7, 0.75],
    'clf__reg_alpha': [1.0, 1.5, 2.0, 2.5],
    'clf__reg_lambda': [2.0, 2.5, 3.0, 3.5],
    'clf__min_child_weight': [10, 12, 14, 16],
    'clf__gamma': [0.03, 0.05, 0.07, 0.1],
}

xgb_search = RandomizedSearchCV(xgb_pipeline, param_distributions=xgb_param_dist, n_iter=30, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning XGBoost (subset)...')
xgb_search.fit(X, y)
print('Best XGB params:', xgb_search.best_params_)
print('Best XGB score:', xgb_search.best_score_)
joblib.dump(xgb_search.best_estimator_, os.path.join(TUNE_DIR, 'xgb_best_subset.joblib'))
pd.DataFrame(xgb_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'xgb_search_results.csv'))

# RandomForest Randomized Search space - expanded ranges
rf_pipeline = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1))])
rf_param_dist = {
    'clf__n_estimators': [100, 200, 300, 400, 500, 600],
    'clf__max_depth': [5, 6, 7, 8, 9, 10, 12, 15, None],
    'clf__min_samples_split': [10, 15, 18, 20, 25, 30],
    'clf__min_samples_leaf': [2, 3, 4, 5, 6, 7, 8],
    'clf__max_features': [0.5, 0.6, 0.7, 0.8, 0.9, 'sqrt', 'log2'],
    'clf__bootstrap': [True],
    'clf__min_impurity_decrease': [0.0, 0.001, 0.01],
}
rf_search = RandomizedSearchCV(rf_pipeline, param_distributions=rf_param_dist, n_iter=40, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning RandomForest (subset)...')
rf_search.fit(X, y)
print('Best RF params:', rf_search.best_params_)
print('Best RF score:', rf_search.best_score_)
joblib.dump(rf_search.best_estimator_, os.path.join(TUNE_DIR, 'rf_best_subset.joblib'))
pd.DataFrame(rf_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'rf_search_results.csv'))

# CatBoost Randomized Search space
cat_pipeline = Pipeline([('pre', preprocessor), ('clf', CatBoostClassifier(verbose=0, random_state=RANDOM_SEED))])
cat_param_dist = {
    'clf__iterations': [400, 500, 600, 700],
    'clf__learning_rate': [0.03, 0.04, 0.05, 0.06],
    'clf__depth': [4, 5, 6, 7],
    'clf__l2_leaf_reg': [2.0, 2.5, 3.0, 3.5, 4.0],
    'clf__bagging_temperature': [0.0, 0.5, 1.0, 1.5],
    'clf__random_strength': [0.5, 1.0, 1.5],
}
cat_search = RandomizedSearchCV(cat_pipeline, param_distributions=cat_param_dist, n_iter=30, scoring='roc_auc', cv=cv, n_jobs=4, random_state=RANDOM_SEED, verbose=2)

print('Tuning CatBoost (subset)...')
cat_search.fit(X, y)
print('Best CatBoost params:', cat_search.best_params_)
print('Best CatBoost score:', cat_search.best_score_)
joblib.dump(cat_search.best_estimator_, os.path.join(TUNE_DIR, 'cat_best_subset.joblib'))
pd.DataFrame(cat_search.cv_results_).to_csv(os.path.join(TUNE_DIR, 'cat_search_results.csv'))

print('Tuning complete. Best models saved to tuning/')

