import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
# Use a top-level importable function for FunctionTransformer
from sklearn.preprocessing import FunctionTransformer
from preprocessing_utils import to_numpy

# Top-level function for FunctionTransformer (picklable)
def to_numpy(X):
    return X.values if hasattr(X, 'values') else X
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
import lightgbm as lgb
import xgboost as xgb

from load_data import load_train_data
from features import create_simple_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
REPORT_CSV = 'reports/model_comparison.csv'
MODEL_DIR = 'models'

os.makedirs('reports', exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data (use smaller subset for faster runs during development if desired)
train_data = load_train_data(TRAIN_PATH)

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)

features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X = train_df[features]
y = train_df['player_won']

# Use numpy arrays for X/y to avoid LightGBM warnings about mismatched feature names
X = X.values if hasattr(X, 'values') else X
y = y.values if hasattr(y, 'values') else y

# Preprocessing pipeline: ensure conversion to numpy first to avoid LightGBM feature-name issues
preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(to_numpy, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define models
models = {
    'logreg': Pipeline([('pre', preprocessor), ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1))]),
    'rf': Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]),
    # add verbosity=-1 to suppress LightGBM native logs and set a safe min_child_samples
    'lgb': Pipeline([('pre', preprocessor), ('clf', lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, min_child_samples=10, verbosity=-1, random_state=42, n_jobs=-1))])
}

# Add XGBoost (wrapped in sklearn API via xgb.XGBClassifier)
# remove deprecated `use_label_encoder` (it's ignored in modern xgboost) and set verbosity=0 to suppress per-iteration logs
models['xgb'] = Pipeline([('pre', preprocessor), ('clf', xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, eval_metric='logloss', verbosity=0, random_state=42, n_jobs=4))])

# Ensemble models
# Stacking: base estimators are pipelines (preprocessor + classifier); meta estimator is a simple logistic regression

# Increase max_iter for all logistic regression models in stacking
stack_estimators = [
    ('logreg', Pipeline([('pre', preprocessor), ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000))])),
    ('rf', Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])),
    ('lgb', Pipeline([('pre', preprocessor), ('clf', lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples=10, verbosity=-1, random_state=42, n_jobs=-1))]))
]
stack_clf = StackingClassifier(estimators=stack_estimators, final_estimator=LogisticRegression(random_state=42, max_iter=10000), cv=3, n_jobs=4, passthrough=False)
models['stacking'] = stack_clf

# Voting classifier (soft voting) combining the same pipelines

# Increase max_iter for all logistic regression models in voting
voting_estimators = [
    ('logreg', Pipeline([('pre', preprocessor), ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000))])),
    ('rf', Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])),
    ('lgb', Pipeline([('pre', preprocessor), ('clf', lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples=10, verbosity=-1, random_state=42, n_jobs=-1))]))
]
voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft', n_jobs=4)
models['voting'] = voting_clf

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

results = []
for name, mdl in models.items():
    print(f'Evaluating {name}...')
    # Run CV sequentially (n_jobs=1) to avoid worker crashes caused by nested parallelism
    scores = cross_validate(mdl, X, y, cv=cv, scoring=scoring, n_jobs=1, return_train_score=False)
    row = {
        'model': name,
        'accuracy_mean': np.mean(scores['test_accuracy']),
        'accuracy_std': np.std(scores['test_accuracy']),
        'precision_mean': np.mean(scores['test_precision']),
        'recall_mean': np.mean(scores['test_recall']),
        'f1_mean': np.mean(scores['test_f1']),
        'roc_auc_mean': np.mean(scores['test_roc_auc'])
    }
    results.append(row)

# Save report
df_report = pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)
df_report.to_csv(REPORT_CSV, index=False)
print('\nModel comparison:')
print(df_report)

# Fit best model on full training data and save
best_name = df_report.iloc[0]['model']
best_model = models[best_name]
print(f"Training best model ({best_name}) on full data and saving to disk...")
best_model.fit(X, y)
joblib.dump(best_model, os.path.join(MODEL_DIR, f'{best_name}_best.joblib'))
print('Saved model artifact.')
