import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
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

# Load data
train_data = load_train_data(TRAIN_PATH)

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)
features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X = train_df[features].values  # Convert to numpy immediately
y = train_df['player_won'].values

# Preprocessing pipeline (NO to_numpy transformer needed - already numpy arrays)
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define models
models = {
    'logreg': Pipeline([
        ('pre', preprocessor), 
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1))
    ]),
    'rf': Pipeline([
        ('pre', preprocessor), 
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor), 
        ('clf', lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, min_child_samples=10, 
                                    verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True))
    ])
}

# Add XGBoost
models['xgb'] = Pipeline([
    ('pre', preprocessor), 
    ('clf', xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, eval_metric='logloss', 
                              verbosity=0, random_state=42, n_jobs=4))
])

# Stacking ensemble
stack_estimators = [
    ('logreg', Pipeline([
        ('pre', preprocessor), 
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000))
    ])),
    ('rf', Pipeline([
        ('pre', preprocessor), 
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ])),
    ('lgb', Pipeline([
        ('pre', preprocessor), 
        ('clf', lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples=10, 
                                    verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True))
    ]))
]

stack_clf = StackingClassifier(
    estimators=stack_estimators, 
    final_estimator=LogisticRegression(random_state=42, max_iter=10000), 
    cv=3, 
    n_jobs=4, 
    passthrough=False
)
models['stacking'] = stack_clf

# Voting classifier
voting_estimators = [
    ('logreg', Pipeline([
        ('pre', preprocessor), 
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000))
    ])),
    ('rf', Pipeline([
        ('pre', preprocessor), 
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ])),
    ('lgb', Pipeline([
        ('pre', preprocessor), 
        ('clf', lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples=10, 
                                    verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True))
    ]))
]

voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft', n_jobs=4)
models['voting'] = voting_clf

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
results = []

print('\nEvaluating models with 5-fold cross-validation...\n')
for name, mdl in models.items():
    print(f'Evaluating {name}...', end=' ', flush=True)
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
    print(f'✓ (AUC: {row["roc_auc_mean"]:.4f})')

# Save report
df_report = pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)
df_report.to_csv(REPORT_CSV, index=False)
print('\n' + '='*70)
print('MODEL COMPARISON RESULTS (sorted by ROC-AUC)')
print('='*70)
print(df_report.to_string(index=False))
print('='*70)

# Fit best model on full training data and save
best_name = df_report.iloc[0]['model']
best_model = models[best_name]
best_auc = df_report.iloc[0]['roc_auc_mean']

print(f"\n✓ Best model: {best_name} (AUC: {best_auc:.4f})")
print(f"Training {best_name} on full dataset...")
best_model.fit(X, y)

model_path = os.path.join(MODEL_DIR, f'{best_name}_best.joblib')
print(f"Saving model to {model_path}...")
joblib.dump(best_model, model_path)
print('✓ Model saved successfully!')
print('\nDone! You can now run make_submission_best.py to generate predictions.')
