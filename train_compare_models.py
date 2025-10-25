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
from catboost import CatBoostClassifier
from tqdm import tqdm
from sklearn.base import clone
from sklearn import metrics
import argparse
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Configure matplotlib to use non-interactive backend to avoid tkinter warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
REPORT_CSV = 'reports/model_comparison.csv'
MODEL_DIR = 'models'
os.makedirs('reports', exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
train_data = load_train_data(TRAIN_PATH)
parser = argparse.ArgumentParser(description='Train and compare models. Use --top-k N to train on top N features (requires reports/feature_importances.csv). Use 0 for all features (default).')
parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = all)')
parser.add_argument('--no-interactions', action='store_true', help='Disable interaction features')
args = parser.parse_args()

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)

# Add interaction features
if not args.no_interactions:
    train_df = add_interaction_features(train_df)
else:
    print('Skipping interaction features (--no-interactions flag set)')

# all available features in dataframe
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
FEATURE_IMPORTANCE_CSV = os.path.join('reports', 'feature_importances.csv')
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

X = train_df[features].values # Convert to numpy immediately
y = train_df['player_won'].values

# Preprocessing pipeline (NO to_numpy transformer needed - already numpy arrays)
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define models with TUNED hyperparameters from RandomizedSearchCV
models = {
    'logreg': Pipeline([
        ('pre', preprocessor),
        # TUNED (improved): Best CV ROC-AUC: 0.899416, params: {'penalty': 'l1', 'C': 0.11242100350620862, 'solver': 'saga'}
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1, penalty='l1', C=0.11242100350620862))
    ]),
    'rf': Pipeline([
        ('pre', preprocessor),
        # IMPROVED: Best CV score: 0.8787 (2nd tuning with entropy, balanced weights, deeper trees)
        ('clf', RandomForestClassifier(n_estimators=800, random_state=42, n_jobs=-1,
                                       max_depth=25, min_samples_split=12, min_samples_leaf=1,
                                       min_impurity_decrease=0.0005, max_features=0.3,
                                       criterion='entropy', class_weight='balanced_subsample',
                                       max_samples=0.8, ccp_alpha=0.0005, bootstrap=True))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor),
        # TUNED: Best CV score: 0.8914, params from lgb_search_results.csv rank 1
        ('clf', lgb.LGBMClassifier(n_estimators=800, learning_rate=0.04, min_child_samples=20,
                                   verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True,
                                   reg_alpha=2.5, reg_lambda=3.0, min_split_gain=0.015,
                                   subsample=0.65, colsample_bytree=0.6, num_leaves=15, max_depth=7))
    ])
}

# Add XGBoost - TUNED parameters (Best CV score: 0.8920)
models['xgb'] = Pipeline([
    ('pre', preprocessor),
    ('clf', xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, eval_metric='logloss',
                              verbosity=0, random_state=42, n_jobs=4,
                              reg_alpha=2.5, reg_lambda=3.0, subsample=0.65, colsample_bytree=0.7,
                              max_depth=6, min_child_weight=10, gamma=0.03))
])

# Add CatBoost - TUNED parameters (Best CV score: 0.8960 - BEST PERFORMER!)
models['catboost'] = Pipeline([
    ('pre', preprocessor),
    ('clf', CatBoostClassifier(iterations=500, learning_rate=0.04, depth=6,
                               random_state=42, verbose=0, thread_count=4,
                               l2_leaf_reg=2.5, bagging_temperature=0.5,
                               random_strength=0.5))
])

# Stacking ensemble - Using TUNED base learners
stack_estimators = [
    ('logreg', Pipeline([
        ('pre', preprocessor),
        # Updated to improved tuned params
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, penalty='l1', C=0.11242100350620862))
    ])),
    ('rf', Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=800, random_state=42, n_jobs=-1,
                                       max_depth=25, min_samples_split=12, min_samples_leaf=1,
                                       min_impurity_decrease=0.0005, max_features=0.3,
                                       criterion='entropy', class_weight='balanced_subsample',
                                       max_samples=0.8, ccp_alpha=0.0005, bootstrap=True))
    ])),
    ('lgb', Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(n_estimators=800, learning_rate=0.04, min_child_samples=20,
                                   verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True,
                                   reg_alpha=2.5, reg_lambda=3.0, min_split_gain=0.015,
                                   subsample=0.65, colsample_bytree=0.6, num_leaves=15, max_depth=7))
    ])),
    ('catboost', Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(iterations=500, learning_rate=0.04, depth=6,
                                   random_state=42, verbose=0, thread_count=4,
                                   l2_leaf_reg=2.5, bagging_temperature=0.5,
                                   random_strength=0.5))
    ]))
]

stack_clf = StackingClassifier(
    estimators=stack_estimators,
    final_estimator=LogisticRegression(random_state=42, C=0.1, penalty='l2', solver='saga', max_iter=10000),
    cv=3,
    n_jobs=4,
    passthrough=False
)
models['stacking'] = stack_clf

# Voting classifier - Using TUNED base learners
voting_estimators = [
    ('logreg', Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, penalty='l2', C=0.01))
    ])),
    ('rf', Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=800, random_state=42, n_jobs=-1,
                                       max_depth=25, min_samples_split=12, min_samples_leaf=1,
                                       min_impurity_decrease=0.0005, max_features=0.3,
                                       criterion='entropy', class_weight='balanced_subsample',
                                       max_samples=0.8, ccp_alpha=0.0005, bootstrap=True))
    ])),
    ('lgb', Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(n_estimators=800, learning_rate=0.04, min_child_samples=20,
                                   verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True,
                                   reg_alpha=2.5, reg_lambda=3.0, min_split_gain=0.015,
                                   subsample=0.65, colsample_bytree=0.6, num_leaves=15, max_depth=7))
    ])),
    ('catboost', Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(iterations=500, learning_rate=0.04, depth=6,
                                   random_state=42, verbose=0, thread_count=4,
                                   l2_leaf_reg=2.5, bagging_temperature=0.5,
                                   random_strength=0.5))
    ]))
]

voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft', n_jobs=4)
models['voting'] = voting_clf

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
results = []

print('\nEvaluating models with 5-fold cross-validation...\n')

# Run CV manually to show progress bars per model and per fold
per_fold_metrics = []
for name, mdl in models.items():
    print(f'Evaluating {name}...')
    accs = []
    precs = []
    recalls = []
    f1s = []
    aucs = []
    train_accs = []
    train_precs = []
    train_recalls = []
    train_f1s = []
    train_aucs = []
    with tqdm(total=cv.get_n_splits(), desc=f'{name} folds', unit='fold') as pbar_folds:
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            est = clone(mdl)
            X_tr, X_val = X[train_idx], X[test_idx]
            y_tr, y_val = y[train_idx], y[test_idx]
            clf = est
            if hasattr(est, 'named_steps') and 'clf' in getattr(est, 'named_steps'):
                clf = est.named_steps['clf']
            fit_kwargs = {}
            tq = None
            if isinstance(clf, lgb.LGBMClassifier):
                n_rounds = clf.get_params().get('n_estimators', None)
                if n_rounds:
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    def _lgb_tqdm_callback(env):
                        try:
                            tq.update(1)
                        except Exception:
                            pass
                    fit_kwargs['clf__callbacks'] = [_lgb_tqdm_callback]
            elif isinstance(clf, xgb.XGBClassifier):
                n_rounds = clf.get_params().get('n_estimators', None)
                if n_rounds:
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    class _XGBTqdm(xgb.callback.TrainingCallback):
                        def __init__(self, tq_):
                            self.tq = tq_
                        def after_iteration(self, model, epoch, evals_log=None):
                            try:
                                self.tq.update(1)
                            except Exception:
                                pass
                            return False
                    fit_kwargs['clf__callbacks'] = [ _XGBTqdm(tq) ]
            # Fit the estimator. For boosting models we try to enable early stopping
            # by fitting the preprocessor separately and calling the underlying
            # classifier.fit with eval_set and early_stopping_rounds. If that fails
            # we gracefully fall back to fitting the Pipeline as before.
            est_used = None
            if isinstance(clf, (lgb.LGBMClassifier, xgb.XGBClassifier)) and hasattr(est, 'named_steps'):
                # prepare preprocessor and transformed datasets
                pre = est.named_steps.get('pre', None)
                try:
                    pre_fitted = clone(pre)
                    pre_fitted.fit(X_tr)
                    X_tr_t = pre_fitted.transform(X_tr)
                    X_val_t = pre_fitted.transform(X_val)
                except Exception:
                    # if anything goes wrong, fallback to using raw arrays
                    pre_fitted = pre
                    X_tr_t = X_tr
                    X_val_t = X_val

                clf_orig = est.named_steps.get('clf', clf)
                clf_fitted = clone(clf_orig)

                # extract callbacks passed via pipeline-style kwargs
                callbacks = fit_kwargs.pop('clf__callbacks', None)
                early_rounds = 50
                try:
                    # Try direct classifier.fit with eval_set and early stopping
                    if isinstance(clf_fitted, lgb.LGBMClassifier):
                        if callbacks:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, callbacks=callbacks)
                        else:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds)
                    else:  # xgb.XGBClassifier
                        if callbacks:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, callbacks=callbacks, verbose=False)
                        else:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, verbose=False)

                    # rebuild a fitted pipeline so downstream code can call predict/predict_proba
                    est_used = Pipeline([('pre', pre_fitted), ('clf', clf_fitted)])
                except TypeError as e:
                    # classifier wrapper didn't accept some args — fall back to pipeline.fit with or without callbacks
                    if callbacks:
                        fit_kwargs['clf__callbacks'] = callbacks
                    try:
                        est.fit(X_tr, y_tr, **fit_kwargs)
                        est_used = est
                    except TypeError as e2:
                        msg = str(e2)
                        if 'callbacks' in msg or 'callback' in msg:
                            fit_kwargs.pop('clf__callbacks', None)
                            try:
                                est.fit(X_tr, y_tr, **fit_kwargs)
                                est_used = est
                            except Exception:
                                est.fit(X_tr, y_tr)
                                est_used = est
                        else:
                            raise
                except Exception:
                    # any other error — fallback to pipeline.fit
                    try:
                        est.fit(X_tr, y_tr)
                        est_used = est
                    except Exception:
                        raise
            else:
                # Non-boosting estimators: fit the pipeline as usual, handling callbacks fallback
                try:
                    est.fit(X_tr, y_tr, **fit_kwargs)
                    est_used = est
                except TypeError as e:
                    msg = str(e)
                    if 'callbacks' in msg or 'callback' in msg:
                        fit_kwargs.pop('clf__callbacks', None)
                        try:
                            est.fit(X_tr, y_tr, **fit_kwargs)
                            est_used = est
                        except Exception:
                            est.fit(X_tr, y_tr)
                            est_used = est
                    else:
                        raise
            if tq is not None:
                try:
                    tq.close()
                except Exception:
                    pass
            # Use the estimator that was actually fitted (might be a rebuilt pipeline for boosters)
            est_for_preds = est_used if est_used is not None else est
            # Validation predictions and metrics
            if hasattr(est_for_preds, 'predict_proba'):
                y_pred = est_for_preds.predict(X_val)
                try:
                    y_prob = est_for_preds.predict_proba(X_val)[:, 1]
                except Exception:
                    if hasattr(est_for_preds, 'decision_function'):
                        y_prob = est_for_preds.decision_function(X_val)
                    else:
                        y_prob = y_pred
            else:
                y_pred = est_for_preds.predict(X_val)
                if hasattr(est_for_preds, 'decision_function'):
                    y_prob = est_for_preds.decision_function(X_val)
                else:
                    y_prob = y_pred
            accs.append(metrics.accuracy_score(y_val, y_pred))
            precs.append(metrics.precision_score(y_val, y_pred, zero_division=0))
            recalls.append(metrics.recall_score(y_val, y_pred, zero_division=0))
            f1s.append(metrics.f1_score(y_val, y_pred, zero_division=0))
            try:
                aucs.append(metrics.roc_auc_score(y_val, y_prob))
            except Exception:
                aucs.append(0.0)
            # Training predictions and metrics
            y_pred_train = est_for_preds.predict(X_tr)
            try:
                y_prob_train = est_for_preds.predict_proba(X_tr)[:, 1]
            except Exception:
                if hasattr(est_for_preds, 'decision_function'):
                    y_prob_train = est_for_preds.decision_function(X_tr)
                else:
                    y_prob_train = y_pred_train
            train_accs.append(metrics.accuracy_score(y_tr, y_pred_train))
            train_precs.append(metrics.precision_score(y_tr, y_pred_train, zero_division=0))
            train_recalls.append(metrics.recall_score(y_tr, y_pred_train, zero_division=0))
            train_f1s.append(metrics.f1_score(y_tr, y_pred_train, zero_division=0))
            try:
                train_aucs.append(metrics.roc_auc_score(y_tr, y_prob_train))
            except Exception:
                train_aucs.append(0.0)
            # Save per-fold metrics for later analysis/plotting
            per_fold_metrics.append({
                'model': name,
                'fold': fold_idx,
                'train_accuracy': train_accs[-1],
                'train_precision': train_precs[-1],
                'train_recall': train_recalls[-1],
                'train_f1': train_f1s[-1],
                'train_roc_auc': train_aucs[-1],
                'val_accuracy': accs[-1],
                'val_precision': precs[-1],
                'val_recall': recalls[-1],
                'val_f1': f1s[-1],
                'val_roc_auc': aucs[-1]
            })
            pbar_folds.update(1)
    row = {
        'model': name,
        'accuracy_mean': np.mean(accs),
        'accuracy_std': np.std(accs),
        'precision_mean': np.mean(precs),
        'recall_mean': np.mean(recalls),
        'f1_mean': np.mean(f1s),
        'roc_auc_mean': np.mean(aucs)
    }
    results.append(row)
    print(f'✓ {name} done (AUC: {row["roc_auc_mean"]:.4f})')

# Save report
df_report = pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)
df_report.to_csv(REPORT_CSV, index=False)


print('\n' + '='*70)
print('MODEL COMPARISON RESULTS (sorted by ROC-AUC)')
print('='*70)
print(df_report.to_string(index=False))
print('='*70)

# Save per-fold metrics for learning curve analysis
per_fold_metrics_df = pd.DataFrame(per_fold_metrics)
per_fold_metrics_df.to_csv('reports/learning_curves.csv', index=False)
print('\nSaved per-fold training/validation metrics to reports/learning_curves.csv')

def plot_learning_curves(csv_path='reports/learning_curves.csv', out_dir='reports'):
    df = pd.read_csv(csv_path)
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    models = df['model'].unique()
    for model in models:
        df_model = df[df['model'] == model]
        folds = df_model['fold'].values
        for metric in metrics:
            plt.figure(figsize=(7, 5))
            plt.plot(folds, df_model[f'train_{metric}'], marker='o', label=f'Train {metric}')
            plt.plot(folds, df_model[f'val_{metric}'], marker='o', label=f'Val {metric}')
            plt.title(f'{model} - {metric.capitalize()} per Fold')
            plt.xlabel('Fold')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            out_path = os.path.join(out_dir, f'{model}_learning_curve_{metric}.png')
            plt.savefig(out_path)
            plt.close()
            print(f'Saved plot: {out_path}')

print('\nGenerating learning curve plots...')
plot_learning_curves()

# Train all models on full dataset and save them
print(f"\nTraining all models on full dataset and saving...")
trained_models = {}

for name, mdl in models.items():
    print(f"Training {name} on full dataset...")
    mdl_clone = clone(mdl)
    mdl_clone.fit(X, y)
    trained_models[name] = mdl_clone
    
    # Save each model
    model_path = os.path.join(MODEL_DIR, f'{name}.joblib')
    print(f"Saving {name} to {model_path}...")
    joblib.dump(mdl_clone, model_path)
    print(f'✓ {name} saved successfully!')

# Identify and save the best model separately with _best suffix
best_name = df_report.iloc[0]['model']
best_auc = df_report.iloc[0]['roc_auc_mean']

print(f"\n✓ Best model: {best_name} (AUC: {best_auc:.4f})")
best_model_path = os.path.join(MODEL_DIR, f'{best_name}_best.joblib')
print(f"Saving best model to {best_model_path}...")
joblib.dump(trained_models[best_name], best_model_path)
print('✓ Best model saved successfully!')

print('\nDone! You can now run make_submission_best.py to generate predictions.')
