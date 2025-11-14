"""
Model Evaluation module.

Handles cross-validation, metric calculation, and plotting.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn import metrics
from tqdm import tqdm
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from config import REPORT_CSV, LEARNING_CURVES_CSV, REPORTS_DIR

def _fit_with_early_stopping(est, X_tr, y_tr, X_val, y_val, fit_kwargs):
    """
    Internal helper to fit boosting models with early stopping.
    Handles pipelines correctly.
    """
    
    # Identify the classifier step
    clf_step_name = 'clf' # Default
    if 'stack' in est.named_steps:
        clf = est.named_steps['stack']
        # Early stopping on StackingClassifier's final_estimator is complex
        # Fallback to standard fit
        print("Note: Early stopping on StackingClassifier not supported, using standard fit.")
        return est.fit(X_tr, y_tr, **fit_kwargs)
    elif 'vote' in est.named_steps:
        # VotingClassifier doesn't support early stopping directly
        print("Note: Early stopping on VotingClassifier not supported, using standard fit.")
        return est.fit(X_tr, y_tr, **fit_kwargs)
    elif 'clf' not in est.named_steps:
        # Check if 'est' *is* the classifier (e.g., VotingClassifier)
        if hasattr(est, 'estimators'): 
             print("Note: Early stopping on VotingClassifier not supported, using standard fit.")
             return est.fit(X_tr, y_tr, **fit_kwargs)
        else:
             raise ValueError("Could not find a 'clf' step in the pipeline.")
    
    clf = est.named_steps[clf_step_name]
    pre = est.named_steps.get('pre')
    
    try:
        # Pre-transform data
        pre_fitted = clone(pre).fit(X_tr, y_tr)
        X_tr_t = pre_fitted.transform(X_tr)
        X_val_t = pre_fitted.transform(X_val)
        
        clf_fitted = clone(clf)
        
        # Extract callbacks and set early stopping
        callbacks = fit_kwargs.pop(f'{clf_step_name}__callbacks', None)
        early_rounds = 50
        
        fit_params = {}
        if callbacks:
            fit_params['callbacks'] = callbacks

        if isinstance(clf_fitted, lgb.LGBMClassifier):
            fit_params['eval_set'] = [(X_val_t, y_val)]
            fit_params['early_stopping_rounds'] = early_rounds
            clf_fitted.fit(X_tr_t, y_tr, **fit_params)
        elif isinstance(clf_fitted, xgb.XGBClassifier):
            fit_params['eval_set'] = [(X_val_t, y_val)]
            fit_params['early_stopping_rounds'] = early_rounds
            fit_params['verbose'] = False
            clf_fitted.fit(X_tr_t, y_tr, **fit_params)
        elif isinstance(clf_fitted, CatBoostClassifier):
            fit_params['eval_set'] = [(X_val_t, y_val)]
            fit_params['early_stopping_rounds'] = early_rounds
            fit_params['verbose'] = 0
            clf_fitted.fit(X_tr_t, y_tr, **fit_params)
        else:
            # Not a model that supports this, fallback
            return est.fit(X_tr, y_tr, **fit_kwargs)

        # Rebuild a fitted pipeline
        return Pipeline([('pre', pre_fitted), (clf_step_name, clf_fitted)])
        
    except Exception as e:
        # Fallback to standard pipeline fit
        print(f"Warning: Early stopping failed, falling back to standard fit: {e}")
        try:
            return est.fit(X_tr, y_tr, **fit_kwargs)
        except TypeError: # Handle callback errors on fallback
            fit_kwargs.pop(f'{clf_step_name}__callbacks', None)
            return est.fit(X_tr, y_tr, **fit_kwargs)

def _get_preds_and_probs(est, X):
    """Helper to get predictions and probabilities/scores."""
    y_pred = est.predict(X)
    y_prob = None
    try:
        y_prob = est.predict_proba(X)[:, 1]
    except Exception:
        try:
            y_prob = est.decision_function(X)
            # Scale decision function to [0, 1] for SVM-like
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-6)
        except Exception:
            y_prob = y_pred # Fallback
    return y_pred, y_prob

def _calculate_metrics(y_true, y_pred, y_prob):
    """Helper to calculate a standard set of metrics."""
    try:
        auc = metrics.roc_auc_score(y_true, y_prob)
    except Exception as e:
        # print(f"Warning: Could not calculate AUC: {e}")
        auc = 0.0
        
    return {
        'accuracy': metrics.accuracy_score(y_true, y_pred),
        'precision': metrics.precision_score(y_true, y_pred, zero_division=0),
        'recall': metrics.recall_score(y_true, y_pred, zero_division=0),
        'f1': metrics.f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': auc
    }

def evaluate_models(models, X, y, n_splits=5):
    """
    Performs cross-validation for all models and saves reports.
    
    Args:
        models (dict): Dictionary of model pipelines.
        X (pd.DataFrame): Feature matrix.
        y (np.ndarray): Target vector.
        n_splits (int): Number of CV folds.

    Returns:
        pd.DataFrame: A dataframe with aggregated CV results.
    """
    # Convert to numpy for indexing if it's pandas
    if isinstance(X, pd.DataFrame):
        X_np = X.values
    else:
        X_np = X
        
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = []
    per_fold_metrics = []

    print(f'\nEvaluating {len(models)} models with {n_splits}-fold cross-validation...\n')

    for name, mdl in models.items():
        print(f'Evaluating {name}...')
        fold_metrics_list = []
        
        with tqdm(total=cv.get_n_splits(), desc=f'{name} folds', unit='fold') as pbar_folds:
            for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_np, y)):
                est = clone(mdl)
                
                # Use .iloc for pandas DataFrame, array indexing for numpy
                if isinstance(X, pd.DataFrame):
                    X_tr, X_val = X.iloc[train_idx], X.iloc[test_idx]
                else:
                    X_tr, X_val = X_np[train_idx], X_np[test_idx]
                    
                y_tr, y_val = y[train_idx], y[test_idx]
                
                fit_kwargs = {}
                tq = None

                # --- Identify the classifier for callbacks ---
                clf = None
                clf_step_name = 'clf'
                if hasattr(est, 'named_steps') and 'clf' in est.named_steps:
                    clf = est.named_steps['clf']
                elif isinstance(est, (lgb.LGBMClassifier, xgb.XGBClassifier, CatBoostClassifier)):
                    clf = est # Model is not in a pipeline
                
                # --- Setup TQDM for boosting iters ---
                if isinstance(clf, lgb.LGBMClassifier):
                    n_rounds = clf.get_params().get('n_estimators', 100)
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    def _lgb_tqdm_callback(env):
                        try: tq.update(1)
                        except Exception: pass
                    fit_kwargs[f'{clf_step_name}__callbacks'] = [_lgb_tqdm_callback]
                
                elif isinstance(clf, xgb.XGBClassifier):
                    n_rounds = clf.get_params().get('n_estimators', 100)
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    class _XGBTqdm(xgb.callback.TrainingCallback):
                        def __init__(self, tq_): self.tq = tq_
                        def after_iteration(self, model, epoch, evals_log=None):
                            try: self.tq.update(1)
                            except Exception: pass
                            return False
                    fit_kwargs[f'{clf_step_name}__callbacks'] = [_XGBTqdm(tq)]
                
                # --- Fit Model ---
                if isinstance(clf, (lgb.LGBMClassifier, xgb.XGBClassifier, CatBoostClassifier)) and hasattr(est, 'named_steps'):
                    est_fitted = _fit_with_early_stopping(est, X_tr, y_tr, X_val, y_val, fit_kwargs)
                else:
                    try:
                        est_fitted = est.fit(X_tr, y_tr, **fit_kwargs)
                    except TypeError:
                        fit_kwargs.pop(f'{clf_step_name}__callbacks', None)
                        est_fitted = est.fit(X_tr, y_tr, **fit_kwargs)
                
                if tq is not None:
                    try: tq.close()
                    except Exception: pass

                # --- Calculate Metrics ---
                y_pred_val, y_prob_val = _get_preds_and_probs(est_fitted, X_val)
                val_metrics = _calculate_metrics(y_val, y_pred_val, y_prob_val)
                
                y_pred_train, y_prob_train = _get_preds_and_probs(est_fitted, X_tr)
                train_metrics = _calculate_metrics(y_tr, y_pred_train, y_prob_train)
                
                # Store metrics for this fold
                fold_results = {f'train_{k}': v for k, v in train_metrics.items()}
                fold_results.update({f'val_{k}': v for k, v in val_metrics.items()})
                fold_results['model'] = name
                fold_results['fold'] = fold_idx
                per_fold_metrics.append(fold_results)
                fold_metrics_list.append(val_metrics)
                
                pbar_folds.update(1)

        # Aggregate results for this model
        df_model_folds = pd.DataFrame(fold_metrics_list)
        row = {
            'model': name,
            'accuracy_mean': df_model_folds['accuracy'].mean(),
            'accuracy_std': df_model_folds['accuracy'].std(),
            'precision_mean': df_model_folds['precision'].mean(),
            'recall_mean': df_model_folds['recall'].mean(),
            'f1_mean': df_model_folds['f1'].mean(),
            'roc_auc_mean': df_model_folds['roc_auc'].mean(),
            'roc_auc_std': df_model_folds['roc_auc'].std(),
        }
        results.append(row)
        print(f'✓ {name} done (Accuracy: {row["accuracy_mean"]:.4f} ± {row["accuracy_std"]:.4f})')

    # Save reports
    df_report = pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)
    df_report.to_csv(REPORT_CSV, index=False)
    
    per_fold_metrics_df = pd.DataFrame(per_fold_metrics)
    per_fold_metrics_df.to_csv(LEARNING_CURVES_CSV, index=False)
    print(f'\nSaved CV results to {REPORT_CSV}')
    print(f'Saved per-fold metrics to {LEARNING_CURVES_CSV}')
    
    return df_report

def plot_learning_curves(csv_path=LEARNING_CURVES_CSV, out_dir=REPORTS_DIR):
    """
    Plots training and validation metrics per fold for each model.
    
    Args:
        csv_path (str): Path to the per-fold metrics CSV.
        out_dir (str): Directory to save plots.
    """
    if not os.path.exists(csv_path):
        print(f"Warning: Cannot plot learning curves, file not found: {csv_path}")
        return
        
    try:
        df = pd.read_csv(csv_path)
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        models = df['model'].unique()
        
        print(f'\nGenerating learning curve plots for {len(models)} models...')
        for model in models:
            df_model = df[df['model'] == model]
            folds = df_model['fold'].values
            for metric in metrics:
                if f'train_{metric}' not in df_model.columns or f'val_{metric}' not in df_model.columns:
                    continue
                    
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
        print(f"Saved all learning curve plots to {out_dir}")
    except Exception as e:
        print(f"Error plotting learning curves: {e}")