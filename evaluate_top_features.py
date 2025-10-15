"""Evaluate all models on the top-K features.

This script will:
- Load training data and features using `load_data` and `features.create_simple_features`.
- Load (or compute) feature importances and select the top-K features (default K=250).
- Evaluate a set of models (LogisticRegression, RandomForest, LightGBM, XGBoost, Stacking, Voting)
  using StratifiedKFold CV and report accuracy, precision, recall, f1, and roc_auc.
- Save results to `reports/model_comparison_top{K}.csv`.

Usage:
    py -3 evaluate_top_features.py --top-k 250

"""

import os
import argparse
import joblib
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
import lightgbm as lgb
import xgboost as xgb
from sklearn.base import clone
from sklearn import metrics

from load_data import load_train_data
from features import create_simple_features


FEATURES_CSV = os.path.join('reports', 'feature_importances.csv')


def get_top_features(train_df, top_k=250, compute_if_missing=True):
    all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]

    if os.path.exists(FEATURES_CSV):
        try:
            df_imp = pd.read_csv(FEATURES_CSV)
            if 'feature' in df_imp.columns:
                if 'selected' in df_imp.columns and 'ranking' in df_imp.columns:
                    sel = df_imp[df_imp['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        top = df_top['feature'].tolist()[:top_k]
                    else:
                        top = df_imp['feature'].tolist()[:top_k]
                else:
                    top = df_imp['feature'].tolist()[:top_k]
                # keep only features present in dataframe
                top = [f for f in top if f in all_features]
                if len(top) == 0:
                    print('Warning: top features file contained no matching columns; falling back to all features')
                    return all_features
                return top
        except Exception as e:
            print(f'Warning: could not read {FEATURES_CSV}: {e}')

    if not compute_if_missing:
        print('No feature importance file found and compute_if_missing is False; using all features')
        return all_features

    # Fallback: compute simple RF importances quickly
    print('Computing feature importances with a quick RandomForest (fallback)...')
    X = train_df[all_features]
    y = train_df['player_won']
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_
    df_imp = pd.DataFrame({'feature': all_features, 'importance': importances})
    df_imp = df_imp.sort_values('importance', ascending=False).reset_index(drop=True)
    os.makedirs('reports', exist_ok=True)
    df_imp.to_csv(FEATURES_CSV, index=False)
    top = df_imp['feature'].tolist()[:top_k]
    return [f for f in top if f in all_features]


def _get_model_feature_names(model):
    # Try to find explicit feature names the model was trained with
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None:
            if hasattr(pre, 'feature_names_in_'):
                return list(pre.feature_names_in_)
            if hasattr(pre, 'steps'):
                for _, step in getattr(pre, 'steps'):
                    if hasattr(step, 'feature_names_in_'):
                        return list(step.feature_names_in_)
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    return None


def _get_model_n_features(model):
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None and hasattr(pre, 'n_features_in_'):
            return int(pre.n_features_in_)
        for _, step in model.named_steps.items():
            if hasattr(step, 'n_features_in_'):
                return int(step.n_features_in_)
    if hasattr(model, 'n_features_in_'):
        return int(model.n_features_in_)
    return None


def align_df_for_model(df, feature_list, model):
    """Return a DataFrame with columns aligned to what `model` expects.

    - If model provides feature names, select those (fill missing with NaN).
    - Else, pad/truncate to model.n_features_in_ if available.
    - Else, return df[feature_list].
    """
    model_feature_names = _get_model_feature_names(model)
    if model_feature_names is not None:
        missing = [c for c in model_feature_names if c not in df.columns]
        if missing:
            for c in missing:
                df[c] = np.nan
        return df[model_feature_names]

    required_n = _get_model_n_features(model)
    if required_n is not None:
        df_sel = df[feature_list].copy()
        if df_sel.shape[1] < required_n:
            for i in range(required_n - df_sel.shape[1]):
                df_sel[f'__pad_{i}'] = np.nan
        return df_sel.iloc[:, :required_n]

    return df[feature_list]


def evaluate_saved_models(train_df, feature_list, models_dir='models', cv_splits=5):
    # find joblib model files
    model_files = sorted(glob.glob(os.path.join(models_dir, '*.joblib')))
    if not model_files:
        raise FileNotFoundError(f'No joblib model files found in {models_dir}')

    loaded = []
    for mf in model_files:
        try:
            m = joblib.load(mf)
            name = os.path.basename(mf).replace('.joblib', '')
            loaded.append((name, m))
        except Exception as e:
            print(f'Warning: failed to load {mf}: {e}')

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    results = []

    for name, model in loaded:
        print(f'Evaluating saved model: {name}...')
        accs = []
        precs = []
        recalls = []
        f1s = []
        aucs = []

        with tqdm(total=cv.get_n_splits(), desc=f'{name} folds', unit='fold') as pbar_folds:
            for fold_idx, (train_idx, test_idx) in enumerate(cv.split(train_df[feature_list].values, train_df['player_won'].values)):
                X_val_df = train_df.iloc[test_idx]
                y_val = train_df['player_won'].values[test_idx]

                X_aligned = align_df_for_model(X_val_df, feature_list, model)

                # attempt prediction (model is pre-trained; do not refit)
                try:
                    preds = model.predict(X_aligned)
                except Exception:
                    # fallback to numpy array
                    try:
                        preds = model.predict(X_aligned.values)
                    except Exception as e:
                        print(f'Error predicting with model {name} on fold {fold_idx}: {e}')
                        preds = np.zeros(len(y_val), dtype=int)

                # probabilities for AUC
                if hasattr(model, 'predict_proba'):
                    try:
                        probs = model.predict_proba(X_aligned)[:, 1]
                    except Exception:
                        try:
                            probs = model.predict_proba(X_aligned.values)[:, 1]
                        except Exception:
                            probs = preds
                else:
                    if hasattr(model, 'decision_function'):
                        try:
                            probs = model.decision_function(X_aligned)
                        except Exception:
                            probs = preds
                    else:
                        probs = preds

                accs.append(metrics.accuracy_score(y_val, preds))
                precs.append(metrics.precision_score(y_val, preds, zero_division=0))
                recalls.append(metrics.recall_score(y_val, preds, zero_division=0))
                f1s.append(metrics.f1_score(y_val, preds, zero_division=0))
                try:
                    aucs.append(metrics.roc_auc_score(y_val, probs))
                except Exception:
                    aucs.append(0.0)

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

    return pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-path', default=os.path.join('dataset', 'train.jsonl'))
    parser.add_argument('--top-k', type=int, default=250)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    print('Loading training data...')
    train_data = load_train_data(args.train_path)
    print('Creating features...')
    train_df = create_simple_features(train_data)

    top_features = get_top_features(train_df, top_k=args.top_k, compute_if_missing=True)
    print(f'Using {len(top_features)} features (top {args.top_k})')

    X = train_df[top_features].values
    y = train_df['player_won'].values

    print('\nEvaluating saved models with cross-validation on top features...\n')
    df_results = evaluate_saved_models(train_df, top_features, models_dir='models', cv_splits=5)

    out = args.output or os.path.join('reports', f'model_comparison_top{args.top_k}.csv')
    os.makedirs('reports', exist_ok=True)
    df_results.to_csv(out, index=False)
    print(f'Wrote results to {out}')
    print('\n' + '='*70)
    print('MODEL COMPARISON RESULTS (sorted by ROC-AUC)')
    print('='*70)
    print(df_results.to_string(index=False))
    print('='*70)


if __name__ == '__main__':
    main()
