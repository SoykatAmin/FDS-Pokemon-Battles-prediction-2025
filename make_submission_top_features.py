"""Generate a submission using the TOP-K features and a saved model.

Usage examples:
    py -3 make_submission_top_features.py --model-path models/logreg_best.joblib
    py -3 make_submission_top_features.py --top-k 250

If --model-path is not provided the script will pick the first `*_best.joblib` file
in the `models/` directory.
"""

import os
import glob
import argparse
import joblib
import numpy as np
import pandas as pd
from load_data import load_test_data
from features import create_simple_features, add_interaction_features

FEATURES_CSV = os.path.join('reports', 'feature_importances.csv')
DEFAULT_TOP_K = 300
MODEL_DIR = 'models'
TEST_PATH = os.path.join('dataset', 'test.jsonl')


def load_top_features(top_k=DEFAULT_TOP_K):
    if os.path.exists(FEATURES_CSV):
        try:
            df = pd.read_csv(FEATURES_CSV)
            if 'feature' in df.columns:
                # Handle different feature importance formats
                if 'selected' in df.columns and 'ranking' in df.columns:
                    sel = df[df['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        if top_k == 0:
                            return [f for f in df_top['feature'].tolist()]
                        return [f for f in df_top['feature'].tolist()[:top_k]]
                elif 'importance' in df.columns:
                    df_top = df.sort_values('importance', ascending=False)
                    if top_k == 0:
                        return [f for f in df_top['feature'].tolist()]
                    return [f for f in df_top['feature'].tolist()[:top_k]]
                # Fallback for other formats
                if top_k == 0:
                    return [f for f in df['feature'].tolist()]
                return [f for f in df['feature'].tolist()[:top_k]]
        except Exception as e:
            print(f'Warning: could not read {FEATURES_CSV}: {e}')
    print(f'No feature importances found at {FEATURES_CSV}; will use all features from test dataset')
    return None


def _get_model_feature_names(model):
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
    # Ensure df contains the chosen feature_list
    if feature_list is not None:
        # Only keep columns that exist; missing ones will be added as NaN below
        df_use = df.copy()
        missing_cols = [c for c in feature_list if c not in df_use.columns]
        if missing_cols:
            # create a small DataFrame of NaNs and concat once to avoid fragmentation
            add = pd.DataFrame({c: np.nan for c in missing_cols}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        df_use = df_use[feature_list]
    else:
        # use all columns except battle_id/player_won
        df_use = df[[c for c in df.columns if c not in ['battle_id', 'player_won']]].copy()

    # Now align to model expected inputs
    model_feat = _get_model_feature_names(model)
    if model_feat is not None:
        # add missing
        for c in model_feat:
            if c not in df_use.columns:
                df_use[c] = np.nan
        return df_use[model_feat]

    nreq = _get_model_n_features(model)
    if nreq is not None:
        if df_use.shape[1] < nreq:
            n_missing = nreq - df_use.shape[1]
            add = pd.DataFrame({f'__pad_{i}': np.nan for i in range(n_missing)}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        return df_use.iloc[:, :nreq]

    return df_use


def find_model_path(provided_path=None):
    if provided_path:
        if os.path.exists(provided_path):
            return provided_path
        else:
            raise FileNotFoundError(f'Model file not found: {provided_path}')
    # pick first *_best.joblib or any joblib in models/
    candidates = glob.glob(os.path.join(MODEL_DIR, '*_best.joblib'))
    if not candidates:
        candidates = glob.glob(os.path.join(MODEL_DIR, '*.joblib'))
    if not candidates:
        raise FileNotFoundError(f'No model files found in {MODEL_DIR}')
    return candidates[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--test-path', default=TEST_PATH)
    parser.add_argument('--output', default=None)
    parser.add_argument('--threshold', type=float, default=None,
                        help='Classification threshold for predictions (default: None, uses balanced 50/50)')
    parser.add_argument('--balanced', action='store_true',
                        help='Force balanced predictions (2500 wins, 2500 losses) by ranking probabilities')
    # Add argument for selecting feature importance method
    parser.add_argument('--feature-importance-method', type=str, default='feature_importances.csv',
                        help='Feature importance file to use (e.g., feature_importances.csv, feature_importances_permutation.csv, feature_importances_rf.csv, feature_importances_rfe.csv)')
    args = parser.parse_args()

    # Ensure FEATURES_CSV is defined before use
    global FEATURES_CSV
    FEATURES_CSV = os.path.join('reports', args.feature_importance_method)

    model_path = find_model_path(args.model_path)
    model_name = os.path.basename(model_path).replace('.joblib', '')
    print(f'Loading model: {model_path}')
    model = joblib.load(model_path)

    print('Loading test data...')
    test_data = load_test_data(args.test_path)
    if test_data is None:
        raise RuntimeError('Could not load test data')

    print('Creating features for test data...')
    test_df = create_simple_features(test_data)
    
    # Add interaction features
    print('Adding interaction features...')
    test_df = add_interaction_features(test_df)

    top_features = load_top_features(args.top_k)
    if top_features is not None:
        chosen = [f for f in top_features if f in test_df.columns]
        if len(chosen) == 0:
            print('Warning: no top features present in test data; falling back to all features')
            chosen = None
        else:
            print(f'Using {len(chosen)} top features')
    else:
        chosen = None

    print('Aligning test data to model inputs...')
    X_align = align_df_for_model(test_df, chosen, model)

    # Get probability predictions
    print('Generating probability predictions...')
    try:
        proba = model.predict_proba(X_align)[:, 1]
    except Exception:
        # last-resort try with numpy
        try:
            proba = model.predict_proba(X_align.values)[:, 1]
        except:
            print('Error: Model does not support predict_proba')
            raise
    
    # Determine predictions based on balanced flag or threshold
    if args.balanced or args.threshold is None:
        # Balanced approach: rank by probability and take top 50%
        print('Using balanced approach: selecting top 2500 probabilities as wins...')
        n_wins = len(proba) // 2  # 2500 for 5000 test samples
        # Get indices of top n_wins probabilities
        top_indices = np.argsort(proba)[-n_wins:]
        preds = np.zeros(len(proba), dtype=int)
        preds[top_indices] = 1
        effective_threshold = np.sort(proba)[-n_wins]
        print(f'Effective threshold: {effective_threshold:.4f}')
    else:
        # Threshold-based approach
        print(f'Using threshold={args.threshold:.2f}...')
        preds = (proba >= args.threshold).astype(int)
        effective_threshold = args.threshold

    # Prepare filename
    if args.balanced or args.threshold is None:
        submission_filename = args.output or f'submission_top{args.top_k}_{model_name}_balanced.csv'
    else:
        submission_filename = args.output or f'submission_top{args.top_k}_{model_name}_threshold{args.threshold:.2f}.csv'
    
    sub_df = pd.DataFrame({'battle_id': test_df['battle_id'], 'player_won': preds})
    sub_df.to_csv(submission_filename, index=False)
    print(f'Submission saved to {submission_filename} (total {len(sub_df)} rows)')
    print(f'Predictions: {preds.sum()} wins ({preds.sum()/len(preds)*100:.1f}%), {len(preds)-preds.sum()} losses ({(len(preds)-preds.sum())/len(preds)*100:.1f}%)')


if __name__ == '__main__':
    main()
