import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# add project root to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))
from load_data import load_train_data
from features import create_simple_features, add_interaction_features


# Define to_numpy_func for unpickling models that use it in preprocessing
def to_numpy_func(X):
    """Convert pandas DataFrame to numpy array if needed."""
    return X.values if hasattr(X, 'values') else X


def load_feature_list(path):
    df = pd.read_csv(path)
    if 'feature' in df.columns:
        return df['feature'].tolist()
    return df.iloc[:, 0].dropna().astype(str).tolist()


def ensure_dir(p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Error analysis for mispredicted battles')
    parser.add_argument('--model', required=True, help='Path to trained model (joblib)')
    parser.add_argument('--features', required=True, help='CSV with feature list (one column named "feature")')
    parser.add_argument('--output', default='reports/error_analysis', help='Output directory')
    parser.add_argument('--no-interactions', action='store_true', help='Skip adding interaction features')
    parser.add_argument('--max-samples', type=int, default=None, help='Limit number of samples for SHAP (optional)')
    parser.add_argument('--top-k', type=int, default=0, help='Use only top K features from feature list (0 = use all)')
    args = parser.parse_args()

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    print('Loading training data...')
    train_data = load_train_data('dataset/train.jsonl')
    if train_data is None:
        print('Failed to load train data')
        return

    print('Creating features...')
    df = create_simple_features(train_data)
    if not args.no_interactions:
        df = add_interaction_features(df)

    # Load desired features
    feature_list = load_feature_list(args.features)
    print(f'Loaded {len(feature_list)} features from {args.features}')

    # Apply top-k selection if specified
    if args.top_k > 0 and args.top_k < len(feature_list):
        feature_list = feature_list[:args.top_k]
        print(f'Using top {args.top_k} features')

    # Ensure all features exist in df
    available = [f for f in feature_list if f in df.columns]
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        print(f'Warning: {len(missing)} features missing from generated features. Examples: {missing[:10]}')

    features = available
    print(f'Using {len(features)} features for analysis')

    X = df[features]
    y = df['player_won']

    # Split into train/val to mirror typical evaluation (use 80/20)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print('Loading model...')
    model = joblib.load(args.model)
    model_name = Path(args.model).stem
    print(f'Loaded model: {model_name}')

    # Predict on validation
    try:
        preds = model.predict(X_val)
    except Exception:
        # Try transforming with preprocessor if pipeline
        if hasattr(model, 'named_steps') and 'pre' in model.named_steps:
            X_val_proc = model.named_steps['pre'].transform(X_val)
            preds = model.named_steps['clf'].predict(X_val_proc)
        else:
            raise

    # Probabilities
    if hasattr(model, 'predict_proba'):
        try:
            probs = model.predict_proba(X_val)[:, 1]
        except Exception:
            if hasattr(model, 'named_steps') and 'pre' in model.named_steps:
                probs = model.named_steps['clf'].predict_proba(model.named_steps['pre'].transform(X_val))[:, 1]
            else:
                probs = np.zeros(len(preds))
    else:
        # Fallback: decision_function -> scaled
        if hasattr(model, 'decision_function'):
            try:
                dec = model.decision_function(X_val)
                probs = (dec - dec.min()) / (dec.max() - dec.min() + 1e-12)
            except Exception:
                probs = np.zeros(len(preds))
        else:
            probs = np.zeros(len(preds))

    # Save summary metrics
    cm = confusion_matrix(y_val, preds)
    report = classification_report(y_val, preds, output_dict=True)
    auc = None
    try:
        auc = roc_auc_score(y_val, probs)
    except Exception:
        pass

    summary = {
        'model': model_name,
        'n_val': int(len(y_val)),
        'accuracy': float(report['accuracy']),
        'precision': float(report['weighted avg']['precision']),
        'recall': float(report['weighted avg']['recall']),
        'f1': float(report['weighted avg']['f1-score']),
        'roc_auc': float(auc) if auc is not None else None,
        'confusion_matrix': cm.tolist()
    }

    pd.DataFrame([summary]).to_csv(outdir / f'summary_{model_name}.csv', index=False)
    print(f'Saved summary to {outdir / f"summary_{model_name}.csv"}')

    # Collect mispredictions
    df_val = X_val.copy()
    df_val['true'] = y_val.values
    df_val['pred'] = preds
    df_val['prob'] = probs

    mispred = df_val[df_val['true'] != df_val['pred']].copy()
    correct = df_val[df_val['true'] == df_val['pred']].copy()

    mispred.to_csv(outdir / f'mispredictions_{model_name}.csv', index=False)
    correct.sample(min(1000, len(correct))).to_csv(outdir / f'correct_sample_{model_name}.csv', index=False)
    print(f'Saved {len(mispred)} mispredictions to {outdir / f"mispredictions_{model_name}.csv"}')

    # Feature-level diagnostics: difference in means between mispred and correct
    diffs = pd.DataFrame({
        'feature': features,
        'mean_mispred': mispred[features].mean().values,
        'mean_correct': correct[features].mean().values
    })
    diffs['abs_mean_diff'] = (diffs['mean_mispred'] - diffs['mean_correct']).abs()
    diffs = diffs.sort_values('abs_mean_diff', ascending=False)
    diffs.to_csv(outdir / f'feature_diffs_{model_name}.csv', index=False)
    print(f'Saved feature diffs to {outdir / f"feature_diffs_{model_name}.csv"}')

    # Optional SHAP on mispredictions if shap available and model is tree-based
    try:
        import shap
        shap_ok = True
    except Exception:
        shap_ok = False

    if shap_ok:
        try:
            # Prepare data for SHAP
            if hasattr(model, 'named_steps') and 'pre' in model.named_steps:
                pre = model.named_steps['pre']
                clf = model.named_steps['clf']
                X_full = pre.transform(X_val)
                mis_idx = mispred.index
                X_mis = X_full[mis_idx]
            else:
                clf = model
                X_mis = X_val.values[mispred.index]

            # Use TreeExplainer for tree models, else generic
            if hasattr(clf, 'predict_proba') and (hasattr(clf, 'feature_importances_') or 'LightGBM' in type(clf).__name__):
                explainer = shap.TreeExplainer(clf)
            else:
                explainer = shap.Explainer(clf, X_val.iloc[:1000])

            max_samp = args.max_samples or 500
            X_mis_samp = X_mis[:max_samp]
            shap_vals = explainer.shap_values(X_mis_samp)

            # Save SHAP values
            shp_df = pd.DataFrame(shap_vals if not isinstance(shap_vals, list) else shap_vals[1], columns=features[:X_mis_samp.shape[1]])
            shp_df.to_csv(outdir / f'shap_values_mispred_{model_name}.csv', index=False)
            print(f'Saved SHAP values for mispredictions to {outdir / f"shap_values_mispred_{model_name}.csv"}')

        except Exception as e:
            print(f'SHAP analysis failed: {e}')

if __name__ == '__main__':
    main()
