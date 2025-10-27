"""
Optimize decision threshold for a trained model to maximize accuracy.
Uses validation set to find optimal threshold instead of default 0.5.
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_curve, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.append(str(Path(__file__).parent.parent))
from load_data import load_train_data
from features import create_simple_features, add_interaction_features


def find_optimal_threshold(y_true, y_proba, metric='accuracy'):
    """Find threshold that maximizes given metric"""
    thresholds = np.arange(0.1, 0.9, 0.01)
    scores = []
    
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        if metric == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        elif metric == 'f1':
            from sklearn.metrics import f1_score
            score = f1_score(y_true, y_pred)
        scores.append(score)
    
    best_idx = np.argmax(scores)
    best_thresh = thresholds[best_idx]
    best_score = scores[best_idx]
    
    return best_thresh, best_score, thresholds, scores


def main():
    parser = argparse.ArgumentParser(description='Find optimal decision threshold')
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--features', default='reports/reduced_features_moderate.csv', 
                       help='Feature list CSV')
    parser.add_argument('--metric', default='accuracy', choices=['accuracy', 'f1'],
                       help='Metric to optimize')
    parser.add_argument('--output', default='reports/threshold_optimization',
                       help='Output directory')
    args = parser.parse_args()
    
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print('Loading data...')
    train_data = load_train_data('dataset/train.jsonl')
    df = create_simple_features(train_data)
    df = add_interaction_features(df)
    
    # Load feature list
    feat_df = pd.read_csv(args.features)
    features = feat_df['feature'].tolist() if 'feature' in feat_df.columns else feat_df.iloc[:, 0].tolist()
    features = [f for f in features if f in df.columns]
    
    X = df[features]
    y = df['player_won']
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Load model
    print(f'Loading model from {args.model}...')
    model = joblib.load(args.model)
    model_name = Path(args.model).stem
    
    # Get probabilities
    try:
        y_proba = model.predict_proba(X_val)[:, 1]
    except Exception:
        if hasattr(model, 'named_steps') and 'pre' in model.named_steps:
            y_proba = model.named_steps['clf'].predict_proba(
                model.named_steps['pre'].transform(X_val))[:, 1]
        else:
            raise
    
    # Default threshold (0.5)
    y_pred_default = (y_proba >= 0.5).astype(int)
    acc_default = accuracy_score(y_val, y_pred_default)
    
    # Find optimal
    print(f'\nOptimizing threshold for {args.metric}...')
    best_thresh, best_score, thresholds, scores = find_optimal_threshold(
        y_val, y_proba, metric=args.metric)
    
    # Predictions with optimal threshold
    y_pred_optimal = (y_proba >= best_thresh).astype(int)
    acc_optimal = accuracy_score(y_val, y_pred_optimal)
    
    # Results
    print('\n' + '='*60)
    print('THRESHOLD OPTIMIZATION RESULTS')
    print('='*60)
    print(f'\nDefault threshold (0.5):')
    print(f'  Accuracy: {acc_default:.4f}')
    print(f'\nOptimal threshold ({best_thresh:.3f}):')
    print(f'  {args.metric.capitalize()}: {best_score:.4f}')
    print(f'  Accuracy: {acc_optimal:.4f}')
    print(f'\nImprovement: {(acc_optimal - acc_default)*100:+.2f}%')
    
    # Confusion matrices
    cm_default = confusion_matrix(y_val, y_pred_default)
    cm_optimal = confusion_matrix(y_val, y_pred_optimal)
    
    print(f'\nConfusion Matrix (threshold=0.5):')
    print(cm_default)
    print(f'\nConfusion Matrix (threshold={best_thresh:.3f}):')
    print(cm_optimal)
    
    # Plot threshold vs score
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, scores, 'b-', linewidth=2)
    plt.axvline(0.5, color='r', linestyle='--', label=f'Default (0.5): {acc_default:.4f}')
    plt.axvline(best_thresh, color='g', linestyle='--', 
               label=f'Optimal ({best_thresh:.3f}): {best_score:.4f}')
    plt.xlabel('Decision Threshold')
    plt.ylabel(args.metric.capitalize())
    plt.title(f'Threshold Optimization - {model_name.upper()}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / f'threshold_curve_{model_name}.png', dpi=150)
    print(f'\nSaved plot to {outdir / f"threshold_curve_{model_name}.png"}')
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_val, y_proba)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, 'b-', linewidth=2)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name.upper()}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / f'roc_curve_{model_name}.png', dpi=150)
    print(f'Saved ROC curve to {outdir / f"roc_curve_{model_name}.png"}')
    
    # Save results
    results = {
        'model': model_name,
        'default_threshold': 0.5,
        'default_accuracy': acc_default,
        'optimal_threshold': best_thresh,
        'optimal_score': best_score,
        'optimal_accuracy': acc_optimal,
        'improvement_pct': (acc_optimal - acc_default) * 100
    }
    pd.DataFrame([results]).to_csv(outdir / f'threshold_results_{model_name}.csv', index=False)
    print(f'Saved results to {outdir / f"threshold_results_{model_name}.csv"}')
    
    print(f'\n{"="*60}')
    print('RECOMMENDATION')
    print('='*60)
    if acc_optimal > acc_default + 0.001:
        print(f'\n✓ Use threshold {best_thresh:.3f} instead of 0.5')
        print(f'  This improves accuracy by {(acc_optimal-acc_default)*100:.2f}%')
        print(f'\n  In your prediction code, replace:')
        print(f'    y_pred = model.predict(X)')
        print(f'  with:')
        print(f'    y_pred = (model.predict_proba(X)[:, 1] >= {best_thresh:.3f}).astype(int)')
    else:
        print(f'\n✓ Keep default threshold (0.5)')
        print(f'  Optimal threshold gives negligible improvement')


if __name__ == '__main__':
    main()
