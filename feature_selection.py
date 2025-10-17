"""feature_selection.py

Rank features and optionally perform RFE or permutation importance.

Usage examples:
    python feature_selection.py --top 20
    python feature_selection.py --method permutation --n-repeats 30 --top 30
    python feature_selection.py --method rfe --n-features 15

This script loads the same training features used elsewhere in the repo (via
`load_data.load_train_data` and `features.create_simple_features`). It trains a
RandomForestClassifier to compute feature importances, and can also compute
permutation importances or perform RFE for more precise selection.

Outputs a CSV `reports/feature_importances.csv` with ranked features.
"""

import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split

from load_data import load_train_data
from features import create_simple_features, add_interaction_features


def load_features(train_path):
    data = load_train_data(train_path)
    df = create_simple_features(data)
    # Add interaction features
    df = add_interaction_features(df)
    features = [c for c in df.columns if c not in ['battle_id', 'player_won']]
    X = df[features]
    y = df['player_won']
    return X, y, features


def rank_by_rf(X, y, random_state=42, n_estimators=200):
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_
    return rf, importances


def rank_by_permutation(estimator, X, y, n_repeats=30, random_state=42):
    result = permutation_importance(estimator, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=-1)
    return result.importances_mean


def rfe_select(X, y, n_features_to_select=20, estimator=None):
    if estimator is None:
        estimator = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=estimator, n_features_to_select=n_features_to_select, step=0.1)
    rfe.fit(X, y)
    # rfe.ranking_ gives 1 for selected features
    return rfe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-path', default=os.path.join('dataset', 'train.jsonl'))
    parser.add_argument('--method', choices=['rf', 'permutation', 'rfe'], default='rf')
    parser.add_argument('--top', type=int, default=800, help='How many top features to print')
    parser.add_argument('--n-repeats', type=int, default=30, help='Permutation importance repeats')
    parser.add_argument('--n-features', type=int, default=20, help='Number of features to select with RFE')
    parser.add_argument('--output', default=os.path.join('reports', 'feature_importances.csv'))
    args = parser.parse_args()

    os.makedirs('reports', exist_ok=True)

    print('Loading features...')
    X, y, feature_names = load_features(args.train_path)

    print(f'Feature matrix shape: {X.shape}')

    if args.method == 'rf':
        print('Training RandomForest to compute importances...')
        rf, importances = rank_by_rf(X, y)
        df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
        df_imp = df_imp.sort_values('importance', ascending=False).reset_index(drop=True)

    elif args.method == 'permutation':
        print('Training RandomForest (base estimator) for permutation importance...')
        rf, _ = rank_by_rf(X, y)
        print('Computing permutation importances...')
        importances = rank_by_permutation(rf, X, y, n_repeats=args.n_repeats)
        df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances})
        df_imp = df_imp.sort_values('importance', ascending=False).reset_index(drop=True)

    elif args.method == 'rfe':
        print(f'Running RFE to select top {args.n_features} features...')
        rfe = rfe_select(X, y, n_features_to_select=args.n_features)
        support = rfe.support_
        ranking = rfe.ranking_
        df_imp = pd.DataFrame({'feature': feature_names, 'selected': support, 'ranking': ranking})
        df_imp = df_imp.sort_values(['selected', 'ranking'], ascending=[False, True]).reset_index(drop=True)

    # Save and print top features
    df_imp.to_csv(args.output, index=False)
    print(f'Wrote feature importances/selection to {args.output}')

    # Print top-k
    if args.method in ('rf', 'permutation'):
        topk = df_imp.head(args.top)
        print('\nTop features:')
        for i, row in topk.iterrows():
            print(f"{i+1:2d}. {row['feature']:40s} {row['importance']:.6f}")
    else:
        selected = df_imp[df_imp['selected']].head(args.top)
        print('\nTop selected features (RFE):')
        for i, row in selected.iterrows():
            print(f"{i+1:2d}. {row['feature']:40s} rank={int(row['ranking'])}")


if __name__ == '__main__':
    main()
