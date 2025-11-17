"""
Data Processing module.

Handles loading, feature creation, and feature selection.
"""

import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import numpy as np

import config
from load_data import load_train_data, load_test_data
from features import create_simple_features, add_interaction_features

def get_preprocessor():
    """
    Returns the standard preprocessing pipeline (Imputer + Scaler).
    """
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

def get_features_from_file(feature_list_path, all_features, top_k=0):
    """
    Selects features based on a feature importance file and top_k.
    
    Args:
        feature_list_path (str): Path to the feature importance CSV.
        all_features (list): List of all available feature names in the DataFrame.
        top_k (int): The number of top features to select. 0 means all.

    Returns:
        list: A list of feature names to be used for training.
    """
    if top_k is None or top_k <= 0:
        print(f'Using all {len(all_features)} features (no --top-k or top-k=0)')
        return all_features

    top_features = None
    if os.path.exists(feature_list_path):
        try:
            df_imp = pd.read_csv(feature_list_path)
            if 'feature' in df_imp.columns:
                # Handle RFE results (selected=True, ranking=1,2,3...)
                if 'selected' in df_imp.columns and 'ranking' in df_imp.columns:
                    sel = df_imp[df_imp['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        top_features = df_top['feature'].tolist()[:top_k]
                # Handle simple importance (importance=0.5, 0.2...)
                elif 'importance' in df_imp.columns:
                    df_top = df_imp.sort_values('importance', ascending=False)
                    top_features = df_top['feature'].tolist()[:top_k]
                # Handle plain list
                else:
                    top_features = df_imp['feature'].tolist()[:top_k]
        except Exception as e:
            print(f"Warning: couldn't read feature importances file {feature_list_path}: {e}")
    
    if top_features:
        # Filter features to only those that exist in the dataframe
        features = [f for f in top_features if f in all_features]
        missing = set(top_features) - set(features)
        if missing:
            print(f"Warning: {len(missing)} features from file not found in DataFrame (e.g., {list(missing)[:3]})")
            
        if len(features) == 0:
            print('Warning: top features file found but NO features match available features; using all features instead.')
            return all_features
        else:
            print(f'Using top {len(features)} features from {feature_list_path}')
            return features
    else:
        print(f'Top-K ({top_k}) requested but feature importances file "{feature_list_path}" missing or invalid; falling back to all features')
        return all_features

def load_and_prepare_data(args):
    """
    Loads raw training data, creates features, selects features, and returns X, y.
    
    Args:
        args (argparse.Namespace): Parsed command-line arguments.
                                   Must have 'no_interactions', 'feature_list', 'top_k'.

    Returns:
        tuple: (X, y, features)
            - X (pd.DataFrame): Feature matrix
            - y (np.ndarray): Target vector
            - features (list): List of feature names used.
    """
    # Load data
    train_data = load_train_data(config.TRAIN_PATH)
    if train_data is None:
        raise FileNotFoundError(f"Training data not found at {config.TRAIN_PATH}")
    
    # Feature extraction
    print('Creating features...')
    train_df = create_simple_features(train_data)

    # Add interaction features
    if not args.no_interactions:
        train_df = add_interaction_features(train_df)
    else:
        print('Skipping interaction features (--no-interactions flag set)')

    # All available features in dataframe
    all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
    
    # Get feature list
    if args.feature_list:
        feature_importance_csv = args.feature_list
    else:
        feature_importance_csv = config.FEATURE_IMPORTANCE_CSV
    features = get_features_from_file(feature_importance_csv, all_features, args.top_k)

    print('Using features size:', len(features))

    # Final X and y
    X = train_df[features]
    y = train_df['player_won'].values
    
    return X, y, features

def load_and_prepare_test_data(features_to_use, args):
    """
    Loads raw test data, creates features, and returns X_test.
    
    Args:
        features_to_use (list): The exact list of features to use.
        args (argparse.Namespace): Parsed command-line arguments (for 'no_interactions').

    Returns:
        tuple: (X_test, test_df)
            - X_test (pd.DataFrame): Test feature matrix
            - test_df (pd.DataFrame): The full test dataframe with 'battle_id'
    """
    # Load data
    test_data = load_test_data(config.TEST_PATH)
    if test_data is None:
        raise FileNotFoundError(f"Test data not found at {config.TEST_PATH}")
    
    # Feature extraction
    print('Creating test features...')
    test_df = create_simple_features(test_data)

    # Add interaction features
    if not args.no_interactions:
        test_df = add_interaction_features(test_df)
    else:
        print('Skipping interaction features (--no-interactions flag set)')

    # Align columns with training features
    X_test = pd.DataFrame(columns=features_to_use, index=test_df.index)
    for col in features_to_use:
        if col in test_df.columns:
            X_test[col] = test_df[col]
        else:
            print(f"Warning: Feature '{col}' not found in test data. Will be imputed as NaN.")
            X_test[col] = np.nan
            
    return X_test, test_df