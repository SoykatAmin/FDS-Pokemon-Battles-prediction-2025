
"""
This script ensures that the *exact* same features and preprocessing steps
used during training are applied to the test data.

"""

import os
import glob
import argparse
import joblib
import numpy as np
import pandas as pd
import sys
import warnings
from load_data import load_test_data
from features import create_simple_features, add_interaction_features

def make_submission(model_path, feature_list, output_path="submission.csv", add_interactions=True):
    """
    Create binary submission file using a trained model and feature list.
    
    Args:
        model_path (str): Path to the trained model .joblib file
        feature_list (list): List of feature names to use
        output_path (str): Path for output submission file
        add_interactions (bool): Whether to add interaction features
        
    Returns:
        pd.DataFrame: Submission dataframe
    """
    print(f"Creating submission using model: {model_path}")
    print(f"Using {len(feature_list)} features")
    
    # Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    print("✅ Model loaded successfully")
    
    # Load test data
    test_path = os.path.join('dataset', 'test.jsonl')
    test_data = load_test_data(test_path)
    print("✅ Test data loaded")
    
    # Create features
    test_df = create_simple_features(test_data)
    if add_interactions:
        test_df = add_interaction_features(test_df)
        print("✅ Added interaction features")
    
    # Filter to specified features
    available_features = [f for f in feature_list if f in test_df.columns]
    missing_features = [f for f in feature_list if f not in test_df.columns]
    
    if missing_features:
        print(f"⚠️  Warning: {len(missing_features)} features not found in test data")
    
    print(f"Using {len(available_features)} available features")
    
    # Prepare test features
    X_test = test_df[available_features].values
    
    # Generate predictions
    if hasattr(model, 'predict_proba'):
        # Get probabilities and convert to binary
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
    else:
        # Direct binary predictions
        predictions = model.predict(X_test).astype(int)
    
    print(f"✅ Generated {len(predictions)} predictions")
    
    # Create submission
    submission = pd.DataFrame({
        'battle_id': test_df['battle_id'].values,
        'player_won': predictions
    })
    
    # Verify binary format
    unique_values = np.unique(predictions)
    print(f"Prediction values: {unique_values}")
    assert set(unique_values).issubset({0, 1}), "Predictions must be binary (0 or 1)"
    
    # Save submission
    submission.to_csv(output_path, index=False)
    print(f"✅ Submission saved to {output_path}")
    
    # Show statistics
    class_counts = pd.Series(predictions).value_counts()
    print(f"Class distribution: {class_counts.to_dict()}")
    print(f"Submission shape: {submission.shape}")
    
    return submission

# Import modularized functions
try:
    from config import MODEL_DIR, TEST_PATH, FEATURE_IMPORTANCE_CSV
    from data_processing import load_and_prepare_test_data
except ImportError as e:
    print(f"Error: Failed to import modules. Make sure all .py files are in the same directory.")
    print(f"Details: {e}")
    # Don't exit, just continue with the function above

if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser(description='Create binary submission')
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--features-csv', type=str, help='CSV file containing feature list')
    parser.add_argument('--output', type=str, default='submission.csv', help='Output file name')
    parser.add_argument('--no-interactions', action='store_true', help='Skip interaction features')
    
    args = parser.parse_args()
    
    # Load feature list
    if args.features_csv and os.path.exists(args.features_csv):
        df_features = pd.read_csv(args.features_csv)
        # Try to find feature column
        feature_col = 'feature' if 'feature' in df_features.columns else df_features.columns[0]
        feature_list = df_features[feature_col].tolist()
    else:
        # Try to load saved feature list next to the model, otherwise fall back to all test features
        feature_path = args.model.replace('.joblib', '_features.joblib')
        if os.path.exists(feature_path):
            feature_list = joblib.load(feature_path)
            print(f"Loaded features from {feature_path}")
        else:
            # Fall back to using all features present in the test set
            print("No feature CSV or saved feature list found — using all available test features.")
            test_data = load_test_data(os.path.join('dataset', 'test.jsonl'))
            test_df = create_simple_features(test_data)
            if not args.no_interactions:
                test_df = add_interaction_features(test_df)
            # Use all columns except the id
            feature_list = [c for c in test_df.columns if c != 'battle_id']
            print(f"Using {len(feature_list)} features from test data")
    
    # Create submission
    submission = make_submission(
        model_path=args.model,
        feature_list=feature_list,
        output_path=args.output,
        add_interactions=not args.no_interactions
    )
    
    print("Done!")
