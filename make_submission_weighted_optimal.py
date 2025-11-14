#!/usr/bin/env python3
"""
Generate predictions using optimal weighted ensemble.
Uses pre-computed optimal weights from hyperparameter optimization:
- logreg: 0.2822
- lgb: 0.2960  
- xgb: 0.1472
- catboost: 0.0089
- gradientboost: 0.0388
- linearsvc: 0.2269

Optimal AUC: 0.92239968 (Nelder-Mead method)
"""

import os
import joblib
import pandas as pd
import numpy as np
from tqdm import tqdm
from load_data import load_test_data
from features import create_simple_features, add_interaction_features
import argparse

# Paths
TEST_PATH = os.path.join('dataset', 'test.jsonl')
MODEL_DIR = 'models'
OUTPUT_PATH = 'submission_weighted_optimal.csv'

def load_models():
    """Load all trained models"""
    model_files = {
        'logreg': 'logreg.joblib',
        'lgb': 'lgb.joblib', 
        'xgb': 'xgb.joblib',
        'catboost': 'catboost.joblib',
        'gradientboost': 'gradientboost.joblib',
        'linearsvc': 'linearsvc.joblib'
    }
    
    models = {}
    for name, filename in model_files.items():
        model_path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(model_path):
            print(f"Loading {name} from {model_path}")
            models[name] = joblib.load(model_path)
        else:
            print(f"⚠️  Model file not found: {model_path}")
    
    return models

def main():
    parser = argparse.ArgumentParser(description='Generate weighted ensemble predictions with optimal weights')
    parser.add_argument('--no-interactions', action='store_true', help='Disable interaction features')
    parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = all)')
    args = parser.parse_args()
    
    print("🚀 Generating submission with optimal weighted ensemble...")
    print("Optimal weights: logreg=0.2822, lgb=0.2960, xgb=0.1472, catboost=0.0089, gradientboost=0.0388, linearsvc=0.2269")
    print(f"Expected AUC: 0.92239968")
    
    # Pre-computed optimal weights
    optimal_weights = {
        'logreg': 0.2822275096606444,
        'lgb': 0.29596580347745444,
        'xgb': 0.14720538949994147,
        'catboost': 0.008906111514312481,
        'gradientboost': 0.03881410885711009,
        'linearsvc': 0.22688107699053703
    }
    
    # Load models
    print("\nLoading trained models...")
    models = load_models()
    
    # Check which models are available
    available_models = list(models.keys())
    print(f"Available models: {available_models}")
    
    if not models:
        print("❌ No models found! Please run train_compare_models.py first.")
        return
    
    # Load and process test data
    print("\nLoading test data...")
    test_data = load_test_data(TEST_PATH)
    
    print("Creating features...")
    test_df = create_simple_features(test_data)
    
    if not args.no_interactions:
        test_df = add_interaction_features(test_df)
        print("Added interaction features")
    else:
        print("Skipping interaction features")
    
    # Handle feature selection if needed
    if args.top_k > 0:
        print(f"Using top {args.top_k} features...")
        # Try to load feature importance rankings
        feature_importance_file = os.path.join('reports', 'greedy_features', 'feature_importance_rankings.csv')
        if os.path.exists(feature_importance_file):
            try:
                df_imp = pd.read_csv(feature_importance_file)
                if 'feature' in df_imp.columns:
                    # Use the order of features in the file (first args.top_k features)
                    top_features = df_imp['feature'].tolist()[:args.top_k]
                    available_features = [f for f in top_features if f in test_df.columns]
                    if available_features:
                        features = available_features
                        print(f"Using first {len(features)} features from file order")
                    else:
                        print("⚠️  No top features found in test data, using all features")
                        features = [c for c in test_df.columns if c != 'battle_id']
                else:
                    print("⚠️  Invalid feature importance file, using all features")
                    features = [c for c in test_df.columns if c != 'battle_id']
            except Exception as e:
                print(f"⚠️  Could not load feature importance file: {e}")
                features = [c for c in test_df.columns if c != 'battle_id']
        else:
            print("⚠️  Feature importance file not found, using all features")
            features = [c for c in test_df.columns if c != 'battle_id']
    else:
        features = [c for c in test_df.columns if c != 'battle_id']
    
    print(f"Using {len(features)} features")
    X_test = test_df[features].values
    
    # Generate weighted predictions
    print("\nGenerating weighted predictions...")
    weighted_predictions = np.zeros(len(X_test))
    total_weight = 0
    
    for model_name, weight in optimal_weights.items():
        if model_name in models:
            print(f"  {model_name:15s}: weight={weight:.4f}")
            model = models[model_name]
            
            # Get predictions
            if hasattr(model, 'predict_proba'):
                pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                # Fallback for models without predict_proba
                pred = model.predict(X_test)
                pred_proba = pred.astype(float)
            
            # Add weighted prediction
            weighted_predictions += weight * pred_proba
            total_weight += weight
        else:
            print(f"  {model_name:15s}: MISSING - weight={weight:.4f}")
    
    # Normalize by total weight if some models were missing
    if total_weight > 0:
        weighted_predictions = weighted_predictions / total_weight
        print(f"\nTotal weight used: {total_weight:.4f}")
        if total_weight < 0.99:
            print("⚠️  Some models were missing - predictions normalized by available weight")
    else:
        print("❌ No valid models found for prediction!")
        return
    
    # Convert probabilities to binary predictions (0 or 1)
    binary_predictions = (weighted_predictions >= 0.5).astype(int)
    print(f"Converted to binary: {binary_predictions.sum()} wins out of {len(binary_predictions)} battles ({binary_predictions.mean():.3%})")
    
    # Create submission
    print("\nCreating submission file...")
    submission = pd.DataFrame({
        'battle_id': test_df['battle_id'].values,
        'player_won': binary_predictions
    })
    
    submission.to_csv(OUTPUT_PATH, index=False)
    
    print(f"✅ Submission saved to {OUTPUT_PATH}")
    print(f"Binary predictions: {binary_predictions.sum()} wins, {len(binary_predictions) - binary_predictions.sum()} losses")
    print(f"Win percentage: {binary_predictions.mean():.3%}")
    print(f"Submission shape: {submission.shape}")
    
    # Display first few rows
    print("\nFirst 10 predictions:")
    print(submission.head(10).to_string(index=False))

if __name__ == '__main__':
    main()