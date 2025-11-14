"""
Main Training Script.

This script orchestrates the entire training pipeline:
1. Load and process data
2. Define models
3. Evaluate models using cross-validation
4. Train and save final models
"""

import os
import argparse
import warnings
import sys
import pandas as pd

# Import modularized functions
try:
    from config import REPORTS_DIR, FEATURE_IMPORTANCE_CSV
    from data_processing import load_and_prepare_data
    from models import get_models
    from evaluation import evaluate_models, plot_learning_curves
    from training import train_and_save_models
except ImportError as e:
    print(f"Error: Failed to import modules. Make sure all .py files are in the same directory.")
    print(f"Details: {e}")
    sys.exit(1)

def main():
    """
    Main function to run the model training and evaluation pipeline.
    """
    # Suppress warnings
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')

    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(
        description='Train and compare models. Use --top-k N to train on top N features. Use 0 for all features (default).'
    )
    parser.add_argument('--top-k', type=int, default=0, 
                        help='Number of top features to use (0 = all)')
    parser.add_argument('--no-interactions', action='store_true', 
                        help='Disable interaction features')
    parser.add_argument('--feature-list', type=str, default=FEATURE_IMPORTANCE_CSV,
                        help='Feature importance file to use (e.g., feature_importances.csv, feature_list.csv)')
    parser.add_argument('--model', type=str, default=None,
                        help='(Optional) Name of a single model to evaluate and train (e.g., logreg, lgb, xgb, catboost)')
    args = parser.parse_args()

    # --- Data Loading and Preparation ---
    print("Loading and preparing data...")
    try:
        X, y, features = load_and_prepare_data(args)
        print(f"Data prepared. Using {len(features)} features.")
    except Exception as e:
        print(f"Error: Failed during data loading/preparation: {e}")
        sys.exit(1)

    # --- Model Definitions ---
    print("\nLoading model definitions...")
    all_models = get_models()

    # --- Model Selection ---
    models_to_run = {}
    if args.model:
        requested = args.model.strip().lower()
        if requested not in all_models:
            print(f"Error: requested model '{requested}' not found. Available models: {list(all_models.keys())}")
            sys.exit(1)
        # Keep only the requested model
        models_to_run = {requested: all_models[requested]}
        print(f"Running for single model: {requested}")
    else:
        models_to_run = all_models
        print(f"Running for all {len(models_to_run)} models.")

    # --- Model Evaluation ---
    print("\nStarting model evaluation...")
    df_report = evaluate_models(models_to_run, X, y)
    
    print('\n' + '='*70)
    print('MODEL COMPARISON RESULTS (sorted by ROC-AUC)')
    print('='*70)
    print(df_report.to_string(index=False))
    print('='*70)

    # --- Plotting ---
    print('\nGenerating learning curve plots...')
    plot_learning_curves()

    # --- Final Training and Saving ---
    print(f"\nTraining selected models on full dataset and saving...")
    train_and_save_models(models_to_run, X, y, features, df_report)

    print('\nDone! You can now run submission.py to generate predictions.')

if __name__ == "__main__":
    main()