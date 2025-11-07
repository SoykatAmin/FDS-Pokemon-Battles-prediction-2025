"""
Generate predictions for all battles using a trained model and save results.
This script ensures consistent feature generation and prediction logic.

Usage:
    python run_predictions.py --model lgb.joblib --feature-csv feature_importances.csv --top-k 300
"""

import argparse
import os
import pandas as pd
import joblib
from load_data import load_train_data
from features import create_simple_features, add_interaction_features
import numpy as np

FEATURES_CSV = os.path.join('reports', 'reduced_features_conservative.csv')
DEFAULT_TOP_K = 246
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


def load_features_from_csv(csv_path):
    """Load feature list from CSV file."""
    try:
        df = pd.read_csv(csv_path)
        if 'feature' not in df.columns:
            print(f"Error: CSV file at {csv_path} must have a 'feature' column.")
            return None
        return df['feature'].tolist()
    except FileNotFoundError:
        print(f"Warning: Feature CSV not found at {csv_path}. Using all features.")
        return None

def _get_model_feature_names(model):
    """
    Robustly search the model and any nested pipeline/transformer steps for feature names.
    It tries the following (in order) and returns the first successful result:
    - attribute `feature_names_in_`
    - method `get_feature_names_out()` (called with feature_names_in_ if available)
    The search traverses named_steps and steps recursively.
    """
    def try_get_names(obj):
        # direct attribute
        if hasattr(obj, 'feature_names_in_'):
            return list(getattr(obj, 'feature_names_in_'))
        # get_feature_names_out when possible
        if hasattr(obj, 'get_feature_names_out'):
            try:
                if hasattr(obj, 'feature_names_in_'):
                    return list(obj.get_feature_names_out(obj.feature_names_in_))
                return list(obj.get_feature_names_out())
            except Exception:
                # fallback if get_feature_names_out requires different args
                pass
        return None

    # Try the model itself first
    names = try_get_names(model)
    if names:
        return names

    # If it's a pipeline-like object, recursively search its steps
    def recurse(obj):
        names = try_get_names(obj)
        if names:
            return names
        # named_steps (Pipeline)
        if hasattr(obj, 'named_steps'):
            for step in obj.named_steps.values():
                res = recurse(step)
                if res:
                    return res
        # steps (list of (name, transformer))
        if hasattr(obj, 'steps'):
            for _, step in obj.steps:
                res = recurse(step)
                if res:
                    return res
        return None

    return recurse(model)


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
        # Find all missing columns and add them at once to avoid fragmentation
        missing_model_cols = [c for c in model_feat if c not in df_use.columns]
        if missing_model_cols:
            add = pd.DataFrame({c: np.nan for c in missing_model_cols}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        return df_use[model_feat]

    nreq = _get_model_n_features(model)
    if nreq is not None:
        if df_use.shape[1] < nreq:
            n_missing = nreq - df_use.shape[1]
            add = pd.DataFrame({f'__pad_{i}': np.nan for i in range(n_missing)}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        return df_use.iloc[:, :nreq]

    return df_use

def main():
    parser = argparse.ArgumentParser(description='Generate predictions for battle viewer')
    parser.add_argument('--model', required=True, help='Model file (e.g., lgb.joblib)')
    parser.add_argument('--feature-csv', help='Feature CSV file (e.g., feature_importances.csv)')
    parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = use all)')
    parser.add_argument('--use-val-split', action='store_true', help='Use validation split (20%) instead of full training data')
    
    args = parser.parse_args()
    
    # Load data
    print("Loading training data...")
    all_data = load_train_data(os.path.join('dataset', 'train.jsonl'))
    if not all_data:
        print("Error: Could not load training data")
        return
    
    # Create train/validation split if requested (matches the training process)
    if args.use_val_split:
        from sklearn.model_selection import train_test_split
        train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)
        data = val_data
        print(f"Using validation split: {len(data)} battles (20% of total)")
        # Debug: show first few battle IDs to verify it's different data
        val_ids = [b.get('battle_id', f'battle_{i}') for i, b in enumerate(data[:5])]
        print(f"Sample validation battle IDs: {val_ids}")
    else:
        data = all_data
        print(f"Using full training data: {len(data)} battles (WARNING: This may show inflated accuracy!)")
    
    # Load model
    model_path = os.path.join('models', args.model)
    print(f"Loading model from {model_path}...")
    try:
        model = joblib.load(model_path)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model not found at {model_path}")
        return
    
    # REPLICATE EXACT TRAINING FEATURE GENERATION PROCESS
    print("Generating features exactly as in training...")
    train_df = create_simple_features(data)
    train_df = add_interaction_features(train_df)
    print(f"Generated {len(train_df.columns)} total columns")
    
    # Get all available features (exclude battle_id, player_won)
    all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
    print(f"Available features: {len(all_features)}")
    
    # Load feature list and select features exactly as in training
    features = None
    if args.feature_csv and args.top_k > 0:
        feature_csv_path = os.path.join('reports', args.feature_csv)
        feature_list = load_features_from_csv(feature_csv_path)
        if feature_list:
            # Use exactly the same feature selection logic as training
            features = [f for f in feature_list[:args.top_k] if f in all_features]
            print(f"Using top {len(features)} features from {args.feature_csv}")
        else:
            features = all_features
            print("Could not load feature CSV, using all features")
    else:
        features = all_features
        print(f"Using all {len(features)} features")
    
    # Convert to numpy exactly as in training
    X = train_df[features].values
    print(f"Feature matrix shape: {X.shape}")
    
    # Make predictions (no need for feature name alignment since model expects numpy)
    print("Making predictions...")
    try:
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            print("Using predict_proba with 0.5 threshold")
        else:
            predictions = model.predict(X)
            probabilities = None
            print("Using direct prediction (no probabilities available)")
    except Exception as e:
        print(f"Error during prediction: {e}")
        return

    # Extract ground truth from the generated features (not from raw battle data)
    y_true = train_df['player_won'].values
    
    # Create results dataframe
    results = []
    correct_count = 0
    
    for i, battle in enumerate(data):
        ground_truth = int(y_true[i])  # Get from features DataFrame
        prediction = predictions[i]
        is_correct = (prediction == ground_truth)
        
        if is_correct:
            correct_count += 1
        
        result = {
            'battle_index': i,
            'battle_id': battle.get('battle_id', f'battle_{i}'),
            'prediction': prediction,
            'ground_truth': ground_truth,
            'is_correct': is_correct
        }
        
        if probabilities is not None:
            result['probability_p1_win'] = probabilities[i]
        
        results.append(result)
    
    # Save results
    results_df = pd.DataFrame(results)
    output_path = os.path.join('reports', 'battle_predictions.csv')
    results_df.to_csv(output_path, index=False)
    
    # Print summary
    accuracy = correct_count / len(data)
    print(f"\nResults saved to: {output_path}")
    print(f"Total battles: {len(data)}")
    print(f"Correct predictions: {correct_count}")
    print(f"Incorrect predictions: {len(data) - correct_count}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if __name__ == '__main__':
    main()