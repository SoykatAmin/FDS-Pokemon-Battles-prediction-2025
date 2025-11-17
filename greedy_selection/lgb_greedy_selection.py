#!/usr/bin/env python3
"""
Greedy feature selection for LightGBM.
Starts with 1 feature and progressively adds features only if they improve accuracy.
Tests features 1-200 from feature_importances.csv.
"""

import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
import lightgbm as lgb

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from load_data import load_train_data
from features import create_simple_features, add_interaction_features
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load and prepare training data"""
    print("Loading training data...")
    TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
    train_data = load_train_data(TRAIN_PATH)
    
    print('Creating features...')
    train_df = create_simple_features(train_data)
    train_df = add_interaction_features(train_df)
    
    all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
    y = train_df['player_won'].values
    
    print(f"Loaded {len(train_df)} samples with {len(all_features)} total features")
    return train_df, all_features, y

def get_ranked_features(feature_importance_file, all_features, max_features=500):
    """Get features ranked by importance"""
    if not os.path.exists(feature_importance_file):
        print(f"Warning: {feature_importance_file} not found, using first {max_features} features")
        return all_features[:max_features]
    
    try:
        df_imp = pd.read_csv(feature_importance_file)
        if 'importance' in df_imp.columns:
            df_top = df_imp.sort_values('importance', ascending=False)
            ranked_features = df_top['feature'].tolist()
        else:
            ranked_features = df_imp['feature'].tolist()
        
        # Filter to only features that exist in our dataset
        valid_features = [f for f in ranked_features if f in all_features]
        
        if len(valid_features) == 0:
            print(f"Warning: No valid features found in importance file, using first {max_features} features")
            return all_features[:max_features]
        
        # Limit to max_features
        final_features = valid_features[:max_features]
        print(f"Using top {len(final_features)} ranked features from {feature_importance_file}")
        return final_features
        
    except Exception as e:
        print(f"Error reading feature importance file: {e}")
        return all_features[:max_features]

def evaluate_lgb_with_features(X, y, selected_features):
    """Evaluate LightGBM with specific features"""
    
    # Preprocessing pipeline
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # LightGBM model with the specified configuration
    lgb_model = Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(
            n_estimators=565, 
            learning_rate=0.0596, 
            min_child_samples=21,
            verbosity=-1, 
            random_state=42, 
            n_jobs=-1, 
            force_col_wise=True,
            reg_alpha=2.01, 
            reg_lambda=2.58, 
            min_split_gain=0.0169,
            subsample=0.661, 
            colsample_bytree=0.609, 
            num_leaves=32, 
            max_depth=4
        ))
    ])
    
    # Use only the selected features
    X_selected = X[selected_features].values
    
    # 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(lgb_model, X_selected, y, cv=cv, scoring='accuracy', n_jobs=1)
    
    mean_score = np.mean(scores)
    return mean_score

def load_existing_selection():
    """Load existing selected features if available"""
    selected_features_file = os.path.join('reports', 'greedy_features', 'lgb_selected_features.csv')
    results_file = os.path.join('reports', 'greedy_features', 'lgb_greedy_selection.csv')
    
    if os.path.exists(selected_features_file):
        try:
            selected_df = pd.read_csv(selected_features_file)
            selected_features = selected_df['feature'].tolist()
            
            # Try to load previous results too
            results = []
            if os.path.exists(results_file):
                try:
                    results_df = pd.read_csv(results_file)
                    results = results_df.to_dict('records')
                except:
                    results = []
            
            print(f"Found existing selection with {len(selected_features)} features")
            return selected_features, results
        except Exception as e:
            print(f"Error loading existing selection: {e}")
            return [], []
    
    return [], []

def greedy_feature_selection(train_df, y, ranked_features, max_features=500):
    """Perform greedy feature selection"""
    
    # Check for existing selection
    selected_features, results = load_existing_selection()
    
    if selected_features:
        # Continue from existing selection
        print(f"\nContinuing from {len(selected_features)} already selected features...")
        
        # Get current best score
        best_score = evaluate_lgb_with_features(train_df, y, selected_features)
        print(f"Current accuracy with {len(selected_features)} features: {best_score:.4f}")
        
        # Remove already selected features from ranked_features
        remaining_features = [f for f in ranked_features if f not in selected_features]
        print(f"Remaining features to test: {len(remaining_features)}")
        
        # Continue from where we left off
        start_idx = 0
        features_to_test = remaining_features
    else:
        # Start fresh
        selected_features = []
        best_score = 0.0
        results = []
        start_idx = 0
        features_to_test = ranked_features
        print("\nStarting greedy feature selection from scratch...")
    
    print("Only adding features that improve accuracy")
    print("-" * 50)
    
    # Continue testing features up to max_features total
    current_count = len(selected_features)
    
    for i, feature in enumerate(features_to_test):
        if current_count >= max_features:
            print(f"Reached maximum of {max_features} features. Stopping.")
            break
            
        # Try adding this feature
        candidate_features = selected_features + [feature]
        
        # Evaluate with this feature set
        score = evaluate_lgb_with_features(train_df, y, candidate_features)
        
        # Only add the feature if it improves accuracy
        if score > best_score:
            selected_features.append(feature)
            diff = score - best_score
            best_score = score
            current_count += 1
            
            print(f"✓ Added feature {current_count:3d}: {feature[:30]:<30} | Accuracy: {score:.4f} (+{diff:.4f})")
            
            # Save this result
            results.append({
                'step': current_count,
                'feature_added': feature,
                'total_features': current_count,
                'accuracy': score,
                'improvement': diff
            })
            
            # Save progress periodically (every 10 features)
            if current_count % 1 == 0:
                # Save intermediate results
                temp_results_df = pd.DataFrame(results)
                temp_results_file = os.path.join('reports', 'greedy_features', 'lgb_greedy_selection.csv')
                temp_results_df.to_csv(temp_results_file, index=False)
                
                # Save intermediate selected features
                temp_selected_file = os.path.join('reports', 'greedy_features', 'lgb_selected_features.csv')
                temp_selected_df = pd.DataFrame({'feature': selected_features})
                temp_selected_df.to_csv(temp_selected_file, index=False)
                
                print(f"    Saved intermediate progress at {current_count} features")
        else:
            print(f"✗ Skipped feature {i+1:3d}: {feature[:30]:<30} | Accuracy: {score:.4f} (no improvement)")
    
    return selected_features, results

def main():
    """Main function"""
    print("=" * 70)
    print("LightGBM Greedy Feature Selection (Continue from existing or start fresh)")
    print("=" * 70)
    
    # Load data
    train_df, all_features, y = load_data()
    
    # Get ranked features from importance file
    feature_importance_file = os.path.join('reports', 'feature_importances.csv')
    ranked_features = get_ranked_features(feature_importance_file, all_features, max_features=500)
    
    # Perform greedy feature selection
    selected_features, results = greedy_feature_selection(train_df, y, ranked_features)
    
    # Create results DataFrame
    if results:
        results_df = pd.DataFrame(results)
        
        # Save results
        results_file = os.path.join('reports', 'greedy_features', 'lgb_greedy_selection.csv')
        results_df.to_csv(results_file, index=False)
        
        # Save selected features
        selected_features_file = os.path.join('reports', 'greedy_features', 'lgb_selected_features.csv')
        selected_df = pd.DataFrame({'feature': selected_features})
        selected_df.to_csv(selected_features_file, index=False)
        
        print("\n" + "=" * 70)
        print("GREEDY FEATURE SELECTION RESULTS")
        print("=" * 70)
        print(f"Total features selected: {len(selected_features)}")
        print(f"Final accuracy: {results[-1]['accuracy']:.4f}")
        if len(results) > 0:
            print(f"Initial accuracy (first feature): {results[0]['accuracy']:.4f}")
            print(f"Total improvement: {results[-1]['accuracy'] - results[0]['accuracy']:.4f}")
        
        print(f"\nLast 10 features added:")
        for result in results[-10:]:
            print(f"  {result['step']:3d}. {result['feature_added'][:40]:<40} | Acc: {result['accuracy']:.4f}")
        
        print(f"\nResults saved to:")
        print(f"  - {results_file}")
        print(f"  - {selected_features_file}")
        
    else:
        print("No features improved accuracy!")
    
    print("\nDone!")

if __name__ == "__main__":
    main()