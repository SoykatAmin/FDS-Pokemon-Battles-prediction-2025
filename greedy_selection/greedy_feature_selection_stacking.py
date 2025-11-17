#!/usr/bin/env python3
"""
Greedy Feature Selection for Stacking Ensemble
Performs forward feature selection to find the optimal subset of features
that maximizes the stacking classifier's cross-validation performance.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from tqdm import tqdm
import json
import joblib
import warnings

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Suppress specific warnings
warnings.filterwarnings('ignore', message='.*does not have valid feature names.*')
warnings.filterwarnings('ignore', message='.*feature_name is specified.*')

# Detect GPU availability
try:
    import torch
    USE_GPU = torch.cuda.is_available()
    if USE_GPU:
        print("GPU detected! Will use GPU acceleration for compatible models.")
    else:
        print("No GPU detected. Using CPU.")
except ImportError:
    USE_GPU = False
    print("PyTorch not installed. Using CPU.")

# Configuration
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
OUTPUT_DIR = 'reports/stacking_feature_selection'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load and prepare data
print("Loading data and creating features...")
print("This may take a few minutes for feature extraction...")

# Try to load pre-extracted features first
features_cache_path = 'cache/train_features.pkl'
if os.path.exists(features_cache_path):
    print("Loading pre-extracted features from cache...")
    train_df = pd.read_pickle(features_cache_path)
    print(f"Loaded cached features: {train_df.shape}")
else:
    # Extract features fresh
    train_data = load_train_data(TRAIN_PATH)
    print(f"Loaded {len(train_data)} battles")

    print("Creating features...")
    train_df = create_simple_features(train_data)
    print("Adding interaction features...")
    train_df = add_interaction_features(train_df)
    
    # Cache for future runs
    os.makedirs('cache', exist_ok=True)
    train_df.to_pickle(features_cache_path)
    print(f"Cached features for future runs: {features_cache_path}")

# Get all available features
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X_full = train_df[all_features]  # Keep as DataFrame to preserve feature names
y = train_df['player_won'].values

print(f"Total features available: {len(all_features)}")
print(f"Dataset shape: {X_full.shape}")

# Preprocessing pipeline
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define the stacking ensemble exactly as specified
stack_estimators = [
    ('logreg', LogisticRegression(random_state=42, solver='saga', max_iter=10000, penalty='elasticnet', C=0.0372, l1_ratio=0.321)),
    ('lgb', lgb.LGBMClassifier(n_estimators=565, learning_rate=0.0596, min_child_samples=21,
                               verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True,
                               reg_alpha=2.01, reg_lambda=2.58, min_split_gain=0.0169,
                               subsample=0.661, colsample_bytree=0.609, num_leaves=32, max_depth=4)),
    ('catboost', CatBoostClassifier(iterations=495, learning_rate=0.0373, depth=6,
                                    random_state=42, verbose=0, thread_count=4,
                                    l2_leaf_reg=2.56, bagging_temperature=1.40,
                                    random_strength=0.90)),
    ('gradientboost', GradientBoostingClassifier(n_estimators=400, learning_rate=0.06572929284732229,
                                       max_depth=3, max_features='sqrt', min_impurity_decrease=0.005,
                                       min_samples_leaf=2, min_samples_split=22,
                                       subsample=0.7238915822865458, random_state=42)),
    ('xgb', xgb.XGBClassifier(n_estimators=341, learning_rate=0.0324, eval_metric='logloss',
                              verbosity=0, random_state=42, n_jobs=1,
                              reg_alpha=1.67, reg_lambda=2.89, subsample=0.733, colsample_bytree=0.666,
                              max_depth=7, min_child_weight=13, gamma=0.0694,
                              device='cuda' if USE_GPU else 'cpu'))
]

def create_stacking_pipeline(selected_features):
    """Create a stacking pipeline with the given features"""
    stack_clf = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(random_state=42, solver='saga', max_iter=10000, 
                                         penalty='elasticnet', C=0.0372, l1_ratio=0.321),
        cv=3,
        n_jobs=1,
        passthrough=False
    )
    
    return Pipeline([
        ('pre', preprocessor),
        ('stack', stack_clf)
    ])

def evaluate_features(selected_features, cv_folds=3, verbose=False):
    """Evaluate a set of features using cross-validation"""
    if not selected_features:
        return 0.0
    
    # Filter features that exist in the dataset
    valid_features = [f for f in selected_features if f in all_features]
    if not valid_features:
        return 0.0
    
    X_subset = X_full[valid_features]  # Use DataFrame to preserve feature names
    
    try:
        pipeline = create_stacking_pipeline(valid_features)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, X_subset, y, cv=cv, scoring='roc_auc', n_jobs=1)
        score = np.mean(scores)
        
        if verbose:
            print(f"Features: {len(valid_features)}, ROC-AUC: {score:.4f} (±{np.std(scores):.4f})")
        
        return score
    except Exception as e:
        if verbose:
            print(f"Error evaluating features: {e}")
        return 0.0

def greedy_forward_selection(max_features=None, min_improvement=0.001, patience=10, start_with_top_features=True):
    """
    Greedy forward feature selection
    
    Args:
        max_features: Maximum number of features to select (None = no limit)
        min_improvement: Minimum improvement required to add a feature
        patience: Number of iterations without improvement before stopping
        start_with_top_features: Whether to prioritize top features from existing rankings
    """
    print("\nStarting greedy forward feature selection...")
    
    selected_features = []
    remaining_features = all_features.copy()
    
    # Optionally start with top features from existing feature importance
    if start_with_top_features:
        try:
            feature_importance_path = 'reports/feature_importances.csv'
            if os.path.exists(feature_importance_path):
                importance_df = pd.read_csv(feature_importance_path)
                if 'feature' in importance_df.columns and 'importance' in importance_df.columns:
                    # Sort features by importance and prioritize them
                    top_features = importance_df.sort_values('importance', ascending=False)['feature'].tolist()
                    # Reorder remaining_features to try important ones first
                    remaining_features = [f for f in top_features if f in remaining_features] + \
                                       [f for f in remaining_features if f not in top_features]
                    print(f"Prioritizing features based on existing importance rankings")
        except Exception as e:
            print(f"Could not load feature importance rankings: {e}")
    
    best_score = 0.0
    results = []
    no_improvement_count = 0
    
    # Evaluate baseline (no features)
    baseline_score = 0.0
    print(f"Baseline score: {baseline_score:.4f}")
    
    while remaining_features and (max_features is None or len(selected_features) < max_features):
        iteration = len(selected_features) + 1
        print(f"\nIteration {iteration}: Testing {len(remaining_features)} remaining features")
        
        best_feature = None
        best_iteration_score = best_score
        
        # For efficiency, test only top N remaining features per iteration if we have many
        features_to_test = remaining_features
        if len(remaining_features) > 50:
            # Test top 50 features per iteration to speed up process
            features_to_test = remaining_features[:50]
            print(f"Testing top {len(features_to_test)} features this iteration")
        
        # Test each remaining feature
        for feature in tqdm(features_to_test, desc=f"Iteration {iteration}"):
            candidate_features = selected_features + [feature]
            score = evaluate_features(candidate_features, cv_folds=3)
            
            if score > best_iteration_score:
                best_iteration_score = score
                best_feature = feature
        
        # Check if we found an improvement
        improvement = best_iteration_score - best_score
        
        if improvement >= min_improvement and best_feature is not None:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
            best_score = best_iteration_score
            no_improvement_count = 0
            
            result = {
                'iteration': iteration,
                'feature_added': best_feature,
                'total_features': len(selected_features),
                'roc_auc': best_score,
                'improvement': improvement,
                'selected_features': selected_features.copy()
            }
            results.append(result)
            
            print(f"✓ Added '{best_feature}' (ROC-AUC: {best_score:.4f}, +{improvement:.4f})")
            
            # Save intermediate results
            intermediate_path = os.path.join(OUTPUT_DIR, f'stacking_greedy_selection_iter_{iteration}.json')
            with open(intermediate_path, 'w') as f:
                json.dump(result, f, indent=2)
            
        else:
            no_improvement_count += 1
            print(f"✗ No improvement found (best: {best_iteration_score:.4f}, current: {best_score:.4f})")
            
            if no_improvement_count >= patience:
                print(f"\nStopping early: no improvement for {patience} iterations")
                break
    
    return selected_features, results

def backward_elimination(start_features, min_features=10, min_improvement=0.001):
    """
    Backward elimination starting from a set of features
    """
    print(f"\nStarting backward elimination from {len(start_features)} features...")
    
    current_features = start_features.copy()
    best_score = evaluate_features(current_features, cv_folds=5, verbose=True)
    results = []
    
    while len(current_features) > min_features:
        iteration = len(start_features) - len(current_features) + 1
        print(f"\nBackward iteration {iteration}: Testing removal of {len(current_features)} features")
        
        best_feature_to_remove = None
        best_iteration_score = 0.0
        
        # Test removing each feature
        for feature in tqdm(current_features, desc=f"Backward {iteration}"):
            candidate_features = [f for f in current_features if f != feature]
            score = evaluate_features(candidate_features, cv_folds=3)
            
            if score > best_iteration_score:
                best_iteration_score = score
                best_feature_to_remove = feature
        
        # Check if removing a feature improves performance
        improvement = best_iteration_score - best_score
        
        if improvement >= min_improvement and best_feature_to_remove is not None:
            current_features.remove(best_feature_to_remove)
            best_score = best_iteration_score
            
            result = {
                'iteration': iteration,
                'feature_removed': best_feature_to_remove,
                'total_features': len(current_features),
                'roc_auc': best_score,
                'improvement': improvement,
                'remaining_features': current_features.copy()
            }
            results.append(result)
            
            print(f"✓ Removed '{best_feature_to_remove}' (ROC-AUC: {best_score:.4f}, +{improvement:.4f})")
        else:
            print(f"✗ No improvement from removing features (best: {best_iteration_score:.4f}, current: {best_score:.4f})")
            break
    
    return current_features, results

def main():
    print("="*70)
    print("GREEDY FEATURE SELECTION FOR STACKING ENSEMBLE")
    print("="*70)
    
    # Step 1: Forward Selection
    print(f"\nStep 1: Forward Selection")
    print(f"Starting with {len(all_features)} features")
    
    selected_features, forward_results = greedy_forward_selection(
        max_features=100,  # More conservative limit 
        min_improvement=0.001,  # Reasonable improvement threshold
        patience=10,  # Reasonable patience
        start_with_top_features=True  # Use existing feature rankings to speed up
    )
    
    print(f"\nForward selection complete!")
    print(f"Selected {len(selected_features)} features")
    print(f"Final ROC-AUC: {forward_results[-1]['roc_auc']:.4f}" if forward_results else "No features selected")
    
    # Step 2: Backward Elimination (optional refinement)
    if len(selected_features) > 20:  # Only if we have enough features
        print(f"\nStep 2: Backward Elimination (refinement)")
        refined_features, backward_results = backward_elimination(
            selected_features,
            min_features=max(10, len(selected_features) // 4),  # Keep at least 25% of features
            min_improvement=0.0001
        )
        
        final_features = refined_features
        final_score = evaluate_features(final_features, cv_folds=5, verbose=True)
        
        print(f"\nBackward elimination complete!")
        print(f"Final feature count: {len(final_features)}")
        print(f"Final ROC-AUC: {final_score:.4f}")
    else:
        final_features = selected_features
        final_score = forward_results[-1]['roc_auc'] if forward_results else 0.0
        backward_results = []
    
    # Save comprehensive results
    final_results = {
        'total_original_features': len(all_features),
        'final_selected_features': final_features,
        'final_feature_count': len(final_features),
        'final_roc_auc': final_score,
        'forward_selection_results': forward_results,
        'backward_elimination_results': backward_results,
        'feature_ranking': {feature: idx for idx, feature in enumerate(final_features)}
    }
    
    # Save results
    results_path = os.path.join(OUTPUT_DIR, 'stacking_greedy_selection_final.json')
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    # Save feature list in the same format as other feature selection methods
    feature_rankings_path = os.path.join(OUTPUT_DIR, 'stacking_feature_rankings.csv')
    rankings_df = pd.DataFrame({
        'feature': final_features,
        'ranking': range(1, len(final_features) + 1),
        'selected': [True] * len(final_features),
        'roc_auc_contribution': [final_score] * len(final_features)  # Placeholder
    })
    rankings_df.to_csv(feature_rankings_path, index=False)
    
    # Save the best stacking model with selected features
    print(f"\nTraining final stacking model with {len(final_features)} selected features...")
    X_final = X_full[final_features]  # Use DataFrame to preserve feature names
    
    final_pipeline = create_stacking_pipeline(final_features)
    final_pipeline.fit(X_final, y)
    
    model_path = os.path.join(OUTPUT_DIR, 'stacking_greedy_selected.joblib')
    joblib.dump(final_pipeline, model_path)
    
    features_path = os.path.join(OUTPUT_DIR, 'stacking_greedy_selected_features.joblib')
    joblib.dump(final_features, features_path)
    
    print(f"\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"Original features: {len(all_features)}")
    print(f"Selected features: {len(final_features)}")
    print(f"Feature reduction: {((len(all_features) - len(final_features)) / len(all_features) * 100):.1f}%")
    print(f"Final ROC-AUC: {final_score:.4f}")
    print(f"\nFiles saved:")
    print(f"- Results: {results_path}")
    print(f"- Rankings: {feature_rankings_path}")
    print(f"- Model: {model_path}")
    print(f"- Features: {features_path}")
    
    # Show top 20 selected features
    print(f"\nTop 20 selected features:")
    for i, feature in enumerate(final_features[:20], 1):
        print(f"{i:2d}. {feature}")
    
    if len(final_features) > 20:
        print(f"... and {len(final_features) - 20} more features")

if __name__ == '__main__':
    main()