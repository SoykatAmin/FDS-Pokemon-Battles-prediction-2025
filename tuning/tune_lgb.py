import os
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
import lightgbm as lgb
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
OUT_DIR = 'tuning'
FEATURE_RANKINGS_PATH = os.path.join('reports', 'greedy_features', 'feature_importance_rankings.csv')
os.makedirs(OUT_DIR, exist_ok=True)

def load_selected_features():
    """Load feature names from the feature importance rankings CSV."""
    try:
        rankings_df = pd.read_csv(FEATURE_RANKINGS_PATH)
        selected_features = rankings_df['feature'].tolist()
        print(f"Loaded {len(selected_features)} features from {FEATURE_RANKINGS_PATH}")
        return selected_features
    except Exception as e:
        print(f"Warning: Could not load features from {FEATURE_RANKINGS_PATH}: {e}")
        print("Falling back to generating all features")
        return None

def build_pipeline(classifier=None):
    """Build a flexible pipeline that can work with different classifiers."""
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]) 
    
    if classifier is None:
        # Default to LightGBM
        classifier = lgb.LGBMClassifier(random_state=42, verbosity=-1, n_jobs=-1, force_col_wise=True)
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='lgb'):
    """Get parameter distributions for LightGBM with enhanced ranges for aggressive tuning."""
    if classifier_name.lower() in ['lgb', 'lightgbm']:
        from scipy.stats import uniform, randint
        
        param_dist = {
            # Core boosting parameters - use continuous distributions to avoid grid explosion
            'clf__n_estimators': randint(1000, 6001),  # 1000-6000
            'clf__learning_rate': uniform(0.01, 0.07),  # 0.01-0.08
            
            # Tree structure - use continuous for better coverage
            'clf__num_leaves': randint(63, 256),  # 63-255
            'clf__max_depth': randint(8, 16),  # 8-15
            
            # Regularization - continuous distributions for smooth exploration
            'clf__min_child_samples': randint(10, 101),  # 10-100
            'clf__min_child_weight': uniform(0.001, 4.999),  # 0.001-5.0
            'clf__min_split_gain': uniform(0.0, 0.5),  # 0.0-0.5
            
            # L1/L2 regularization - log uniform for better low-value exploration
            'clf__reg_alpha': uniform(0.0, 5.0),  # 0.0-5.0
            'clf__reg_lambda': uniform(0.0, 5.0),  # 0.0-5.0
            
            # Sampling - continuous for fine-tuning
            'clf__feature_fraction': uniform(0.7, 0.3),  # 0.7-1.0
            'clf__subsample': uniform(0.7, 0.3),  # 0.7-1.0
            'clf__subsample_freq': randint(1, 8),  # 1-7
            
            # Binning - reasonable range to avoid overflow
            'clf__max_bin': randint(127, 512),  # 127-511
            
            # Advanced options - categorical
            'clf__extra_trees': [True, False],
            'clf__class_weight': [None, 'balanced'],
        }
        n_iter = 150  # Reduced to be safe with continuous distributions
        
    else:
        raise ValueError(f"Unsupported classifier: {classifier_name}")
    
    return param_dist, n_iter

def check_class_imbalance(y):
    """Check and report class distribution."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    print("\n=== Class Distribution ===")
    for cls, count in zip(unique, counts):
        percentage = (count / total) * 100
        print(f"Class {cls}: {count} samples ({percentage:.2f}%)")
    
    # Calculate imbalance ratio
    min_count = min(counts)
    max_count = max(counts)
    imbalance_ratio = max_count / min_count
    
    print(f"Imbalance ratio: {imbalance_ratio:.2f}")
    if imbalance_ratio > 1.5:
        print("⚠️  Dataset is imbalanced - consider using class_weight='balanced'")
    else:
        print("✅ Dataset is relatively balanced")
    
    return {
        'class_distribution': {str(cls): int(count) for cls, count in zip(unique, counts)},
        'imbalance_ratio': float(imbalance_ratio),
        'is_imbalanced': imbalance_ratio > 1.5
    }

def main(classifier_name='lgb'):
    start_time = time.time()
    print(f'=== Starting Hyperparameter Tuning for {classifier_name.upper()} ===')
    print(f'Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    print('Loading and building features...')
    train_data = load_train_data(TRAIN_PATH)
    df = create_simple_features(train_data)
    # keep interaction features enabled (they helped before)
    df = add_interaction_features(df)
    
    # Load selected features from rankings file
    selected_feature_names = load_selected_features()
    missing_features = []  # Initialize to avoid scope issues
    
    if selected_feature_names is not None:
        # Filter to only use features from rankings file
        available_features = [c for c in df.columns if c not in ['battle_id', 'player_won']]
        feature_cols = [f for f in selected_feature_names if f in available_features]
        missing_features = [f for f in selected_feature_names if f not in available_features]
        
        print(f"\n=== Feature Selection from Rankings ===")
        print(f"Features in rankings file: {len(selected_feature_names)}")
        print(f"Features available in dataset: {len(available_features)}")
        print(f"Features selected for training: {len(feature_cols)}")
        print(f"Missing features: {len(missing_features)}")
        
        if missing_features:
            print(f"\nMissing features: {missing_features[:10]}{'...' if len(missing_features) > 10 else ''}")
    else:
        # Fallback to all features
        feature_cols = [c for c in df.columns if c not in ['battle_id', 'player_won']]
        print(f"\nUsing all available features: {len(feature_cols)}")
    
    X = df[feature_cols].values
    y = df['player_won'].values
    
    print(f'Dataset size: {len(df)} samples')
    print(f'Feature count: {len(feature_cols)} features')
    
    # Check class imbalance
    class_info = check_class_imbalance(y)
    
    # Build pipeline with LightGBM
    classifier = lgb.LGBMClassifier(random_state=42, verbosity=-1, n_jobs=-1, force_col_wise=True)
    pipe = build_pipeline(classifier)
    
    # Get parameter distributions
    param_dist, n_iter = get_param_distributions(classifier_name)
    
    print(f'\nParameter search configuration:')
    print(f'- Search iterations: {n_iter}')
    print(f'- Cross-validation folds: 5')
    print(f'- Scoring metric: roc_auc')
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, scoring='roc_auc',
                            n_jobs=-1, cv=cv, random_state=42, verbose=2, return_train_score=True)
    
    print(f'\nStarting randomized search for {classifier_name}...')
    rs.fit(X, y)
    
    end_time = time.time()
    training_time = end_time - start_time
    
    best = rs.best_score_
    best_params = rs.best_params_
    print(f'\n=== Results ===')
    print(f'Best CV ROC-AUC: {best:.6f}')
    print(f'Training time: {training_time:.2f} seconds')
    print('Best params:')
    for param, value in best_params.items():
        print(f'  {param}: {value}')
    
    # Extract insights automatically
    print(f'\n=== Automatic Insights ===')
    cv_results = rs.cv_results_
    
    # Find performance statistics
    scores = cv_results['mean_test_score']
    print(f'Score distribution:')
    print(f'  Mean: {np.mean(scores):.6f}')
    print(f'  Std:  {np.std(scores):.6f}')
    print(f'  Min:  {np.min(scores):.6f}')
    print(f'  Max:  {np.max(scores):.6f}')
    
    # Check if class balancing helped
    if 'clf__class_weight' in cv_results['params'][0]:
        balanced_mask = np.array([p.get('clf__class_weight') == 'balanced' for p in cv_results['params']])
        if np.any(balanced_mask) and np.any(~balanced_mask):
            balanced_scores = scores[balanced_mask]
            unbalanced_scores = scores[~balanced_mask]
            print(f'\nClass weight impact:')
            print(f'  Balanced mean:   {np.mean(balanced_scores):.6f}')
            print(f'  Unbalanced mean: {np.mean(unbalanced_scores):.6f}')
            if np.mean(balanced_scores) > np.mean(unbalanced_scores):
                print('  ✅ Class balancing improved performance')
            else:
                print('  ❌ Class balancing did not improve performance')
    
    # LightGBM specific insights
    print(f'\n=== LightGBM Specific Insights ===')
    
    # Analyze tree complexity
    best_depth = best_params.get('clf__max_depth', 8)
    best_leaves = best_params.get('clf__num_leaves', 63)
    best_estimators = best_params.get('clf__n_estimators', 1000)
    print(f'Model complexity:')
    print(f'  Estimators: {best_estimators}')
    print(f'  Max depth: {best_depth}')
    print(f'  Num leaves: {best_leaves}')
    
    # Analyze regularization
    reg_alpha = best_params.get('clf__reg_alpha', 0.0)
    reg_lambda = best_params.get('clf__reg_lambda', 0.0)
    min_child_weight = best_params.get('clf__min_child_weight', 1.0)
    min_split_gain = best_params.get('clf__min_split_gain', 0.0)
    print(f'Regularization:')
    print(f'  L1 (alpha): {reg_alpha}')
    print(f'  L2 (lambda): {reg_lambda}')
    print(f'  Min child weight: {min_child_weight}')
    print(f'  Min split gain: {min_split_gain}')
    
    # Analyze sampling and features
    feature_fraction = best_params.get('clf__feature_fraction', 1.0)
    subsample = best_params.get('clf__subsample', 1.0)
    subsample_freq = best_params.get('clf__subsample_freq', 1)
    max_bin = best_params.get('clf__max_bin', 255)
    extra_trees = best_params.get('clf__extra_trees', False)
    print(f'Sampling and features:')
    print(f'  Feature fraction: {feature_fraction}')
    print(f'  Row sampling: {subsample}')
    print(f'  Sampling frequency: {subsample_freq}')
    print(f'  Max bins: {max_bin}')
    print(f'  Extra trees: {extra_trees}')
    
    # Learning configuration
    learning_rate = best_params.get('clf__learning_rate', 0.05)
    print(f'Learning configuration:')
    print(f'  Learning rate: {learning_rate}')
    print(f'  Total boost rounds: {best_estimators}')
    
    # Performance indicators
    complexity_score = best_leaves * best_depth * best_estimators / 1000000  # Rough complexity metric
    regularization_strength = reg_alpha + reg_lambda + min_split_gain + min_child_weight
    print(f'Model characteristics:')
    print(f'  Complexity score: {complexity_score:.3f}')
    print(f'  Regularization strength: {regularization_strength:.3f}')
    
    # Prepare comprehensive output
    out = {
        'experiment_info': {
            'timestamp': datetime.now().isoformat(),
            'classifier': classifier_name,
            'dataset_size': int(len(df)),
            'feature_count': int(len(feature_cols)),
            'training_time_seconds': float(training_time),
            'n_iter_searched': int(n_iter),
            'cv_folds': 5
        },
        'class_distribution': {
            'class_distribution': {str(k): int(v) for k, v in class_info['class_distribution'].items()},
            'imbalance_ratio': float(class_info['imbalance_ratio']),
            'is_imbalanced': bool(class_info['is_imbalanced'])
        },
        'best_performance': {
            'best_score': float(best),
            'best_params': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in best_params.items()}
        },
        'score_statistics': {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        },
        'lgb_insights': {
            'model_complexity': {
                'n_estimators': int(best_estimators),
                'max_depth': int(best_depth),
                'num_leaves': int(best_leaves),
                'complexity_score': float(complexity_score)
            },
            'regularization': {
                'l1_alpha': float(reg_alpha),
                'l2_lambda': float(reg_lambda),
                'min_child_weight': float(min_child_weight),
                'min_split_gain': float(min_split_gain),
                'total_strength': float(regularization_strength)
            },
            'sampling': {
                'feature_fraction': float(feature_fraction),
                'row_sampling': float(subsample),
                'sampling_frequency': int(subsample_freq),
                'max_bins': int(max_bin),
                'extra_trees': bool(extra_trees)
            },
            'learning': {
                'learning_rate': float(learning_rate),
                'total_rounds': int(best_estimators)
            }
        }
    }
    
    # Save results with enhanced filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUT_DIR, f'{classifier_name}_tuning_results_{timestamp}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nResults saved to {out_path}')

    # Also save as the main results file for dynamic loading
    main_out_path = os.path.join(OUT_DIR, f'{classifier_name}_tuning_results.json')
    with open(main_out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Main results file updated: {main_out_path}')

    # Also write full cv results to CSV for inspection
    try:
        cvres = pd.DataFrame(rs.cv_results_)
        cvres_path = os.path.join(OUT_DIR, f'{classifier_name}_cv_results_{timestamp}.csv')
        cvres.to_csv(cvres_path, index=False)
        print(f'Full CV results saved to {cvres_path}')
        
        # Save feature names for reference
        feature_info = {
            'feature_count': int(len(feature_cols)),
            'feature_names': list(feature_cols),
            'feature_source': 'feature_importance_rankings.csv' if selected_feature_names is not None else 'all_generated_features',
            'missing_features': list(missing_features)
        }
        feature_path = os.path.join(OUT_DIR, f'{classifier_name}_features_{timestamp}.json')
        with open(feature_path, 'w') as f:
            json.dump(feature_info, f, indent=2)
        print(f'Feature information saved to {feature_path}')
        
    except Exception as e:
        print(f'Warning: Could not save additional files: {e}')

if __name__ == '__main__':
    import sys
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'lgb'
    main(classifier_name)