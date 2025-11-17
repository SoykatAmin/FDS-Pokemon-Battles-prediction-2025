import os
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split, PredefinedSplit
from sklearn.metrics import accuracy_score
import xgboost as xgb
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
        # Default to XGBoost
        classifier = xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss')
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='xgb'):
    """Get parameter distributions for XGBoost with enhanced ranges for aggressive tuning."""
    if classifier_name.lower() in ['xgb', 'xgboost']:
        from scipy.stats import uniform, randint
        
        param_dist = {
            # Core boosting parameters - use continuous distributions to avoid grid explosion
            'clf__n_estimators': randint(500, 3001),  # 500-3000
            'clf__learning_rate': uniform(0.01, 0.29),  # 0.01-0.3
            
            # Tree structure - use continuous for better coverage
            'clf__max_depth': randint(3, 16),  # 3-15
            'clf__min_child_weight': randint(1, 11),  # 1-10
            
            # Regularization - continuous distributions for smooth exploration
            'clf__reg_alpha': uniform(0.0, 10.0),  # 0.0-10.0
            'clf__reg_lambda': uniform(0.0, 10.0),  # 0.0-10.0
            'clf__gamma': uniform(0.0, 5.0),  # 0.0-5.0
            
            # Sampling - continuous for fine-tuning
            'clf__subsample': uniform(0.6, 0.4),  # 0.6-1.0
            'clf__colsample_bytree': uniform(0.6, 0.4),  # 0.6-1.0
            'clf__colsample_bylevel': uniform(0.6, 0.4),  # 0.6-1.0
            'clf__colsample_bynode': uniform(0.6, 0.4),  # 0.6-1.0
            
            # Advanced options
            'clf__max_delta_step': randint(0, 11),  # 0-10
            'clf__scale_pos_weight': uniform(0.5, 2.0),  # 0.5-2.5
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
        print("⚠️  Dataset is imbalanced - consider using scale_pos_weight")
    else:
        print("✅ Dataset is relatively balanced")
    
    return {
        'class_distribution': {str(cls): int(count) for cls, count in zip(unique, counts)},
        'imbalance_ratio': float(imbalance_ratio),
        'is_imbalanced': imbalance_ratio > 1.5
    }

def main(classifier_name='xgb'):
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
    
    # Create stratified split for first fold validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(cv.split(X, y))  # Get first fold indices
    
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    print(f'\nFirst fold validation split:')
    print(f'- Training set: {len(X_train)} samples')
    print(f'- Validation set: {len(X_val)} samples')
    
    # Combine train and validation sets for RandomizedSearchCV with PredefinedSplit
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    # Create test fold indices: -1 for training, 0 for validation
    test_fold = np.hstack([-np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    
    # Build pipeline with XGBoost
    classifier = xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss')
    pipe = build_pipeline(classifier)
    
    # Get parameter distributions
    param_dist, n_iter = get_param_distributions(classifier_name)
    
    print(f'\nParameter search configuration:')
    print(f'- Search iterations: {n_iter}')
    print(f'- Validation strategy: First fold only')
    print(f'- Scoring metric: accuracy')
    
    rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=n_iter, scoring='accuracy',
                            n_jobs=-1, cv=ps, random_state=42, verbose=2, return_train_score=True)
    
    print(f'\nStarting randomized search for {classifier_name}...')
    rs.fit(X_combined, y_combined)
    
    # Calculate final accuracy on validation set with best model
    final_accuracy = rs.best_estimator_.fit(X_train, y_train).score(X_val, y_val)
    
    end_time = time.time()
    training_time = end_time - start_time
    
    best = rs.best_score_
    best_params = rs.best_params_
    print(f'\n=== Results ===')
    print(f'Best First Fold Accuracy: {best:.6f}')
    print(f'Final Validation Accuracy: {final_accuracy:.6f}')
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
    
    # XGBoost specific insights
    print(f'\n=== XGBoost Specific Insights ===')
    
    # Analyze tree complexity
    best_depth = best_params.get('clf__max_depth', 6)
    best_estimators = best_params.get('clf__n_estimators', 500)
    best_min_child_weight = best_params.get('clf__min_child_weight', 1)
    print(f'Model complexity:')
    print(f'  Estimators: {best_estimators}')
    print(f'  Max depth: {best_depth}')
    print(f'  Min child weight: {best_min_child_weight}')
    
    # Analyze regularization
    reg_alpha = best_params.get('clf__reg_alpha', 0.0)
    reg_lambda = best_params.get('clf__reg_lambda', 0.0)
    gamma = best_params.get('clf__gamma', 0.0)
    max_delta_step = best_params.get('clf__max_delta_step', 0)
    print(f'Regularization:')
    print(f'  L1 (alpha): {reg_alpha}')
    print(f'  L2 (lambda): {reg_lambda}')
    print(f'  Gamma: {gamma}')
    print(f'  Max delta step: {max_delta_step}')
    
    # Analyze sampling and features
    subsample = best_params.get('clf__subsample', 1.0)
    colsample_bytree = best_params.get('clf__colsample_bytree', 1.0)
    colsample_bylevel = best_params.get('clf__colsample_bylevel', 1.0)
    colsample_bynode = best_params.get('clf__colsample_bynode', 1.0)
    scale_pos_weight = best_params.get('clf__scale_pos_weight', 1.0)
    print(f'Sampling and features:')
    print(f'  Row sampling: {subsample}')
    print(f'  Feature sampling by tree: {colsample_bytree}')
    print(f'  Feature sampling by level: {colsample_bylevel}')
    print(f'  Feature sampling by node: {colsample_bynode}')
    print(f'  Scale pos weight: {scale_pos_weight}')
    
    # Learning configuration
    learning_rate = best_params.get('clf__learning_rate', 0.1)
    print(f'Learning configuration:')
    print(f'  Learning rate: {learning_rate}')
    print(f'  Total boost rounds: {best_estimators}')
    
    # Performance indicators
    complexity_score = best_depth * best_estimators / 1000  # Rough complexity metric
    regularization_strength = reg_alpha + reg_lambda + gamma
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
            'validation_strategy': 'first_fold_only',
            'training_set_size': int(len(X_train)),
            'validation_set_size': int(len(X_val))
        },
        'class_distribution': {
            'class_distribution': {str(k): int(v) for k, v in class_info['class_distribution'].items()},
            'imbalance_ratio': float(class_info['imbalance_ratio']),
            'is_imbalanced': bool(class_info['is_imbalanced'])
        },
        'best_performance': {
            'best_score': float(best),
            'final_validation_accuracy': float(final_accuracy),
            'best_params': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in best_params.items()}
        },
        'score_statistics': {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        },
        'xgb_insights': {
            'model_complexity': {
                'n_estimators': int(best_estimators),
                'max_depth': int(best_depth),
                'min_child_weight': float(best_min_child_weight),
                'complexity_score': float(complexity_score)
            },
            'regularization': {
                'l1_alpha': float(reg_alpha),
                'l2_lambda': float(reg_lambda),
                'gamma': float(gamma),
                'max_delta_step': int(max_delta_step),
                'total_strength': float(regularization_strength)
            },
            'sampling': {
                'row_sampling': float(subsample),
                'feature_sampling_bytree': float(colsample_bytree),
                'feature_sampling_bylevel': float(colsample_bylevel),
                'feature_sampling_bynode': float(colsample_bynode),
                'scale_pos_weight': float(scale_pos_weight)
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
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'xgb'
    main(classifier_name)