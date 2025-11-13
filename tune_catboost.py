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
from catboost import CatBoostClassifier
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
        # Default to CatBoost
        classifier = CatBoostClassifier(random_state=42, verbose=False, thread_count=-1)
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='catboost'):
    """Get parameter distributions for CatBoost with enhanced ranges for aggressive tuning."""
    if classifier_name.lower() in ['catboost', 'cat']:
        from scipy.stats import uniform, randint
        
        param_dist = {
            # Core boosting parameters - use continuous distributions to avoid grid explosion
            'clf__iterations': randint(500, 3001),  # 500-3000
            'clf__learning_rate': uniform(0.01, 0.29),  # 0.01-0.3
            
            # Tree structure - use continuous for better coverage
            'clf__depth': randint(4, 11),  # 4-10
            'clf__l2_leaf_reg': uniform(1.0, 9.0),  # 1.0-10.0
            
            # Regularization - continuous distributions for smooth exploration
            'clf__random_strength': uniform(0.0, 10.0),  # 0.0-10.0
            'clf__bagging_temperature': uniform(0.0, 1.0),  # 0.0-1.0
            
            # Sampling - continuous for fine-tuning
            'clf__subsample': uniform(0.6, 0.4),  # 0.6-1.0
            'clf__colsample_bylevel': uniform(0.6, 0.4),  # 0.6-1.0
            
            # Advanced options specific to CatBoost
            'clf__border_count': randint(32, 256),  # 32-255
            'clf__min_data_in_leaf': randint(1, 21),  # 1-20
            'clf__max_leaves': randint(16, 65),  # 16-64
            'clf__grow_policy': ['SymmetricTree', 'Depthwise', 'Lossguide'],
            'clf__bootstrap_type': ['Bayesian', 'Bernoulli', 'MVS'],
            
            # Feature interaction and penalty
            'clf__feature_border_type': ['Uniform', 'GreedyLogSum', 'MaxLogSum'],
            'clf__leaf_estimation_method': ['Newton', 'Gradient'],
            'clf__score_function': ['Cosine', 'L2'],
        }
        n_iter = 120  # Reduced due to categorical parameters
        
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
        print("⚠️  Dataset is imbalanced - CatBoost handles this automatically")
    else:
        print("✅ Dataset is relatively balanced")
    
    return {
        'class_distribution': {str(cls): int(count) for cls, count in zip(unique, counts)},
        'imbalance_ratio': float(imbalance_ratio),
        'is_imbalanced': imbalance_ratio > 1.5
    }

def main(classifier_name='catboost'):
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
    
    # Create train/validation split for hyperparameter tuning
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f'\nValidation split:')
    print(f'- Training set: {len(X_train)} samples')
    print(f'- Validation set: {len(X_val)} samples')
    
    # Combine train and validation sets for RandomizedSearchCV with PredefinedSplit
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.hstack([y_train, y_val])
    
    # Create test fold indices: -1 for training, 0 for validation
    test_fold = np.hstack([-np.ones(len(X_train)), np.zeros(len(X_val))])
    ps = PredefinedSplit(test_fold)
    
    # Build pipeline with CatBoost
    classifier = CatBoostClassifier(random_state=42, verbose=False, thread_count=-1)
    pipe = build_pipeline(classifier)
    
    # Get parameter distributions
    param_dist, n_iter = get_param_distributions(classifier_name)
    
    print(f'\nParameter search configuration:')
    print(f'- Search iterations: {n_iter}')
    print(f'- Validation strategy: Hold-out validation set')
    print(f'- Scoring metric: accuracy')
    print(f'- Note: CatBoost handles categorical features and missing values naturally')
    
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
    print(f'Best Validation Accuracy: {best:.6f}')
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
    
    # CatBoost specific insights
    print(f'\n=== CatBoost Specific Insights ===')
    
    # Analyze tree complexity
    best_depth = best_params.get('clf__depth', 6)
    best_iterations = best_params.get('clf__iterations', 500)
    best_l2_leaf_reg = best_params.get('clf__l2_leaf_reg', 3.0)
    best_min_data_in_leaf = best_params.get('clf__min_data_in_leaf', 1)
    best_max_leaves = best_params.get('clf__max_leaves', 31)
    print(f'Model complexity:')
    print(f'  Iterations: {best_iterations}')
    print(f'  Max depth: {best_depth}')
    print(f'  L2 leaf reg: {best_l2_leaf_reg}')
    print(f'  Min data in leaf: {best_min_data_in_leaf}')
    print(f'  Max leaves: {best_max_leaves}')
    
    # Analyze regularization and randomization
    reg_alpha = best_params.get('clf__reg_alpha', 0.0)
    random_strength = best_params.get('clf__random_strength', 1.0)
    bagging_temperature = best_params.get('clf__bagging_temperature', 1.0)
    border_count = best_params.get('clf__border_count', 254)
    print(f'Regularization and randomization:')
    print(f'  Alpha regularization: {reg_alpha}')
    print(f'  Random strength: {random_strength}')
    print(f'  Bagging temperature: {bagging_temperature}')
    print(f'  Border count: {border_count}')
    
    # Analyze sampling and features
    subsample = best_params.get('clf__subsample', 0.8)
    colsample_bylevel = best_params.get('clf__colsample_bylevel', 1.0)
    rsm = best_params.get('clf__rsm', 1.0)
    bootstrap_type = best_params.get('clf__bootstrap_type', 'MVS')
    grow_policy = best_params.get('clf__grow_policy', 'SymmetricTree')
    print(f'Sampling and tree growing:')
    print(f'  Row sampling: {subsample}')
    print(f'  Feature sampling by level: {colsample_bylevel}')
    print(f'  Random subspace method: {rsm}')
    print(f'  Bootstrap type: {bootstrap_type}')
    print(f'  Grow policy: {grow_policy}')
    
    # Advanced CatBoost features
    feature_border_type = best_params.get('clf__feature_border_type', 'GreedyLogSum')
    leaf_estimation_method = best_params.get('clf__leaf_estimation_method', 'Newton')
    score_function = best_params.get('clf__score_function', 'Cosine')
    print(f'Advanced features:')
    print(f'  Feature border type: {feature_border_type}')
    print(f'  Leaf estimation method: {leaf_estimation_method}')
    print(f'  Score function: {score_function}')
    
    # Learning configuration
    learning_rate = best_params.get('clf__learning_rate', 0.1)
    print(f'Learning configuration:')
    print(f'  Learning rate: {learning_rate}')
    print(f'  Total iterations: {best_iterations}')
    
    # Performance indicators
    complexity_score = best_depth * best_iterations / 1000  # Rough complexity metric
    regularization_strength = reg_alpha + best_l2_leaf_reg + random_strength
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
            'validation_strategy': 'hold_out_validation_set',
            'validation_split_size': 0.2,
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
        'catboost_insights': {
            'model_complexity': {
                'iterations': int(best_iterations),
                'max_depth': int(best_depth),
                'l2_leaf_reg': float(best_l2_leaf_reg),
                'min_data_in_leaf': int(best_min_data_in_leaf),
                'max_leaves': int(best_max_leaves),
                'complexity_score': float(complexity_score)
            },
            'regularization': {
                'reg_alpha': float(reg_alpha),
                'random_strength': float(random_strength),
                'bagging_temperature': float(bagging_temperature),
                'border_count': int(border_count),
                'total_strength': float(regularization_strength)
            },
            'sampling': {
                'row_sampling': float(subsample),
                'feature_sampling_bylevel': float(colsample_bylevel),
                'random_subspace_method': float(rsm),
                'bootstrap_type': str(bootstrap_type),
                'grow_policy': str(grow_policy)
            },
            'advanced_features': {
                'feature_border_type': str(feature_border_type),
                'leaf_estimation_method': str(leaf_estimation_method),
                'score_function': str(score_function)
            },
            'learning': {
                'learning_rate': float(learning_rate),
                'total_iterations': int(best_iterations)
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
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'catboost'
    main(classifier_name)