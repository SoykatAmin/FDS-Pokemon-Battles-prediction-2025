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
from sklearn.ensemble import GradientBoostingClassifier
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
        # Default to GradientBoosting
        classifier = GradientBoostingClassifier(random_state=42)
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='gradientboosting'):
    """Get parameter distributions for GradientBoosting with enhanced ranges for aggressive tuning."""
    if classifier_name.lower() in ['gradientboosting', 'gb', 'gbm']:
        from scipy.stats import uniform, randint
        
        param_dist = {
            # Core boosting parameters - use continuous distributions to avoid grid explosion
            'clf__n_estimators': randint(100, 2001),  # 100-2000
            'clf__learning_rate': uniform(0.01, 0.49),  # 0.01-0.5
            
            # Tree structure - use continuous for better coverage
            'clf__max_depth': randint(3, 16),  # 3-15
            'clf__min_samples_split': randint(2, 21),  # 2-20
            'clf__min_samples_leaf': randint(1, 21),  # 1-20
            'clf__min_weight_fraction_leaf': uniform(0.0, 0.2),  # 0.0-0.2
            'clf__min_impurity_decrease': uniform(0.0, 0.1),  # 0.0-0.1
            
            # Regularization and complexity control
            'clf__subsample': uniform(0.6, 0.4),  # 0.6-1.0
            'clf__max_features': ['sqrt', 'log2', None, 0.5, 0.7, 0.9],  # Different feature selection strategies
            'clf__max_leaf_nodes': [None] + list(range(10, 101, 10)),  # None or 10-100
            
            # Advanced options
            'clf__loss': ['log_loss', 'exponential'],  # Different loss functions
            'clf__criterion': ['friedman_mse', 'squared_error'],  # Different splitting criteria
            'clf__validation_fraction': uniform(0.1, 0.15),  # 0.1-0.25 for early stopping if used
            'clf__n_iter_no_change': randint(5, 21),  # 5-20 for early stopping patience
            'clf__tol': uniform(1e-5, 1e-3),  # 1e-5 to 1e-2 tolerance for early stopping
        }
        n_iter = 100  # Reduced due to computational cost of sklearn GBM
        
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
        print("⚠️  Dataset is imbalanced - consider using sample weights")
    else:
        print("✅ Dataset is relatively balanced")
    
    return {
        'class_distribution': {str(cls): int(count) for cls, count in zip(unique, counts)},
        'imbalance_ratio': float(imbalance_ratio),
        'is_imbalanced': imbalance_ratio > 1.5
    }

def main(classifier_name='gradientboosting'):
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
    
    # Build pipeline with GradientBoosting
    classifier = GradientBoostingClassifier(random_state=42)
    pipe = build_pipeline(classifier)
    
    # Get parameter distributions
    param_dist, n_iter = get_param_distributions(classifier_name)
    
    print(f'\nParameter search configuration:')
    print(f'- Search iterations: {n_iter}')
    print(f'- Validation strategy: Hold-out validation set')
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
    
    # GradientBoosting specific insights
    print(f'\n=== GradientBoosting Specific Insights ===')
    
    # Analyze tree complexity
    best_depth = best_params.get('clf__max_depth', 3)
    best_estimators = best_params.get('clf__n_estimators', 100)
    best_min_samples_split = best_params.get('clf__min_samples_split', 2)
    best_min_samples_leaf = best_params.get('clf__min_samples_leaf', 1)
    best_max_features = best_params.get('clf__max_features', None)
    best_max_leaf_nodes = best_params.get('clf__max_leaf_nodes', None)
    print(f'Model complexity:')
    print(f'  Estimators: {best_estimators}')
    print(f'  Max depth: {best_depth}')
    print(f'  Min samples split: {best_min_samples_split}')
    print(f'  Min samples leaf: {best_min_samples_leaf}')
    print(f'  Max features: {best_max_features}')
    print(f'  Max leaf nodes: {best_max_leaf_nodes}')
    
    # Analyze regularization and complexity control
    min_weight_fraction_leaf = best_params.get('clf__min_weight_fraction_leaf', 0.0)
    min_impurity_decrease = best_params.get('clf__min_impurity_decrease', 0.0)
    subsample = best_params.get('clf__subsample', 1.0)
    validation_fraction = best_params.get('clf__validation_fraction', 0.1)
    n_iter_no_change = best_params.get('clf__n_iter_no_change', None)
    tol = best_params.get('clf__tol', 1e-4)
    print(f'Regularization and control:')
    print(f'  Min weight fraction leaf: {min_weight_fraction_leaf}')
    print(f'  Min impurity decrease: {min_impurity_decrease}')
    print(f'  Subsample: {subsample}')
    print(f'  Validation fraction: {validation_fraction}')
    print(f'  Early stopping patience: {n_iter_no_change}')
    print(f'  Tolerance: {tol}')
    
    # Analyze algorithm choices
    loss = best_params.get('clf__loss', 'log_loss')
    criterion = best_params.get('clf__criterion', 'friedman_mse')
    print(f'Algorithm choices:')
    print(f'  Loss function: {loss}')
    print(f'  Split criterion: {criterion}')
    
    # Learning configuration
    learning_rate = best_params.get('clf__learning_rate', 0.1)
    print(f'Learning configuration:')
    print(f'  Learning rate: {learning_rate}')
    print(f'  Total estimators: {best_estimators}')
    
    # Performance indicators
    complexity_score = best_depth * best_estimators / 1000  # Rough complexity metric
    regularization_strength = min_weight_fraction_leaf + min_impurity_decrease + (1.0 - subsample)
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
        'gb_insights': {
            'model_complexity': {
                'n_estimators': int(best_estimators),
                'max_depth': int(best_depth),
                'min_samples_split': int(best_min_samples_split),
                'min_samples_leaf': int(best_min_samples_leaf),
                'max_features': str(best_max_features) if best_max_features is not None else None,
                'max_leaf_nodes': int(best_max_leaf_nodes) if best_max_leaf_nodes is not None else None,
                'complexity_score': float(complexity_score)
            },
            'regularization': {
                'min_weight_fraction_leaf': float(min_weight_fraction_leaf),
                'min_impurity_decrease': float(min_impurity_decrease),
                'subsample': float(subsample),
                'validation_fraction': float(validation_fraction),
                'early_stopping_patience': int(n_iter_no_change) if n_iter_no_change is not None else None,
                'tolerance': float(tol),
                'total_strength': float(regularization_strength)
            },
            'algorithm': {
                'loss_function': str(loss),
                'split_criterion': str(criterion)
            },
            'learning': {
                'learning_rate': float(learning_rate),
                'total_estimators': int(best_estimators)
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
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'gradientboosting'
    main(classifier_name)