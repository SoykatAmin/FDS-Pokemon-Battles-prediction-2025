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
from sklearn.svm import LinearSVC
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
        # Default to LinearSVC
        classifier = LinearSVC(random_state=42, max_iter=10000, dual='auto')
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='linearsvc'):
    """Get parameter distributions for LinearSVC with enhanced ranges for aggressive tuning."""
    if classifier_name.lower() in ['linearsvc', 'svc', 'svm']:
        from scipy.stats import uniform, loguniform
        
        param_dist = {
            # Regularization parameter - log uniform for better exploration
            'clf__C': loguniform(1e-3, 1e3),  # 0.001 to 1000 (log scale)
            
            # Loss function - different approaches to optimization
            'clf__loss': ['hinge', 'squared_hinge'],
            
            # Penalty/regularization type
            'clf__penalty': ['l1', 'l2'],
            
            # Dual vs primal formulation (auto will choose based on n_samples vs n_features)
            'clf__dual': ['auto'],  # Let sklearn decide
            
            # Tolerance for stopping criteria
            'clf__tol': loguniform(1e-6, 1e-2),  # 1e-6 to 1e-2 (log scale)
            
            # Intercept scaling
            'clf__intercept_scaling': uniform(0.1, 9.9),  # 0.1 to 10.0
            
            # Class weight for handling imbalanced data
            'clf__class_weight': [None, 'balanced'],
            
            # Fit intercept
            'clf__fit_intercept': [True, False],
            
            # Maximum iterations
            'clf__max_iter': [1000, 2000, 5000, 10000, 20000],
        }
        n_iter = 100  # Reasonable number for SVM tuning
        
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

def main(classifier_name='linearsvc'):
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
    
    # Build pipeline with LinearSVC
    classifier = LinearSVC(random_state=42, max_iter=10000, dual='auto')
    pipe = build_pipeline(classifier)
    
    # Get parameter distributions
    param_dist, n_iter = get_param_distributions(classifier_name)
    
    print(f'\nParameter search configuration:')
    print(f'- Search iterations: {n_iter}')
    print(f'- Validation strategy: Hold-out validation set')
    print(f'- Scoring metric: accuracy')
    print(f'- Note: LinearSVC requires scaling (included in pipeline)')
    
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
    
    # LinearSVC specific insights
    print(f'\n=== LinearSVC Specific Insights ===')
    
    # Analyze regularization
    best_C = best_params.get('clf__C', 1.0)
    best_penalty = best_params.get('clf__penalty', 'l2')
    best_loss = best_params.get('clf__loss', 'squared_hinge')
    best_tol = best_params.get('clf__tol', 1e-4)
    best_max_iter = best_params.get('clf__max_iter', 1000)
    print(f'Regularization and optimization:')
    print(f'  C (inverse regularization): {best_C:.6f}')
    print(f'  Penalty: {best_penalty}')
    print(f'  Loss function: {best_loss}')
    print(f'  Tolerance: {best_tol:.2e}')
    print(f'  Max iterations: {best_max_iter}')
    
    # Analyze other settings
    best_dual = best_params.get('clf__dual', 'auto')
    best_intercept_scaling = best_params.get('clf__intercept_scaling', 1.0)
    best_fit_intercept = best_params.get('clf__fit_intercept', True)
    best_class_weight = best_params.get('clf__class_weight', None)
    print(f'Model configuration:')
    print(f'  Dual formulation: {best_dual}')
    print(f'  Intercept scaling: {best_intercept_scaling:.3f}')
    print(f'  Fit intercept: {best_fit_intercept}')
    print(f'  Class weight: {best_class_weight}')
    
    # Regularization analysis
    regularization_strength = 1.0 / best_C  # Inverse of C is regularization strength
    print(f'Model characteristics:')
    print(f'  Regularization strength (1/C): {regularization_strength:.6f}')
    if regularization_strength > 1.0:
        print('  📉 Strong regularization - model prefers simplicity')
    elif regularization_strength < 0.1:
        print('  📈 Weak regularization - model can fit complex patterns')
    else:
        print('  ⚖️  Moderate regularization - balanced complexity')
    
    # Performance indicators based on penalty and loss
    if best_penalty == 'l1':
        print('  ✂️  L1 penalty - promotes sparse feature selection')
    else:
        print('  🔄 L2 penalty - promotes small, distributed weights')
    
    if best_loss == 'hinge':
        print('  📐 Hinge loss - standard SVM formulation')
    else:
        print('  📊 Squared hinge loss - differentiable, may be more stable')
    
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
        'linearsvc_insights': {
            'regularization': {
                'C': float(best_C),
                'regularization_strength': float(regularization_strength),
                'penalty': str(best_penalty),
                'loss_function': str(best_loss),
                'tolerance': float(best_tol),
                'max_iterations': int(best_max_iter)
            },
            'model_configuration': {
                'dual_formulation': str(best_dual),
                'intercept_scaling': float(best_intercept_scaling),
                'fit_intercept': bool(best_fit_intercept),
                'class_weight': str(best_class_weight) if best_class_weight is not None else None
            },
            'characteristics': {
                'regularization_category': (
                    'strong' if regularization_strength > 1.0 
                    else 'weak' if regularization_strength < 0.1 
                    else 'moderate'
                ),
                'feature_selection': 'sparse' if best_penalty == 'l1' else 'distributed',
                'loss_type': 'standard_svm' if best_loss == 'hinge' else 'differentiable_svm'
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
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'linearsvc'
    main(classifier_name)
