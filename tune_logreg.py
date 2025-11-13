import os
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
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
        # Default to LogisticRegression
        classifier = LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1)
    
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', classifier)
    ])
    return pipe

def get_param_distributions(classifier_name='logistic'):
    """Get parameter distributions for different classifiers."""
    if classifier_name.lower() in ['logistic', 'logisticregression']:
        C_values = np.logspace(-4, 1, 60)
        l1_ratios = np.linspace(0.1, 0.9, 9)
        
        # Separate parameter grids to avoid invalid combinations
        param_dist = [
            {
                'clf__penalty': ['l1', 'l2'],
                'clf__C': C_values,
                'clf__class_weight': [None, 'balanced']
            },
            {
                'clf__penalty': ['elasticnet'],
                'clf__C': C_values,
                'clf__l1_ratio': l1_ratios,
                'clf__class_weight': [None, 'balanced']
            }
        ]
        # Adaptive n_iter based on parameter space size
        n_iter = min(100, len(C_values) * 2 + len(C_values) * len(l1_ratios))
        
    elif classifier_name.lower() in ['randomforest', 'rf']:
        param_dist = {
            'clf__n_estimators': [50, 100, 200, 300],
            'clf__max_depth': [None, 10, 20, 30],
            'clf__min_samples_split': [2, 5, 10],
            'clf__min_samples_leaf': [1, 2, 4],
            'clf__class_weight': [None, 'balanced']
        }
        n_iter = 50
        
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

def main(classifier_name='logistic'):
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
    
    # Build pipeline with specified classifier
    if classifier_name.lower() in ['logistic', 'logisticregression']:
        classifier = LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1)
    elif classifier_name.lower() in ['randomforest', 'rf']:
        classifier = RandomForestClassifier(random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Unsupported classifier: {classifier_name}")
    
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
        }
    }
    
    # Save results with enhanced filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUT_DIR, f'{classifier_name}_tuning_results_{timestamp}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nResults saved to {out_path}')

    # Also write full cv results to CSV for inspection
    try:
        import pandas as pd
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
    classifier_name = sys.argv[1] if len(sys.argv) > 1 else 'logistic'
    main(classifier_name)
