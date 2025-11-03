#!/usr/bin/env python3
"""
Flexible training script that allows choosing model type and feature list with top-k selection.
"""

import pandas as pd
import numpy as np
import argparse
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def get_available_models():
    """Return dictionary of available models"""
    return {
        'logreg': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'rf': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        'xgb': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
        'lgb': lgb.LGBMClassifier(n_estimators=100, random_state=42, class_weight='balanced', verbose=-1),
        'gradboost': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'svm': SVC(probability=True, random_state=42, class_weight='balanced'),
        'knn': KNeighborsClassifier(n_neighbors=7),
        'extratrees': ExtraTreesClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        'ensemble_voting': None  # Will be created dynamically
    }

def get_preprocessing_for_model(model_name):
    """Return appropriate preprocessing steps for each model type"""
    
    # Models that need scaling
    needs_scaling = ['logreg', 'svm', 'knn']
    
    preprocessing = [('imputer', SimpleImputer(strategy='constant', fill_value=0))]
    
    if model_name in needs_scaling:
        preprocessing.append(('scaler', StandardScaler()))
    
    return preprocessing

def load_feature_list(feature_file, top_k=None):
    """Load feature list from CSV file with optional top-k selection"""
    
    print(f"Loading features from {feature_file}...")
    
    try:
        # Try to load as feature importance file (has 'feature' and 'importance' columns)
        df = pd.read_csv(feature_file)
        
        if 'importance' in df.columns and 'feature' in df.columns:
            print(f"Detected feature importance file with {len(df)} features")
            # Sort by importance (descending)
            df = df.sort_values('importance', ascending=False)
            if top_k and top_k < len(df):
                df = df.head(top_k)
                print(f"Selected top {top_k} features by importance")
            features = df['feature'].tolist()
            
        elif 'feature' in df.columns:
            print(f"Detected feature list file with {len(df)} features")
            features = df['feature'].tolist()
            if top_k and top_k < len(features):
                features = features[:top_k]
                print(f"Selected first {top_k} features")
        else:
            # Assume first column contains features
            print(f"Using first column as feature list")
            features = df.iloc[:, 0].tolist()
            if top_k and top_k < len(features):
                features = features[:top_k]
                print(f"Selected first {top_k} features")
                
    except Exception as e:
        print(f"Error loading feature file: {e}")
        return None
    
    print(f"Final feature count: {len(features)}")
    return features

def create_ensemble_model():
    """Create voting ensemble of best performing models"""
    
    estimators = [
        ('logreg', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
        ])),
        ('rf', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
        ])),
        ('xgb', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('classifier', xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'))
        ]))
    ]
    
    return VotingClassifier(estimators=estimators, voting='soft')

def train_and_evaluate(model_name, feature_list, output_name=None, feature_file=None, top_k=None):
    """Train and evaluate a model with given features"""
    
    print(f"\\n{'='*60}")
    print(f"TRAINING {model_name.upper()} MODEL")
    print(f"{'='*60}")
    
    # Load training data
    print("Loading training data...")
    train_features = pd.read_csv('features_train.csv')
    y_train = train_features['player_won'].values
    X_train = train_features.drop(['player_won', 'battle_id'], axis=1, errors='ignore')
    
    # Filter to available features
    available_features = [f for f in feature_list if f in X_train.columns]
    missing_features = set(feature_list) - set(available_features)
    
    if missing_features:
        print(f"Warning: {len(missing_features)} features not found in training data")
        if len(missing_features) <= 10:
            print(f"Missing: {list(missing_features)}")
        elif len(missing_features) <= 20:
            print(f"Missing (first 10): {list(missing_features)[:10]}")
        else:
            print(f"Missing features: {len(missing_features)} (too many to list)")
    
    if len(available_features) == 0:
        print("ERROR: No features available for training!")
        return None, None, None
    
    print(f"✅ Found {len(available_features)} matching features")
    if len(available_features) <= 10:
        print(f"Using features: {available_features}")
    else:
        print(f"Using features (first 10): {available_features[:10]}")
    
    X_train_filtered = X_train[available_features]
    print(f"Using {len(available_features)} features for training")
    print(f"Training samples: {len(X_train_filtered)}")
    
    # Get model
    models = get_available_models()
    
    if model_name == 'ensemble_voting':
        model = create_ensemble_model()
        pipeline = model  # Ensemble already includes preprocessing
    else:
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
        
        model = models[model_name]
        preprocessing = get_preprocessing_for_model(model_name)
        pipeline = Pipeline(preprocessing + [('classifier', model)])
    
    # Cross-validation evaluation
    print(f"\\nPerforming 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train_filtered, y_train, cv=cv, scoring='accuracy')
    
    print(f"Cross-validation results:")
    print(f"  Mean accuracy: {cv_scores.mean():.4f}")
    print(f"  Std deviation: {cv_scores.std():.4f}")
    print(f"  Individual folds: {[f'{score:.4f}' for score in cv_scores]}")
    
    # Train final model
    print(f"\\nTraining final model on all data...")
    pipeline.fit(X_train_filtered, y_train)
    
    # Save model
    if output_name is None:
        output_name = f"{model_name}_top{len(available_features)}"
    
    model_path = f"models/{output_name}.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to: {model_path}")
    
    # Save feature list
    feature_path = f"reports/features_{output_name}.csv"
    pd.DataFrame({'feature': available_features}).to_csv(feature_path, index=False)
    print(f"Feature list saved to: {feature_path}")
    
    # Save results summary
    results = {
        'model': model_name,
        'features_file': feature_file,
        'top_k': top_k,
        'num_features': len(available_features),
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'model_path': model_path,
        'feature_path': feature_path
    }
    
    results_path = f"reports/training_results_{output_name}.csv"
    pd.DataFrame([results]).to_csv(results_path, index=False)
    print(f"Results summary saved to: {results_path}")
    
    return pipeline, cv_scores, available_features

def main():
    parser = argparse.ArgumentParser(description='Flexible model training with feature selection')
    
    parser.add_argument('--model', '-m', required=True, 
                       choices=list(get_available_models().keys()),
                       help='Model type to train')
    
    parser.add_argument('--feature-file', '-f', required=True,
                       help='CSV file containing features (with optional importance scores)')
    
    parser.add_argument('--top-k', '-k', type=int, default=None,
                       help='Number of top features to use (default: use all)')
    
    parser.add_argument('--output-name', '-o', default=None,
                       help='Custom name for output files (default: auto-generated)')
    
    parser.add_argument('--compare-baseline', action='store_true',
                       help='Compare against baseline LogReg with all features')
    
    args = parser.parse_args()
    
    print("Flexible Pokemon Battle Model Training")
    print(f"Model: {args.model}")
    print(f"Feature file: {args.feature_file}")
    print(f"Top-k: {args.top_k if args.top_k else 'all features'}")
    
    # Load features
    feature_list = load_feature_list(args.feature_file, args.top_k)
    if feature_list is None:
        print("Failed to load features. Exiting.")
        return
    
    # Train model
    pipeline, cv_scores, used_features = train_and_evaluate(
        args.model, feature_list, args.output_name, args.feature_file, args.top_k
    )
    
    # Optional baseline comparison
    if args.compare_baseline:
        print(f"\\n{'='*60}")
        print("BASELINE COMPARISON")
        print(f"{'='*60}")
        
        # Load all available features
        train_features = pd.read_csv('features_train.csv')
        y_train = train_features['player_won'].values
        X_train = train_features.drop(['player_won', 'battle_id'], axis=1, errors='ignore')
        
        # Train baseline LogReg
        baseline_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))
        ])
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        baseline_scores = cross_val_score(baseline_pipeline, X_train, y_train, cv=cv, scoring='accuracy')
        
        print(f"Baseline (LogReg all features): {baseline_scores.mean():.4f} (+/- {baseline_scores.std():.4f})")
        print(f"Your model ({args.model}):       {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        improvement = cv_scores.mean() - baseline_scores.mean()
        print(f"Improvement:                     {improvement:+.4f}")
        
        if improvement > 0:
            print("✅ Your model outperforms baseline!")
        else:
            print("❌ Baseline is better")

if __name__ == "__main__":
    main()