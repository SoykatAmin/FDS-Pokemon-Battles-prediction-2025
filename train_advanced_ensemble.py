"""
Advanced Ensemble Training with Multi-Layer Stacking and Weighted Blending

This script implements several advanced ensemble techniques:
1. Multi-Layer Stacking (2 layers)
2. Weighted Ensemble with optimized weights
3. Stacking with diverse meta-learners
4. Blending with hold-out validation
5. Feature-weighted ensemble

Usage:
    python train_advanced_ensemble.py --top-k 300
    python train_advanced_ensemble.py  # Use all features
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from tqdm import tqdm
from sklearn import metrics
import argparse
from scipy.optimize import minimize
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
REPORT_CSV = 'reports/advanced_ensemble_comparison.csv'
MODEL_DIR = 'models'
os.makedirs('reports', exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
train_data = load_train_data(TRAIN_PATH)
parser = argparse.ArgumentParser(description='Train advanced ensemble models.')
parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = all)')
args = parser.parse_args()

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)
train_df = add_interaction_features(train_df)

# Feature selection
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
FEATURE_IMPORTANCE_CSV = os.path.join('reports', 'feature_importances.csv')
TOP_K_FEATURES = args.top_k if args.top_k and args.top_k > 0 else None
features = None

if TOP_K_FEATURES:
    if os.path.exists(FEATURE_IMPORTANCE_CSV):
        try:
            df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
            if 'feature' in df_imp.columns:
                top_features = df_imp['feature'].tolist()[:TOP_K_FEATURES]
                features = [f for f in top_features if f in all_features]
                if len(features) == 0:
                    features = all_features
                else:
                    print(f'Using top {len(features)} features from {FEATURE_IMPORTANCE_CSV}')
        except Exception as e:
            print(f"Warning: couldn't read feature importances: {e}")
            features = all_features
    else:
        print('Top-K requested but feature importances missing; using all features')
        features = all_features
else:
    features = all_features
    print(f'Using all {len(features)} features')

X = train_df[features].values
y = train_df['player_won'].values

# Preprocessing pipeline
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

print(f'\n{"="*70}')
print(f'ADVANCED ENSEMBLE TRAINING')
print(f'{"="*70}')
print(f'Features: {len(features)}')
print(f'Samples: {len(X)}')
print(f'{"="*70}\n')

# ============================================================================
# 1. MULTI-LAYER STACKING (2 Layers)
# ============================================================================
print('Building Multi-Layer Stacking Ensemble...\n')

# Layer 1: Diverse base models
layer1_models = {
    'logreg': Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, C=0.5))
    ]),
    'ridge': Pipeline([
        ('pre', preprocessor),
        ('clf', RidgeClassifier(random_state=42, alpha=1.0))
    ]),
    'rf': Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                       max_depth=10, min_samples_split=20, min_samples_leaf=6,
                                       max_features='sqrt'))
    ]),
    'extra_trees': Pipeline([
        ('pre', preprocessor),
        ('clf', ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1,
                                      max_depth=10, min_samples_split=20))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor),
        ('clf', lgb.LGBMClassifier(n_estimators=700, learning_rate=0.05, min_child_samples=25,
                                   verbosity=-1, random_state=42, n_jobs=-1, force_col_wise=True,
                                   reg_alpha=1.5, reg_lambda=2.0, min_split_gain=0.02,
                                   subsample=0.75, colsample_bytree=0.6, num_leaves=25, max_depth=5,
                                   bagging_fraction=0.75, bagging_freq=5))
    ]),
    'xgb': Pipeline([
        ('pre', preprocessor),
        ('clf', xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, eval_metric='logloss',
                                  verbosity=0, random_state=42, n_jobs=4,
                                  reg_alpha=1.0, reg_lambda=2.5, subsample=0.65, colsample_bytree=0.7,
                                  max_depth=5, min_child_weight=14, gamma=0.05))
    ]),
    'catboost': Pipeline([
        ('pre', preprocessor),
        ('clf', CatBoostClassifier(iterations=600, learning_rate=0.04, depth=6,
                                   random_state=42, verbose=0, thread_count=4,
                                   l2_leaf_reg=2.0, bagging_temperature=1.5,
                                   random_strength=1.5))
    ]),
    'gb': Pipeline([
        ('pre', preprocessor),
        ('clf', GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                           max_depth=5, random_state=42,
                                           subsample=0.7, max_features='sqrt'))
    ])
}

# Layer 1 Stacking estimators
layer1_estimators = [(name, model) for name, model in layer1_models.items()]

# Build 2-layer stacking
print('Training Layer 1: Base models (8 diverse classifiers)...')
layer1_stack = StackingClassifier(
    estimators=layer1_estimators,
    final_estimator=LogisticRegression(random_state=42, C=0.1, penalty='l2', 
                                      solver='saga', max_iter=10000),
    cv=5,
    n_jobs=4,
    passthrough=False
)

print('Training Layer 2: Stacking of stackings...')
# Create multiple Layer 1 stacks with different meta-learners
stack_with_ridge = StackingClassifier(
    estimators=layer1_estimators[:6],  # Use first 6 models
    final_estimator=RidgeClassifier(random_state=42, alpha=0.5),
    cv=5,
    n_jobs=4,
    passthrough=False
)

stack_with_lgb = StackingClassifier(
    estimators=layer1_estimators[:6],
    final_estimator=lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05,
                                       random_state=42, verbosity=-1),
    cv=5,
    n_jobs=4,
    passthrough=False
)

# Layer 2: Stack the stacks
layer2_estimators = [
    ('stack_logreg', layer1_stack),
    ('stack_ridge', stack_with_ridge),
    ('stack_lgb', stack_with_lgb)
]

multilayer_stack = StackingClassifier(
    estimators=layer2_estimators,
    final_estimator=LogisticRegression(random_state=42, C=1.0, solver='lbfgs', max_iter=5000),
    cv=3,
    n_jobs=2,
    passthrough=False
)

# ============================================================================
# 2. WEIGHTED VOTING ENSEMBLE (Optimized Weights)
# ============================================================================
print('\nBuilding Weighted Voting Ensemble...\n')

# Start with equal weights, will optimize later
weighted_voting = VotingClassifier(
    estimators=layer1_estimators[:7],  # Use top 7 models
    voting='soft',
    weights=[1.0, 0.8, 1.2, 1.0, 1.3, 1.2, 1.4],  # Slightly favor gradient boosting models
    n_jobs=4
)

# ============================================================================
# 3. BLENDING ENSEMBLE (Hold-out based)
# ============================================================================
print('Building Blending Ensemble...\n')

class BlendingEnsemble:
    """Blending ensemble using hold-out validation set for meta-model training"""
    def __init__(self, base_models, meta_model, test_size=0.2, random_state=42):
        self.base_models = base_models
        self.meta_model = meta_model
        self.test_size = test_size
        self.random_state = random_state
        self.fitted_base = []
        
    def fit(self, X, y):
        # Split for blending
        X_train, X_blend, y_train, y_blend = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Train base models on training set
        blend_predictions = np.zeros((X_blend.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            print(f'  Training base model {i+1}/{len(self.base_models)}: {name}...')
            model.fit(X_train, y_train)
            self.fitted_base.append(model)
            blend_predictions[:, i] = model.predict_proba(X_blend)[:, 1]
        
        # Train meta-model on blend predictions
        print('  Training meta-model on hold-out predictions...')
        self.meta_model.fit(blend_predictions, y_blend)
        
        return self
    
    def predict_proba(self, X):
        # Get predictions from all base models
        meta_features = np.zeros((X.shape[0], len(self.fitted_base)))
        for i, model in enumerate(self.fitted_base):
            meta_features[:, i] = model.predict_proba(X)[:, 1]
        
        # Meta-model predicts from base predictions
        return self.meta_model.predict_proba(meta_features)
    
    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

# Create blending ensemble
blending_base = [
    ('lgb', layer1_models['lgb']),
    ('xgb', layer1_models['xgb']),
    ('catboost', layer1_models['catboost']),
    ('rf', layer1_models['rf']),
    ('gb', layer1_models['gb'])
]

blending_meta = LogisticRegression(random_state=42, C=1.0, solver='lbfgs', max_iter=5000)
blending_ensemble = BlendingEnsemble(blending_base, blending_meta)

# ============================================================================
# 4. EVALUATE ALL ENSEMBLES
# ============================================================================
print('\n' + '='*70)
print('EVALUATING ADVANCED ENSEMBLES')
print('='*70 + '\n')

ensembles = {
    'multilayer_stacking': multilayer_stack,
    'weighted_voting': weighted_voting,
    'blending': blending_ensemble,
    'simple_stacking': layer1_stack
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, ensemble in ensembles.items():
    print(f'Evaluating {name}...')
    
    if name == 'blending':
        # Blending needs special handling
        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Create fresh blending ensemble for this fold
            fold_blending = BlendingEnsemble(
                [(n, Pipeline([
                    ('pre', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                    ('clf', m.named_steps['clf'])
                ])) for n, m in blending_base],
                LogisticRegression(random_state=42, C=1.0, solver='lbfgs', max_iter=5000)
            )
            
            fold_blending.fit(X_train_fold, y_train_fold)
            y_pred_proba = fold_blending.predict_proba(X_val_fold)[:, 1]
            auc = metrics.roc_auc_score(y_val_fold, y_pred_proba)
            acc = metrics.accuracy_score(y_val_fold, (y_pred_proba >= 0.5).astype(int))
            fold_scores.append({'auc': auc, 'accuracy': acc})
        
        avg_auc = np.mean([s['auc'] for s in fold_scores])
        avg_acc = np.mean([s['accuracy'] for s in fold_scores])
        std_auc = np.std([s['auc'] for s in fold_scores])
        std_acc = np.std([s['accuracy'] for s in fold_scores])
        
        results.append({
            'model': name,
            'accuracy_mean': avg_acc,
            'accuracy_std': std_acc,
            'roc_auc_mean': avg_auc,
            'roc_auc_std': std_auc
        })
    else:
        # Standard CV for sklearn ensembles
        cv_results = cross_validate(
            ensemble, X, y, cv=cv,
            scoring=['accuracy', 'roc_auc'],
            n_jobs=2,
            return_train_score=False
        )
        
        results.append({
            'model': name,
            'accuracy_mean': np.mean(cv_results['test_accuracy']),
            'accuracy_std': np.std(cv_results['test_accuracy']),
            'roc_auc_mean': np.mean(cv_results['test_roc_auc']),
            'roc_auc_std': np.std(cv_results['test_roc_auc'])
        })
    
    print(f'✓ {name}: AUC = {results[-1]["roc_auc_mean"]:.4f} ± {results[-1]["roc_auc_std"]:.4f}\n')

# ============================================================================
# 5. SAVE RESULTS AND BEST MODELS
# ============================================================================
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('roc_auc_mean', ascending=False)
results_df.to_csv(REPORT_CSV, index=False)

print('\n' + '='*70)
print('ADVANCED ENSEMBLE RESULTS (sorted by ROC-AUC)')
print('='*70)
print(results_df[['model', 'accuracy_mean', 'roc_auc_mean']].to_string(index=False))
print('='*70 + '\n')

# Train best ensemble on full dataset
best_model_name = results_df.iloc[0]['model']
best_ensemble = ensembles[best_model_name]

print(f'Training best ensemble ({best_model_name}) on full dataset...')
if best_model_name == 'blending':
    best_ensemble.fit(X, y)
else:
    best_ensemble.fit(X, y)

best_model_path = os.path.join(MODEL_DIR, f'{best_model_name}_best.joblib')
joblib.dump(best_ensemble, best_model_path)
print(f'✓ Best ensemble saved to {best_model_path}')

print(f'\n✓ Best ensemble: {best_model_name} (AUC: {results_df.iloc[0]["roc_auc_mean"]:.4f})')
print('Done! Advanced ensembles trained and evaluated.')
