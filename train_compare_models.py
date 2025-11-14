import os
import joblib
import pandas as pd
import numpy as np
import json
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from tqdm import tqdm
from sklearn.base import clone
from sklearn import metrics
from sklearn.model_selection import train_test_split
import argparse
from load_data import load_train_data
from features import create_simple_features, add_interaction_features
from sklearn.calibration import CalibratedClassifierCV

# Configure matplotlib to use non-interactive backend to avoid tkinter warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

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

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
REPORT_CSV = 'reports/model_comparison.csv'
MODEL_DIR = 'models'
TUNING_DIR = 'tuning'
os.makedirs('reports', exist_ok=True)

def load_tuning_params(model_name='logistic'):
    """Load tuned hyperparameters from JSON files dynamically."""
    tuning_files = [
        os.path.join(TUNING_DIR, f'{model_name}_tuning_results.json'),
        os.path.join(TUNING_DIR, f'{model_name}_tuning_results_manual.json')
    ]
    
    # Try to find the most recent tuning file
    for tuning_file in tuning_files:
        if os.path.exists(tuning_file):
            try:
                with open(tuning_file, 'r') as f:
                    results = json.load(f)
                    params = results['best_performance']['best_params']
                    
                    if model_name == 'logistic':
                        # Extract LogisticRegression parameters and remove clf__ prefix
                        lr_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                lr_params[param_name] = value
                        
                        # Set default values for required parameters
                        lr_params.setdefault('random_state', 42)
                        lr_params.setdefault('solver', 'saga')
                        lr_params.setdefault('max_iter', 10000)
                        lr_params.setdefault('n_jobs', -1)
                        
                        # Handle class_weight None conversion
                        if lr_params.get('class_weight') is None:
                            lr_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {lr_params}")
                        return lr_params
                    
                    elif model_name in ['lgb', 'lightgbm']:
                        # Extract LightGBM parameters and remove clf__ prefix
                        lgb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                lgb_params[param_name] = value
                        
                        # Set default values for required parameters
                        lgb_params.setdefault('random_state', 42)
                        lgb_params.setdefault('verbosity', -1)
                        lgb_params.setdefault('n_jobs', -1)
                        lgb_params.setdefault('force_col_wise', True)
                        
                        # Handle class_weight None conversion
                        if lgb_params.get('class_weight') is None:
                            lgb_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {lgb_params}")
                        return lgb_params
                        
                    elif model_name in ['xgb', 'xgboost']:
                        # Extract XGBoost parameters and remove clf__ prefix
                        xgb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                xgb_params[param_name] = value
                        
                        # Set default values for required parameters
                        xgb_params.setdefault('random_state', 42)
                        xgb_params.setdefault('eval_metric', 'logloss')
                        xgb_params.setdefault('verbosity', 0)
                        xgb_params.setdefault('n_jobs', 4)
                        xgb_params.setdefault('device', 'cuda' if USE_GPU else 'cpu')
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {xgb_params}")
                        return xgb_params
                        
                    elif model_name in ['catboost', 'catboostclassifier']:
                        # Extract CatBoost parameters and remove clf__ prefix
                        cat_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                cat_params[param_name] = value
                        
                        # Set default values for required parameters
                        cat_params.setdefault('random_state', 42)
                        cat_params.setdefault('verbose', 0)
                        cat_params.setdefault('thread_count', 4)
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {cat_params}")
                        return cat_params
                        
                    elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
                        # Extract GradientBoosting parameters and remove clf__ prefix
                        gb_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                gb_params[param_name] = value
                        
                        # Set default values for required parameters
                        gb_params.setdefault('random_state', 42)
                        
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {gb_params}")
                        return gb_params
                        
                    elif model_name in ['linearsvc', 'svm_linear']:
                        # Extract LinearSVC parameters and remove clf__ prefix
                        svm_params = {}
                        for key, value in params.items():
                            if key.startswith('clf__'):
                                param_name = key.replace('clf__', '')
                                svm_params[param_name] = value
                        
                        # Set default values for required parameters
                        svm_params.setdefault('random_state', 42)
                        svm_params.setdefault('max_iter', 10000)
                        
                        # Handle None values properly
                        if svm_params.get('class_weight') is None:
                            svm_params['class_weight'] = None
                            
                        print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                        print(f"Parameters: {svm_params}")
                        return svm_params
                        
            except Exception as e:
                print(f"Warning: Could not load parameters from {tuning_file}: {e}")
                continue
    
    # Fallback to default parameters
    print(f"⚠️  No tuning results found for {model_name}, using default parameters")
    if model_name == 'logistic':
        return {
            'random_state': 42,
            'solver': 'saga',
            'max_iter': 10000,
            'n_jobs': -1,
            'penalty': 'elasticnet',
            'C': 0.1,
            'l1_ratio': 0.3
        }
    elif model_name in ['lgb', 'lightgbm']:
        return {
            'random_state': 42,
            'verbosity': -1,
            'n_jobs': -1,
            'force_col_wise': True,
            'n_estimators': 300,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'max_depth': -1
        }
    elif model_name in ['xgb', 'xgboost']:
        return {
            'random_state': 42,
            'eval_metric': 'logloss',
            'verbosity': 0,
            'n_jobs': 4,
            'n_estimators': 1000,
            'learning_rate': 0.05,
            'max_depth': 6,
            'device': 'cuda' if USE_GPU else 'cpu'
        }
    elif model_name in ['catboost', 'catboostclassifier']:
        return {
            'random_state': 42,
            'verbose': 0,
            'thread_count': 4,
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6
        }
    elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
        return {
            'random_state': 42,
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 3
        }
    elif model_name in ['linearsvc', 'svm_linear']:
        return {
            'random_state': 42,
            'max_iter': 10000,
            'C': 1.0,
            'dual': 'auto'
        }
    return {}
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
train_data = load_train_data(TRAIN_PATH)
parser = argparse.ArgumentParser(description='Train and compare models. Use --top-k N to train on top N features (requires reports/feature_importances.csv). Use 0 for all features (default).')
parser.add_argument('--top-k', type=int, default=0, help='Number of top features to use (0 = all)')
parser.add_argument('--no-interactions', action='store_true', help='Disable interaction features')
# Add argument for selecting feature importance method
parser.add_argument('--feature-list', type=str, default='feature_importances.csv',
                    help='Feature importance file to use (e.g., feature_importances.csv, feature_importances_permutation.csv, feature_importances_rf.csv, feature_importances_rfe.csv)')
parser.add_argument('--model', type=str, default=None,
                    help='(Optional) Name of a single model to evaluate and train (e.g., logreg, lgb, xgb, catboost, rf, extratrees, linearsvc, svm_rbf, knn)')
args = parser.parse_args()

# Feature extraction
print('Creating features...')
train_df = create_simple_features(train_data)

# Add interaction features
if not args.no_interactions:
    train_df = add_interaction_features(train_df)
else:
    print('Skipping interaction features (--no-interactions flag set)')

# all available features in dataframe
all_features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
# Update feature importance file path
FEATURE_IMPORTANCE_CSV = os.path.join('reports', args.feature_list)
TOP_K_FEATURES = args.top_k if args.top_k and args.top_k > 0 else None
features = None

if TOP_K_FEATURES:
    top_features = None
    # Update logic to handle different feature importance files
    if os.path.exists(FEATURE_IMPORTANCE_CSV):
        try:
            df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
            if 'feature' in df_imp.columns:
                if 'selected' in df_imp.columns and 'ranking' in df_imp.columns:
                    sel = df_imp[df_imp['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
                elif 'importance' in df_imp.columns:
                    df_top = df_imp.sort_values('importance', ascending=False)
                    top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
                else:
                    top_features = df_imp['feature'].tolist()[:TOP_K_FEATURES]
        except Exception as e:
            print(f"Warning: couldn't read feature importances file: {e}")
    if top_features:
        features = [f for f in top_features if f in all_features]
        if len(features) == 0:
            print('Warning: top features file found but none match available features; using all features instead.')
            features = all_features
        else:
            print(f'Using top {len(features)} features from {FEATURE_IMPORTANCE_CSV}')
    else:
        print('Top-K requested but feature importances file missing or invalid; falling back to all features')
        features = all_features
else:
    features = all_features
    print(f'Using all {len(features)} features from {FEATURE_IMPORTANCE_CSV} (no --top-k or top-k=0)')

X = train_df[features].values # Convert to numpy immediately
y = train_df['player_won'].values

# Preprocessing pipeline (NO to_numpy transformer needed - already numpy arrays)
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])


# ============================================
# CUSTOM ENSEMBLE METHODS
# ============================================

class OptimalWeightedEnsemble:
    """
    Weighted ensemble using pre-optimized weights from hyperparameter optimization.
    Uses fixed optimal weights: [logreg: 0.2822, lgb: 0.2960, xgb: 0.1472, catboost: 0.0089, gradientboost: 0.0388, linearsvc: 0.2269]
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.fitted_models_ = {}
        
        # Pre-optimized weights from Nelder-Mead optimization (AUC: 0.92239968)
        self.model_weights = {
            'logreg': 0.2822275096606444,
            'lgb': 0.29596580347745444, 
            'xgb': 0.14720538949994147,
            'catboost': 0.008906111514312481,
            'gradientboost': 0.03881410885711009,
            'linearsvc': 0.22688107699053703
        }
        
        # Load tuned parameters for each model
        logreg_params = load_tuning_params('logistic')
        lgb_params = load_tuning_params('lgb')
        xgb_params = load_tuning_params('xgb') 
        catboost_params = load_tuning_params('catboost')
        gradientboosting_params = load_tuning_params('gradientboosting')
        linearsvc_params = load_tuning_params('linearsvc')
        
        # Define base models with tuned parameters (without preprocessing)
        self.base_models = {
            'logreg': LogisticRegression(**logreg_params),
            'lgb': lgb.LGBMClassifier(**lgb_params),
            'xgb': xgb.XGBClassifier(**{k: v for k, v in xgb_params.items() if k != 'device'}),  # Remove device for compatibility
            'catboost': CatBoostClassifier(**catboost_params),
            'gradientboost': GradientBoostingClassifier(**gradientboosting_params),
            'linearsvc': CalibratedClassifierCV(LinearSVC(**linearsvc_params), cv=3, method='sigmoid')
        }
        
    def fit(self, X, y):
        """Fit all base models on the data"""
        print("Training base models for weighted ensemble...")
        for name, model in self.base_models.items():
            print(f"  Training {name}...")
            fitted_model = clone(model)
            fitted_model.fit(X, y)
            self.fitted_models_[name] = fitted_model
        return self
    
    def predict_proba(self, X):
        """Generate weighted average predictions"""
        if not self.fitted_models_:
            raise ValueError("Ensemble not fitted yet")
            
        # Get predictions from all models
        weighted_pred = np.zeros(X.shape[0])
        
        for name, weight in self.model_weights.items():
            if name in self.fitted_models_:
                model = self.fitted_models_[name]
                
                if hasattr(model, 'predict_proba'):
                    pred = model.predict_proba(X)[:, 1]
                else:
                    # Fallback to decision_function for models without predict_proba
                    pred = model.decision_function(X)
                    # Normalize to [0, 1] range
                    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-10)
                
                weighted_pred += weight * pred
        
        # Return as probability matrix
        return np.column_stack([1 - weighted_pred, weighted_pred])
    
    def predict(self, X):
        """Generate binary predictions"""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class BlendingEnsemble:
    """
    Blending ensemble: Train models on train set, use holdout set to train meta-learner.
    Unlike stacking which uses CV, blending uses a simple train/holdout split.
    """
    def __init__(self, base_estimators, meta_learner, holdout_size=0.2, random_state=42):
        self.base_estimators = base_estimators
        self.meta_learner = meta_learner
        self.holdout_size = holdout_size
        self.random_state = random_state
        self.fitted_base_estimators_ = []
        
    def fit(self, X, y):
        # Split into train and holdout
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y, test_size=self.holdout_size, stratify=y, random_state=self.random_state
        )
        
        # Train base models on train set and predict on holdout
        holdout_predictions = []
        for name, estimator in self.base_estimators:
            fitted_est = clone(estimator)
            fitted_est.fit(X_train, y_train)
            self.fitted_base_estimators_.append((name, fitted_est))
            
            # Get predictions on holdout set
            if hasattr(fitted_est, 'predict_proba'):
                pred = fitted_est.predict_proba(X_holdout)[:, 1]
            else:
                # For models without predict_proba (like LinearSVC), use decision_function
                pred = fitted_est.decision_function(X_holdout)
                # Normalize to [0, 1] range
                pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-10)
            holdout_predictions.append(pred)
        
        # Stack predictions as features for meta-learner
        meta_features = np.column_stack(holdout_predictions)
        
        # Train meta-learner on holdout predictions
        self.meta_learner.fit(meta_features, y_holdout)
        
        return self
    
    def predict_proba(self, X):
        # Get predictions from all base models
        predictions = []
        for name, estimator in self.fitted_base_estimators_:
            if hasattr(estimator, 'predict_proba'):
                pred = estimator.predict_proba(X)[:, 1]
            else:
                pred = estimator.decision_function(X)
                pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-10)
            predictions.append(pred)
        
        meta_features = np.column_stack(predictions)
        return self.meta_learner.predict_proba(meta_features)
    
    def predict(self, X):
        return self.predict_proba(X)[:, 1] >= 0.5


class CaruanaEnsemble:
    """
    Caruana's Ensemble Selection with Replacement (2004).
    Greedy forward selection: repeatedly add the model that most improves 
    ensemble performance on a validation set (with replacement).
    """
    def __init__(self, base_estimators, n_iterations=50, metric='accuracy', 
                 holdout_size=0.2, random_state=42):
        self.base_estimators = base_estimators
        self.n_iterations = n_iterations
        self.metric = metric
        self.holdout_size = holdout_size
        self.random_state = random_state
        self.selected_models_ = []
        self.fitted_base_estimators_ = []
        
    def fit(self, X, y):
        # Split into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.holdout_size, stratify=y, random_state=self.random_state
        )
        
        # Train all base models and get validation predictions
        val_predictions = []
        for name, estimator in self.base_estimators:
            fitted_est = clone(estimator)
            fitted_est.fit(X_train, y_train)
            self.fitted_base_estimators_.append((name, fitted_est))
            
            if hasattr(fitted_est, 'predict_proba'):
                pred_proba = fitted_est.predict_proba(X_val)[:, 1]
            else:
                pred = fitted_est.decision_function(X_val)
                pred_proba = (pred - pred.min()) / (pred.max() - pred.min() + 1e-10)
            
            val_predictions.append(pred_proba)
        
        val_predictions = np.array(val_predictions)
        
        # Greedy forward selection with replacement
        ensemble_preds = np.zeros(len(y_val))
        best_score = 0
        
        for iteration in range(self.n_iterations):
            best_idx = None
            best_iter_score = best_score
            
            # Try adding each model
            for idx in range(len(self.base_estimators)):
                # Add this model's predictions to ensemble
                temp_preds = (ensemble_preds * iteration + val_predictions[idx]) / (iteration + 1)
                temp_binary = (temp_preds >= 0.5).astype(int)
                
                # Calculate score
                if self.metric == 'accuracy':
                    score = metrics.accuracy_score(y_val, temp_binary)
                elif self.metric == 'roc_auc':
                    score = metrics.roc_auc_score(y_val, temp_preds)
                else:
                    score = metrics.f1_score(y_val, temp_binary)
                
                # Track best
                if score > best_iter_score:
                    best_iter_score = score
                    best_idx = idx
            
            # Add best model to ensemble
            if best_idx is not None:
                self.selected_models_.append(best_idx)
                ensemble_preds = (ensemble_preds * iteration + val_predictions[best_idx]) / (iteration + 1)
                best_score = best_iter_score
            else:
                # No improvement, stop early
                break
        
        print(f"Caruana selected {len(self.selected_models_)} models over {self.n_iterations} iterations")
        print(f"Model selection counts: {dict(pd.Series([self.base_estimators[i][0] for i in self.selected_models_]).value_counts())}")
        
        return self
    
    def predict_proba(self, X):
        if not self.selected_models_:
            raise ValueError("Ensemble not fitted yet")
        
        # Average predictions from selected models
        predictions = []
        for idx in self.selected_models_:
            name, estimator = self.fitted_base_estimators_[idx]
            if hasattr(estimator, 'predict_proba'):
                pred = estimator.predict_proba(X)[:, 1]
            else:
                pred = estimator.decision_function(X)
                pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-10)
            predictions.append(pred)
        
        avg_pred = np.mean(predictions, axis=0)
        return np.column_stack([1 - avg_pred, avg_pred])
    
    def predict(self, X):
        return self.predict_proba(X)[:, 1] >= 0.5


# ============================================
# MODEL DEFINITIONS
# ============================================


# Define models with TUNED hyperparameters from RandomizedSearchCV
# Load tuned parameters dynamically
logreg_params = load_tuning_params('logistic')
lgb_params = load_tuning_params('lgb')
xgb_params = load_tuning_params('xgb')
catboost_params = load_tuning_params('catboost')
gradientboosting_params = load_tuning_params('gradientboosting')
linearsvc_params = load_tuning_params('linearsvc')

models = {
    'logreg': Pipeline([
        ('pre', preprocessor),
        # TUNED: Parameters loaded dynamically from tuning results JSON
        ('clf', LogisticRegression(**logreg_params))
    ]),
    'lgb': Pipeline([
        ('pre', preprocessor),
        # TUNED: Parameters loaded dynamically from LGB tuning results JSON
        ('clf', lgb.LGBMClassifier(**lgb_params))
    ])
}

# Add XGBoost - TUNED parameters loaded dynamically
models['xgb'] = Pipeline([
    ('pre', preprocessor),
    ('clf', xgb.XGBClassifier(n_estimators=341, learning_rate=0.0324, eval_metric='logloss',
                              verbosity=0, random_state=42, n_jobs=4,
                              reg_alpha=1.67, reg_lambda=2.89, subsample=0.733, colsample_bytree=0.666,
                              max_depth=7, min_child_weight=13, gamma=0.0694,
                              device='cuda' if USE_GPU else 'cpu'))
])

# Add CatBoost - TUNED parameters loaded dynamically
models['catboost'] = Pipeline([
    ('pre', preprocessor),
    ('clf', CatBoostClassifier(iterations=495, learning_rate=0.0373, depth=6,
                               random_state=42, verbose=0, thread_count=4,
                               l2_leaf_reg=2.56, bagging_temperature=1.40,
                               random_strength=0.90))
])

# Add GradientBoosting - TUNED parameters loaded dynamically
models['gradientboost'] = Pipeline([
    ('pre', preprocessor),
    ('clf', GradientBoostingClassifier(n_estimators=400, learning_rate=0.06572929284732229,
                                       max_depth=3, max_features='sqrt', min_impurity_decrease=0.005,
                                       min_samples_leaf=2, min_samples_split=22,
                                       subsample=0.7238915822865458, random_state=42))
])

# Add LinearSVC - TUNED parameters loaded dynamically (wrapped with CalibratedClassifierCV for predict_proba support)
models['linearsvc'] = Pipeline([
    ('pre', preprocessor),
    ('clf', CalibratedClassifierCV(
        LinearSVC(**linearsvc_params),
        cv=3, method='sigmoid'
    ))
])

# ExtraTrees - TUNED parameters (Best CV score: 0.8192)
# models['extratrees'] = Pipeline([
#     ('pre', preprocessor),
#     ('clf', ExtraTreesClassifier(n_estimators=422, bootstrap=False, criterion='entropy',
#                                   max_depth=15, max_features=0.7, min_impurity_decrease=8.83839297253796e-05,
#                                   min_samples_leaf=6, min_samples_split=5,
#                                   random_state=42, n_jobs=-1))
# ])
# models['svm_rbf'] = Pipeline([
#     ('pre', preprocessor),
#     ('clf', SVC(kernel='rbf', probability=True, C=1.0, gamma='scale', random_state=42))
# ])
# models['knn'] = Pipeline([
#     ('pre', preprocessor),
#     ('clf', KNeighborsClassifier(n_neighbors=50, weights='distance', p=2, leaf_size=33, algorithm='auto', n_jobs=-1))
# ])


# Stacking ensemble - Using TUNED base learners + NEW MODELS for diversity
# Note: Base estimators should NOT include preprocessing - StackingClassifier handles this via pipeline wrapper
# Note: LinearSVC wrapped in CalibratedClassifierCV to enable predict_proba
stack_estimators = [
    ('logreg', LogisticRegression(**logreg_params)),  # Remove n_jobs for base estimators
    ('lgb', lgb.LGBMClassifier(**lgb_params)),  # Remove n_jobs for base estimators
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

stack_clf = StackingClassifier(
    estimators=stack_estimators,
    final_estimator=LogisticRegression(random_state=42, solver='saga', max_iter=10000, penalty='elasticnet', C=0.0372, l1_ratio=0.321),
    cv=3,
    n_jobs=1,  # keep single-job to avoid GPU/parallel conflicts
    passthrough=False
)
# Wrap stacking in pipeline so preprocessing is done once before stacking
models['stacking'] = Pipeline([
    ('pre', preprocessor),
    ('stack', stack_clf)
])

# Voting classifier - Using TUNED base learners + NEW MODELS for diversity
# Note: Base estimators should NOT include preprocessing - VotingClassifier handles this via pipeline wrapper
# Note: LinearSVC wrapped in CalibratedClassifierCV to enable predict_proba for soft voting

voting_estimators = [
    ('logreg', LogisticRegression(**logreg_params)),  # Remove n_jobs for base estimators
    ('lgb', lgb.LGBMClassifier(**lgb_params)),  # Remove n_jobs for base estimators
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
                              device='cuda' if USE_GPU else 'cpu'))  # Remove n_jobs for base estimators
]

voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft', n_jobs=1)  # Use n_jobs=1 to avoid GPU conflicts
# Wrap voting in pipeline so preprocessing is done once before voting
models['voting'] = Pipeline([
    ('pre', preprocessor),
    ('vote', voting_clf)
])

# Add optimal weighted ensemble using pre-computed weights
models['weighted_optimal'] = Pipeline([
    ('pre', preprocessor),
    ('weighted', OptimalWeightedEnsemble(random_state=42))
])


# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
results = []

print('\nEvaluating models with 10-fold cross-validation...\n')

# If user requested a single model, filter the models dict
if args.model:
    requested = args.model.strip().lower()
    if requested not in models:
        print(f"Error: requested model '{requested}' not found. Available models: {list(models.keys())}")
        raise SystemExit(1)
    # Keep only the requested model
    models = {requested: models[requested]}
    print(f"Evaluating single model: {requested}")

# Run CV manually to show progress bars per model and per fold
per_fold_metrics = []
for name, mdl in models.items():
    print(f'Evaluating {name}...')
    accs = []
    precs = []
    recalls = []
    f1s = []
    aucs = []
    train_accs = []
    train_precs = []
    train_recalls = []
    train_f1s = []
    train_aucs = []
    with tqdm(total=cv.get_n_splits(), desc=f'{name} folds', unit='fold') as pbar_folds:
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            est = clone(mdl)
            X_tr, X_val = X[train_idx], X[test_idx]
            y_tr, y_val = y[train_idx], y[test_idx]
            clf = est
            if hasattr(est, 'named_steps') and 'clf' in getattr(est, 'named_steps'):
                clf = est.named_steps['clf']
            fit_kwargs = {}
            tq = None
            if isinstance(clf, lgb.LGBMClassifier):
                n_rounds = clf.get_params().get('n_estimators', None)
                if n_rounds:
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    def _lgb_tqdm_callback(env):
                        try:
                            tq.update(1)
                        except Exception:
                            pass
                    fit_kwargs['clf__callbacks'] = [_lgb_tqdm_callback]
            elif isinstance(clf, xgb.XGBClassifier):
                n_rounds = clf.get_params().get('n_estimators', None)
                if n_rounds:
                    tq = tqdm(total=n_rounds, desc=f'{name} fold{fold_idx} iters', leave=False)
                    class _XGBTqdm(xgb.callback.TrainingCallback):
                        def __init__(self, tq_):
                            self.tq = tq_
                        def after_iteration(self, model, epoch, evals_log=None):
                            try:
                                self.tq.update(1)
                            except Exception:
                                pass
                            return False
                    fit_kwargs['clf__callbacks'] = [ _XGBTqdm(tq) ]
            # Fit the estimator. For boosting models we try to enable early stopping
            # by fitting the preprocessor separately and calling the underlying
            # classifier.fit with eval_set and early_stopping_rounds. If that fails
            # we gracefully fall back to fitting the Pipeline as before.
            est_used = None
            if isinstance(clf, (lgb.LGBMClassifier, xgb.XGBClassifier)) and hasattr(est, 'named_steps'):
                # prepare preprocessor and transformed datasets
                pre = est.named_steps.get('pre', None)
                try:
                    pre_fitted = clone(pre)
                    pre_fitted.fit(X_tr)
                    X_tr_t = pre_fitted.transform(X_tr)
                    X_val_t = pre_fitted.transform(X_val)
                except Exception:
                    # if anything goes wrong, fallback to using raw arrays
                    pre_fitted = pre
                    X_tr_t = X_tr
                    X_val_t = X_val

                clf_orig = est.named_steps.get('clf', clf)
                clf_fitted = clone(clf_orig)

                # extract callbacks passed via pipeline-style kwargs
                callbacks = fit_kwargs.pop('clf__callbacks', None)
                early_rounds = 50
                try:
                    # Try direct classifier.fit with eval_set and early stopping
                    if isinstance(clf_fitted, lgb.LGBMClassifier):
                        if callbacks:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, callbacks=callbacks)
                        else:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds)
                    else:  # xgb.XGBClassifier
                        if callbacks:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, callbacks=callbacks, verbose=False)
                        else:
                            clf_fitted.fit(X_tr_t, y_tr, eval_set=[(X_val_t, y_val)], early_stopping_rounds=early_rounds, verbose=False)

                    # rebuild a fitted pipeline so downstream code can call predict/predict_proba
                    est_used = Pipeline([('pre', pre_fitted), ('clf', clf_fitted)])
                except TypeError as e:
                    # classifier wrapper didn't accept some args — fall back to pipeline.fit with or without callbacks
                    if callbacks:
                        fit_kwargs['clf__callbacks'] = callbacks
                    try:
                        est.fit(X_tr, y_tr, **fit_kwargs)
                        est_used = est
                    except TypeError as e2:
                        msg = str(e2)
                        if 'callbacks' in msg or 'callback' in msg:
                            fit_kwargs.pop('clf__callbacks', None)
                            try:
                                est.fit(X_tr, y_tr, **fit_kwargs)
                                est_used = est
                            except Exception:
                                est.fit(X_tr, y_tr)
                                est_used = est
                        else:
                            raise
                except Exception:
                    # any other error — fallback to pipeline.fit
                    try:
                        est.fit(X_tr, y_tr)
                        est_used = est
                    except Exception:
                        raise
            else:
                # Non-boosting estimators: fit the pipeline as usual, handling callbacks fallback
                try:
                    est.fit(X_tr, y_tr, **fit_kwargs)
                    est_used = est
                except TypeError as e:
                    msg = str(e)
                    if 'callbacks' in msg or 'callback' in msg:
                        fit_kwargs.pop('clf__callbacks', None)
                        try:
                            est.fit(X_tr, y_tr, **fit_kwargs)
                            est_used = est
                        except Exception:
                            est.fit(X_tr, y_tr)
                            est_used = est
                    else:
                        raise
            if tq is not None:
                try:
                    tq.close()
                except Exception:
                    pass
            # Use the estimator that was actually fitted (might be a rebuilt pipeline for boosters)
            est_for_preds = est_used if est_used is not None else est
            # Validation predictions and metrics
            if hasattr(est_for_preds, 'predict_proba'):
                y_pred = est_for_preds.predict(X_val)
                try:
                    y_prob = est_for_preds.predict_proba(X_val)[:, 1]
                except Exception:
                    if hasattr(est_for_preds, 'decision_function'):
                        y_prob = est_for_preds.decision_function(X_val)
                    else:
                        y_prob = y_pred
            else:
                y_pred = est_for_preds.predict(X_val)
                if hasattr(est_for_preds, 'decision_function'):
                    y_prob = est_for_preds.decision_function(X_val)
                else:
                    y_prob = y_pred
            accs.append(metrics.accuracy_score(y_val, y_pred))
            precs.append(metrics.precision_score(y_val, y_pred, zero_division=0))
            recalls.append(metrics.recall_score(y_val, y_pred, zero_division=0))
            f1s.append(metrics.f1_score(y_val, y_pred, zero_division=0))
            try:
                aucs.append(metrics.roc_auc_score(y_val, y_prob))
            except Exception:
                aucs.append(0.0)
            # Training predictions and metrics
            y_pred_train = est_for_preds.predict(X_tr)
            try:
                y_prob_train = est_for_preds.predict_proba(X_tr)[:, 1]
            except Exception:
                if hasattr(est_for_preds, 'decision_function'):
                    y_prob_train = est_for_preds.decision_function(X_tr)
                else:
                    y_prob_train = y_pred_train
            train_accs.append(metrics.accuracy_score(y_tr, y_pred_train))
            train_precs.append(metrics.precision_score(y_tr, y_pred_train, zero_division=0))
            train_recalls.append(metrics.recall_score(y_tr, y_pred_train, zero_division=0))
            train_f1s.append(metrics.f1_score(y_tr, y_pred_train, zero_division=0))
            try:
                train_aucs.append(metrics.roc_auc_score(y_tr, y_prob_train))
            except Exception:
                train_aucs.append(0.0)
            # Save per-fold metrics for later analysis/plotting
            per_fold_metrics.append({
                'model': name,
                'fold': fold_idx,
                'train_accuracy': train_accs[-1],
                'train_precision': train_precs[-1],
                'train_recall': train_recalls[-1],
                'train_f1': train_f1s[-1],
                'train_roc_auc': train_aucs[-1],
                'val_accuracy': accs[-1],
                'val_precision': precs[-1],
                'val_recall': recalls[-1],
                'val_f1': f1s[-1],
                'val_roc_auc': aucs[-1]
            })
            pbar_folds.update(1)
    row = {
        'model': name,
        'accuracy_mean': np.mean(accs),
        'accuracy_std': np.std(accs),
        'precision_mean': np.mean(precs),
        'recall_mean': np.mean(recalls),
        'f1_mean': np.mean(f1s),
        'roc_auc_mean': np.mean(aucs)
    }
    results.append(row)
    print(f'✓ {name} done (accuracy_mean: {row["accuracy_mean"]:.4f})')

# Save report
df_report = pd.DataFrame(results).sort_values('roc_auc_mean', ascending=False)
df_report.to_csv(REPORT_CSV, index=False)


print('\n' + '='*70)
print('MODEL COMPARISON RESULTS (sorted by ROC-AUC)')
print('='*70)
print(df_report.to_string(index=False))
print('='*70)

# Save per-fold metrics for learning curve analysis
per_fold_metrics_df = pd.DataFrame(per_fold_metrics)
per_fold_metrics_df.to_csv('reports/learning_curves.csv', index=False)
print('\nSaved per-fold training/validation metrics to reports/learning_curves.csv')

def plot_learning_curves(csv_path='reports/learning_curves.csv', out_dir='reports'):
    df = pd.read_csv(csv_path)
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    models = df['model'].unique()
    for model in models:
        df_model = df[df['model'] == model]
        folds = df_model['fold'].values
        for metric in metrics:
            plt.figure(figsize=(7, 5))
            plt.plot(folds, df_model[f'train_{metric}'], marker='o', label=f'Train {metric}')
            plt.plot(folds, df_model[f'val_{metric}'], marker='o', label=f'Val {metric}')
            plt.title(f'{model} - {metric.capitalize()} per Fold')
            plt.xlabel('Fold')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            out_path = os.path.join(out_dir, f'{model}_learning_curve_{metric}.png')
            plt.savefig(out_path)
            plt.close()
            print(f'Saved plot: {out_path}')

print('\nGenerating learning curve plots...')
plot_learning_curves()

# Train all models on full dataset and save them
print(f"\nTraining all models on full dataset and saving...")
trained_models = {}

for name, mdl in models.items():
    print(f"Training {name} on full dataset...")
    mdl_clone = clone(mdl)
    mdl_clone.fit(X, y)
    trained_models[name] = mdl_clone
    
    # Save each model
    model_path = os.path.join(MODEL_DIR, f'{name}.joblib')
    print(f"Saving {name} to {model_path}...")
    joblib.dump(mdl_clone, model_path)
    print(f'✓ {name} saved successfully!')

# Identify and save the best model separately with _best suffix
best_name = df_report.iloc[0]['model']
best_auc = df_report.iloc[0]['roc_auc_mean']

print(f"\n✓ Best model: {best_name} (AUC: {best_auc:.4f})")
best_model_path = os.path.join(MODEL_DIR, f'{best_name}_best.joblib')
print(f"Saving best model to {best_model_path}...")
joblib.dump(trained_models[best_name], best_model_path)

# --- SAVE FEATURES FOR LATER ANALYSIS ---
best_features_path = os.path.join(MODEL_DIR, f'{best_name}_best_features.joblib')
print(f"Saving feature list for best model to {best_features_path}...")
joblib.dump(features, best_features_path) # 'features' is the list of column names
# --- END ADDITION ---

print('✓ Best model saved successfully!')

print('\nDone! You can now run make_submission_best.py to generate predictions.')
