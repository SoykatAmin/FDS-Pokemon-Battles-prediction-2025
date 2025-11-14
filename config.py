"""
Configuration module.

Holds all paths, GPU detection, and hyperparameter loading logic.
"""

import os
import json
import torch

# --- GPU Detection ---
try:
    USE_GPU = torch.cuda.is_available()
    if USE_GPU:
        print("GPU detected! Will use GPU acceleration for compatible models.")
    else:
        print("No GPU detected. Using CPU.")
except ImportError:
    USE_GPU = False
    print("PyTorch not installed. Using CPU.")

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
TUNING_DIR = os.path.join(BASE_DIR, 'config') # Dir for hyperparameter JSONs

TRAIN_PATH = os.path.join(DATASET_DIR, 'train.jsonl')
TEST_PATH = os.path.join(DATASET_DIR, 'test.jsonl')

REPORT_CSV = os.path.join(REPORTS_DIR, 'model_comparison.csv')
LEARNING_CURVES_CSV = os.path.join(REPORTS_DIR, 'learning_curves.csv')
FEATURE_IMPORTANCE_CSV = os.path.join(REPORTS_DIR, 'feature_importances.csv') # Default

# --- Directory Creation ---
# Ensure these directories exist when the module is imported
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def load_tuning_params(model_name='logistic', use_gpu=USE_GPU):
    """
    Load tuned hyperparameters from JSON files dynamically.
    
    Looks for 'config/{model_name}_tuning_results.json' or 
    'config/{model_name}_tuning_results_manual.json'.
    
    Args:
        model_name (str): The name of the model (e.g., 'logistic', 'lgb').
        use_gpu (bool): Flag to set device-specific parameters.

    Returns:
        dict: A dictionary of hyperparameters for the model.
    """
    tuning_file = os.path.join(TUNING_DIR, f'{model_name}_tuning_results.json')

    if os.path.exists(tuning_file):
        try:
            with open(tuning_file, 'r') as f:
                results = json.load(f)
                params = results['best_performance']['best_params']
                
                if model_name == 'logistic':
                    lr_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    lr_params.setdefault('random_state', 42)
                    lr_params.setdefault('solver', 'saga')
                    lr_params.setdefault('max_iter', 10000)
                    lr_params.setdefault('n_jobs', -1)
                    if lr_params.get('class_weight') is None: lr_params['class_weight'] = None
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return lr_params
                
                elif model_name in ['lgb', 'lightgbm']:
                    lgb_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    lgb_params.setdefault('random_state', 42)
                    lgb_params.setdefault('verbosity', -1)
                    lgb_params.setdefault('n_jobs', -1)
                    lgb_params.setdefault('force_col_wise', True)
                    if lgb_params.get('class_weight') is None: lgb_params['class_weight'] = None
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return lgb_params
                    
                elif model_name in ['xgb', 'xgboost']:
                    xgb_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    xgb_params.setdefault('random_state', 42)
                    xgb_params.setdefault('eval_metric', 'logloss')
                    xgb_params.setdefault('verbosity', 0)
                    xgb_params.setdefault('n_jobs', 4)
                    xgb_params.setdefault('device', 'cuda' if use_gpu else 'cpu')
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return xgb_params
                    
                elif model_name in ['catboost', 'catboostclassifier']:
                    cat_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    cat_params.setdefault('random_state', 42)
                    cat_params.setdefault('verbose', 0)
                    cat_params.setdefault('thread_count', 4)
                    if use_gpu:
                        cat_params.setdefault('task_type', 'GPU')
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return cat_params
                    
                elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
                    gb_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    gb_params.setdefault('random_state', 42)
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return gb_params
                    
                elif model_name in ['linearsvc', 'svm_linear']:
                    svm_params = {k.replace('clf__', ''): v for k, v in params.items() if k.startswith('clf__')}
                    svm_params.setdefault('random_state', 42)
                    svm_params.setdefault('max_iter', 10000)
                    if svm_params.get('class_weight') is None: svm_params['class_weight'] = None
                    print(f"✅ Loaded {model_name} parameters from {tuning_file}")
                    return svm_params
                    
        except Exception as e:
            print(f"Warning: Could not load parameters from {tuning_file}: {e}")
    
    # --- Fallback to default parameters ---
    print(f"⚠️  No tuning results found for {model_name}, using default parameters")
    if model_name == 'logistic':
        return {'random_state': 42, 'solver': 'saga', 'max_iter': 10000, 'n_jobs': -1, 'penalty': 'elasticnet', 'C': 0.1, 'l1_ratio': 0.3}
    elif model_name in ['lgb', 'lightgbm']:
        return {'random_state': 42, 'verbosity': -1, 'n_jobs': -1, 'force_col_wise': True, 'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': -1}
    elif model_name in ['xgb', 'xgboost']:
        return {'random_state': 42, 'eval_metric': 'logloss', 'verbosity': 0, 'n_jobs': 4, 'n_estimators': 1000, 'learning_rate': 0.05, 'max_depth': 6, 'device': 'cuda' if use_gpu else 'cpu'}
    elif model_name in ['catboost', 'catboostclassifier']:
        params = {'random_state': 42, 'verbose': 0, 'thread_count': 4, 'iterations': 1000, 'learning_rate': 0.05, 'depth': 6}
        if use_gpu:
            params['task_type'] = 'GPU'
        return params
    elif model_name in ['gradientboosting', 'gradientboostingclassifier', 'gradientboost']:
        return {'random_state': 42, 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3}
    elif model_name in ['linearsvc', 'svm_linear']:
        return {'random_state': 42, 'max_iter': 10000, 'C': 1.0, 'dual': 'auto'}
    return {}