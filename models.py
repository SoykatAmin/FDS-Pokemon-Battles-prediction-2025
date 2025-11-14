"""
Model Definitions module.

Defines all model pipelines.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone as sk_clone
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from config import load_tuning_params, USE_GPU
from data_processing import get_preprocessor

def get_models():
    """
    Loads hyperparameters and returns a dictionary of all model pipelines.

    Returns:
        dict: A dictionary where keys are model names (str) 
              and values are scikit-learn Pipeline objects.
    """
    
    print("Loading model hyperparameters...")
    # Load tuned parameters
    logreg_params = load_tuning_params('logistic', USE_GPU)
    lgb_params = load_tuning_params('lgb', USE_GPU)
    xgb_params = load_tuning_params('xgb', USE_GPU)
    catboost_params = load_tuning_params('catboost', USE_GPU)
    gradientboosting_params = load_tuning_params('gradientboosting', USE_GPU)
    linearsvc_params = load_tuning_params('linearsvc', USE_GPU)

    # Get the shared preprocessor
    preprocessor = get_preprocessor()

    # --- Define Base Models ---
    models = {
        'logreg': Pipeline([
            ('pre', preprocessor),
            ('clf', LogisticRegression(**logreg_params))
        ]),
        'lgb': Pipeline([
            ('pre', preprocessor),
            ('clf', lgb.LGBMClassifier(**lgb_params))
        ]),
        'xgb': Pipeline([
            ('pre', preprocessor),
            ('clf', xgb.XGBClassifier(**xgb_params))
        ]),
        'catboost': Pipeline([
            ('pre', preprocessor),
            ('clf', CatBoostClassifier(**catboost_params))
        ]),
        'gradientboost': Pipeline([
            ('pre', preprocessor),
            ('clf', GradientBoostingClassifier(**gradientboosting_params))
        ]),
        'linearsvc': Pipeline([
            ('pre', preprocessor),
            ('clf', CalibratedClassifierCV(LinearSVC(**linearsvc_params), cv=3, method='sigmoid'))
        ])
    }
    
    print("Defining ensemble models...")
    # --- Define Stacking Ensemble ---
    # Base estimators for ensembles should not include preprocessing
    # They are fitted on data that is *already* preprocessed by the main pipeline
    stack_estimators = [
        ('logreg', LogisticRegression(**{**logreg_params, 'n_jobs': 1})),
        ('lgb', lgb.LGBMClassifier(**{**lgb_params, 'n_jobs': 1})),
        ('catboost', CatBoostClassifier(**{**catboost_params, 'thread_count': 1})),
        ('gradientboost', GradientBoostingClassifier(**gradientboosting_params)),
        ('xgb', xgb.XGBClassifier(**{**xgb_params, 'n_jobs': 1, 'device': 'cpu'})) # Stack on CPU
    ]
    
    stack_clf = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=LogisticRegression(random_state=42, solver='saga', max_iter=10000, penalty='elasticnet', C=0.0372, l1_ratio=0.321),
        cv=3,
        n_jobs=1, # Stacking CV is sequential
        passthrough=False
    )
    models['stacking'] = Pipeline([
        ('pre', preprocessor),
        ('stack', stack_clf)
    ])

    # --- Define Voting Ensemble ---
    # Need to re-define models for VotingClassifier inside the pipeline
    # We create a pipeline for *each* estimator in the VotingClassifier
    
    # Note: VotingClassifier in a Pipeline is tricky.
    # A simpler VotingClassifier *outside* the pipeline (like Stacking) is more robust.
    # We define estimators *with preprocessing* for the VotingClassifier's list
    
    voting_estimators = [
        ('logreg', LogisticRegression(**{**logreg_params, 'n_jobs': 1})),
        ('lgb', lgb.LGBMClassifier(**{**lgb_params, 'n_jobs': 1})),
        ('catboost', CatBoostClassifier(**{**catboost_params, 'thread_count': 1})),
        ('gradientboost', GradientBoostingClassifier(**gradientboosting_params)),
        ('xgb', xgb.XGBClassifier(**{**xgb_params, 'n_jobs': 1, 'device': 'cpu'})),
        ('linearsvc', CalibratedClassifierCV(LinearSVC(**{**linearsvc_params, 'max_iter': 10000}), cv=3, method='sigmoid'))
    ]

    voting_clf = VotingClassifier(
        estimators=voting_estimators,
        voting='soft',
        n_jobs=1 # Parallelize at the fold level, not here
    )
    
    # The VotingClassifier *replaces* the single model pipeline
    # It does NOT go inside another pipeline, as its estimators
    # already *contain* the preprocessing.
    models['voting'] = voting_clf
    
    print(f"Loaded {len(models)} models: {list(models.keys())}")
    return models