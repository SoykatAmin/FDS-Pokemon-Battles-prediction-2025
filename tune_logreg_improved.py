import os
import json
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
OUT_DIR = 'tuning'
os.makedirs(OUT_DIR, exist_ok=True)

def build_pipeline():
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1))
    ])
    return pipe

def main():
    print('Loading and building features...')
    train_data = load_train_data(TRAIN_PATH)
    df = create_simple_features(train_data)
    # keep interaction features enabled (they helped before)
    df = add_interaction_features(df)
    X = df[[c for c in df.columns if c not in ['battle_id', 'player_won']]].values
    y = df['player_won'].values

    pipe = build_pipeline()

    # Candidate values
    C_values = np.logspace(-4, 1, 60)
    l1_ratios = np.linspace(0.1, 0.9, 9)
    param_dist = {
        'clf__C': C_values,
        'clf__penalty': ['l2', 'l1', 'elasticnet'],
        'clf__l1_ratio': l1_ratios,
        'clf__class_weight': [None, 'balanced']
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=80, scoring='roc_auc',
                            n_jobs=-1, cv=cv, random_state=42, verbose=2, return_train_score=True)

    print('Starting randomized search for LogisticRegression...')
    rs.fit(X, y)

    best = rs.best_score_
    best_params = rs.best_params_
    print(f'Best CV ROC-AUC: {best:.6f}')
    print('Best params:')
    print(best_params)

    out = {
        'best_score': float(best),
        'best_params': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in best_params.items()}
    }
    out_path = os.path.join(OUT_DIR, 'logreg_improved_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Results saved to {out_path}')

    # Also write full cv results to CSV for inspection
    try:
        import pandas as pd
        cvres = pd.DataFrame(rs.cv_results_)
        cvres_path = os.path.join(OUT_DIR, 'logreg_improved_cv_results.csv')
        cvres.to_csv(cvres_path, index=False)
        print(f'Full CV results saved to {cvres_path}')
    except Exception:
        pass

if __name__ == '__main__':
    main()
