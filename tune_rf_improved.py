"""
Improved Random Forest tuning with aggressive parameter search.
Focus on reducing RF's performance gap with other models.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from load_data import load_train_data
from features import create_simple_features

# Paths
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
TUNE_DIR = 'tuning'
os.makedirs(TUNE_DIR, exist_ok=True)

# Load and featurize
print('Loading data...')
train_data = load_train_data(TRAIN_PATH)
print('Creating features...')
train_df = create_simple_features(train_data)
features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X_full = train_df[features]
y_full = train_df['player_won']

# Check class balance
print(f'Class distribution: {y_full.value_counts().to_dict()}')
print(f'Class balance: {y_full.mean():.4f}')

# Use a larger subset for more reliable RF tuning
RANDOM_SEED = 42
SUBSET_N = 3000  # Increased from 2000
if len(X_full) > SUBSET_N:
    np.random.seed(RANDOM_SEED)
    idx = np.random.choice(len(X_full), size=SUBSET_N, replace=False)
    X = X_full.iloc[idx].copy()
    y = y_full.iloc[idx].copy()
else:
    X = X_full.copy()
    y = y_full.copy()

# convert to numpy arrays
X = X.values if hasattr(X, 'values') else X
y = y.values if hasattr(y, 'values') else y

def to_numpy_func(X):
    return X.values if hasattr(X, 'values') else X

preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(to_numpy_func, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)  # Increased folds from 3 to 5

# IMPROVED RandomForest parameter search
# Key changes:
# 1. More estimators (up to 1000)
# 2. Try different criteria (gini vs entropy)
# 3. Try class_weight balancing
# 4. More aggressive max_features for diversity
# 5. Try ccp_alpha for cost-complexity pruning
# 6. More min_samples configurations

rf_pipeline = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1))])

rf_param_dist = {
    # More trees - RF often benefits from this
    'clf__n_estimators': [400, 500, 600, 700, 800, 1000],
    
    # Try both splitting criteria
    'clf__criterion': ['gini', 'entropy'],
    
    # Depth - go deeper than before
    'clf__max_depth': [12, 15, 18, 20, 25, None],
    
    # Regularization via min samples
    'clf__min_samples_split': [5, 8, 10, 12, 15, 18, 20],
    'clf__min_samples_leaf': [1, 2, 3, 4, 5],
    
    # Feature sampling - more aggressive to increase diversity
    'clf__max_features': [0.3, 0.4, 0.5, 0.6, 'sqrt', 'log2'],
    
    # Always use bootstrap for RF
    'clf__bootstrap': [True],
    
    # Impurity-based regularization
    'clf__min_impurity_decrease': [0.0, 0.0001, 0.0005, 0.001],
    
    # Cost-complexity pruning (new!)
    'clf__ccp_alpha': [0.0, 0.0001, 0.0005, 0.001],
    
    # Class weight balancing (new!)
    'clf__class_weight': [None, 'balanced', 'balanced_subsample'],
    
    # Max samples for each tree (new! - can help with generalization)
    'clf__max_samples': [0.7, 0.8, 0.9, None],
}

# Increased iterations to explore the larger parameter space
rf_search = RandomizedSearchCV(
    rf_pipeline, 
    param_distributions=rf_param_dist, 
    n_iter=80,  # Doubled from 40
    scoring='roc_auc', 
    cv=cv, 
    n_jobs=4, 
    random_state=RANDOM_SEED, 
    verbose=2
)

print('='*80)
print('Tuning RandomForest with IMPROVED parameter space...')
print(f'Search space size: ~{80} configurations (from expanded distributions)')
print(f'CV folds: {cv.n_splits}')
print(f'Training samples: {len(X)}')
print('='*80)

rf_search.fit(X, y)

print('\n' + '='*80)
print('RESULTS:')
print('='*80)
print(f'Best RF params: {rf_search.best_params_}')
print(f'Best RF score: {rf_search.best_score_:.6f}')
print('='*80)

# Save results
joblib.dump(rf_search.best_estimator_, os.path.join(TUNE_DIR, 'rf_improved_best.joblib'))
results_df = pd.DataFrame(rf_search.cv_results_)
results_df.to_csv(os.path.join(TUNE_DIR, 'rf_improved_search_results.csv'), index=False)

# Print top 10 configurations
print('\nTop 10 configurations:')
top10 = results_df.nsmallest(10, 'rank_test_score')[['rank_test_score', 'mean_test_score', 'std_test_score', 'params']]
for idx, row in top10.iterrows():
    print(f"Rank {row['rank_test_score']}: Score={row['mean_test_score']:.6f} (±{row['std_test_score']:.6f})")
    print(f"  Params: {row['params']}")

print('\n' + '='*80)
print('Improved RF tuning complete!')
print(f"Results saved to: {os.path.join(TUNE_DIR, 'rf_improved_search_results.csv')}")
print('='*80)
