import os
import glob
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from load_data import load_test_data
from features import create_simple_features

# Helper function for preprocessing
def to_numpy(X):
    return X.values if hasattr(X, 'values') else X

# Paths
TEST_PATH = os.path.join('dataset', 'test.jsonl')
MODEL_DIR = 'models'
REPORT_PATH = 'reports/model_comparison.csv'

# Find the best model file
model_files = glob.glob(os.path.join(MODEL_DIR, '*_best.joblib'))

if not model_files:
    print("❌ ERROR: No trained model found!")
    print("\nYou need to train models first by running:")
    print("  python train_compare_models.py")
    print("\nThis will evaluate all models and save the best one.")
    exit(1)

if len(model_files) > 1:
    print(f"⚠️  Warning: Found {len(model_files)} models. Using the first one.")
    print(f"Models found: {[os.path.basename(f) for f in model_files]}")

# Load the model
model_path = model_files[0]
model_name = os.path.basename(model_path).replace('_best.joblib', '')

print(f'\n=== Loading Best Model ===')
print(f'Model: {model_name}')
print(f'Path: {model_path}')

# Show model comparison results if available
if os.path.exists(REPORT_PATH):
    print('\nModel Performance Comparison:')
    report_df = pd.read_csv(REPORT_PATH)
    print(report_df.to_string(index=False))
    print(f'\n✓ Best model by ROC-AUC: {report_df.iloc[0]["model"]}')

best_model = joblib.load(model_path)
print(f'✓ Model loaded successfully')

# Preprocessing pipeline (kept for compatibility but we won't re-fit it here)
preprocessor = Pipeline([
    ('to_numpy', FunctionTransformer(to_numpy, validate=False)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Load and featurize test data
print('\n=== Processing Test Data ===')
print('Loading test set...')
test_data = load_test_data(TEST_PATH)
if test_data is None:
    print("❌ ERROR: Could not load test data")
    exit(1)

print(f'✓ Loaded {len(test_data)} test battles')
print('Extracting features...')
test_df = create_simple_features(test_data)
print(f'✓ Created {len(test_df.columns)} features')

# Prepare features
TOP_K_FEATURES = 250
FEATURE_IMPORTANCE_CSV = os.path.join('reports', 'feature_importances.csv')

# all available features in dataframe
all_features = [c for c in test_df.columns if c not in ['battle_id', 'player_won']]

# Try to load top features produced by feature_selection.py
top_features = None
if os.path.exists(FEATURE_IMPORTANCE_CSV):
    try:
        df_imp = pd.read_csv(FEATURE_IMPORTANCE_CSV)
        if 'feature' in df_imp.columns:
            if 'selected' in df_imp.columns and 'ranking' in df_imp.columns:
                sel = df_imp[df_imp['selected'] == True]
                if not sel.empty:
                    df_top = sel.sort_values('ranking', ascending=True)
                    top_features = df_top['feature'].tolist()[:TOP_K_FEATURES]
            else:
                top_features = df_imp['feature'].tolist()[:TOP_K_FEATURES]
    except Exception as e:
        print(f"Warning: couldn't read feature importances file: {e}")

if top_features:
    # keep only features that actually exist in the dataframe, preserving order
    features = [f for f in top_features if f in all_features]
    if len(features) == 0:
        print('Warning: top features file found but none match available features; using all features instead.')
        features = all_features
    else:
        print(f'Using top {len(features)} features from {FEATURE_IMPORTANCE_CSV}')
else:
    features = all_features
    print(f'No feature importance file found; using all {len(features)} features')

# Preprocess test data
print('Preparing test features for model input...')

# Align test dataframe columns with what the model expects
def _get_model_feature_names(model):
    # Try to find explicit feature names the model was trained with
    # Check preprocessor inside pipeline first
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None:
            # direct attribute (newer sklearn)
            if hasattr(pre, 'feature_names_in_'):
                return list(pre.feature_names_in_)
            # check nested steps (e.g., SimpleImputer inside pre)
            if hasattr(pre, 'steps'):
                for _, step in getattr(pre, 'steps'):
                    if hasattr(step, 'feature_names_in_'):
                        return list(step.feature_names_in_)
    # fallback: check pipeline or estimator itself
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    return None

def _get_model_n_features(model):
    # Try to extract n_features_in_ from preprocessor or estimator
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None and hasattr(pre, 'n_features_in_'):
            return int(pre.n_features_in_)
        for _, step in model.named_steps.items():
            if hasattr(step, 'n_features_in_'):
                return int(step.n_features_in_)
    if hasattr(model, 'n_features_in_'):
        return int(model.n_features_in_)
    return None

model_feature_names = _get_model_feature_names(best_model)
if model_feature_names is not None:
    # Ensure all required columns exist in test_df; if missing, add them as NaN
    missing = [c for c in model_feature_names if c not in test_df.columns]
    if missing:
        print(f"Warning: model expects {len(model_feature_names)} features but {len(missing)} are missing; filling with NaN for those columns.")
        add = pd.DataFrame({c: np.nan for c in missing}, index=test_df.index)
        test_df = pd.concat([test_df, add], axis=1)
    X_test = test_df[model_feature_names].values
else:
    required_n = _get_model_n_features(best_model)
    if required_n is not None:
        # If we have fewer available features than required, pad with NaN columns
        if len(features) < required_n:
            print(f"Warning: model expects {required_n} features but only {len(features)} are available; padding with NaN.")
            df_sel = test_df[features].copy()
            n_missing = required_n - len(features)
            add = pd.DataFrame({f'__pad_{i}': np.nan for i in range(n_missing)}, index=df_sel.index)
            df_sel = pd.concat([df_sel, add], axis=1)
            X_test = df_sel.iloc[:, :required_n].values
        else:
            X_test = test_df[features].iloc[:, :required_n].values
    else:
        # Last resort: use all selected features
        X_test = test_df[features].values

# Generate predictions
print('\n=== Generating Predictions ===')
print('Predicting battle outcomes...')
preds = best_model.predict(X_test)

# Get prediction distribution
wins = sum(preds)
losses = len(preds) - wins
print(f'✓ Predictions complete')
print(f'  - Player wins:   {wins} ({wins/len(preds)*100:.1f}%)')
print(f'  - Player losses: {losses} ({losses/len(preds)*100:.1f}%)')

# Create submission file
print('\n=== Creating Submission ===')
submission_filename = f'submission_{model_name}.csv'
sub_df = pd.DataFrame({
    'battle_id': test_df['battle_id'], 
    'player_won': preds
})
sub_df.to_csv(submission_filename, index=False)

print(f'✓ Submission file created: {submission_filename}')
print(f'✓ Total predictions: {len(sub_df)}')
print('\nPreview:')
print(sub_df.head(10))
print('\nDone! ✓')
