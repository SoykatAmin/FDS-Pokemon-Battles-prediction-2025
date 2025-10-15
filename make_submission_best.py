import os
import glob
import joblib
import pandas as pd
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

# Preprocessing pipeline (must match training)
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
features = [c for c in test_df.columns if c not in ['battle_id', 'player_won']]
print(f'✓ Using {len(features)} features for prediction')

# Preprocess test data
print('Preprocessing test features...')
X_test = preprocessor.fit_transform(test_df[features])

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
