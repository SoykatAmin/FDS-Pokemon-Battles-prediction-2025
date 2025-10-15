
import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from preprocessing_utils import to_numpy
from load_data import load_train_data, load_test_data
from features import create_simple_features
from train_compare_models import stack_clf

TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
TEST_PATH = os.path.join('dataset', 'test.jsonl')

# Preprocessing pipeline (must match training)
preprocessor = Pipeline([
	('to_numpy', FunctionTransformer(to_numpy, validate=False)),
	('imputer', SimpleImputer(strategy='median')),
	('scaler', StandardScaler())
])

# Load train and test
train_data = load_train_data(TRAIN_PATH)
print('Featurizing train...')
train_df = create_simple_features(train_data)
features = [c for c in train_df.columns if c not in ['battle_id', 'player_won']]
X = preprocessor.fit_transform(train_df[features])
y = train_df['player_won'].values

# Fit stacking classifier on full train
print('Training stacking classifier on full data...')
stacking_model = stack_clf
stacking_model.fit(X, y)

# Save model
os.makedirs('models', exist_ok=True)
joblib.dump(stacking_model, os.path.join('models', 'stacking_full.joblib'))

# Load and featurize test
print('Loading and featurizing test set...')
test_data = load_test_data(TEST_PATH)
test_df = create_simple_features(test_data)
X_test = preprocessor.transform(test_df[features])

# Predict and write submission
print('Predicting on test set...')
preds = stacking_model.predict(X_test)
sub_df = pd.DataFrame({'battle_id': test_df['battle_id'], 'player_won': preds})
sub_df.to_csv('submission_stacking.csv', index=False)
print("Wrote submission_stacking.csv")
