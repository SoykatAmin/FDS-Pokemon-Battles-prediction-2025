import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from load_data import load_train_data, load_test_data, inspect_first_battle
from features import create_simple_features
from train_model import train_model
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from generate_submission import generate_submission

# Define file paths
train_file_path = os.path.join('dataset', 'train.jsonl')
test_file_path = os.path.join('dataset', 'test.jsonl')

# Load data
train_data = load_train_data(train_file_path)
if train_data is None:
    exit(1)

test_data = load_test_data(test_file_path)
if test_data is None:
    exit(1)

# Inspect first battle
inspect_first_battle(train_data)

# Split training data into train and validation sets (80% train, 20% validation)
train_data_split, val_data = train_test_split(train_data, test_size=0.2, random_state=42)

# Create features
print("Processing training data...")
train_df = create_simple_features(train_data_split)

print("\nProcessing validation data...")
val_df = create_simple_features(val_data)

print("\nProcessing test data...")
test_df = create_simple_features(test_data)

print("\nTraining features preview:")
print(train_df.head())

# Prepare data for training
features = [col for col in train_df.columns if col not in ['battle_id', 'player_won']]
X_train = train_df[features]
y_train = train_df['player_won']
X_val = val_df[features]
y_val = val_df['player_won']
X_test = test_df[features]

# Build preprocessing + model pipeline (impute missing values, scale, then train)
numeric_features = features  # all columns are numeric in our current feature set

preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(random_state=42, solver='saga', max_iter=10000, n_jobs=-1))
])

# Train pipeline
print('Training pipeline (preprocessing + LogisticRegression)...')
pipeline.fit(X_train, y_train)
model = pipeline

# Evaluate on validation set
print("Evaluating on validation set...")
val_predictions = model.predict(X_val)
val_probabilities = model.predict_proba(X_val)[:, 1]  # For AUC-ROC

val_accuracy = accuracy_score(y_val, val_predictions)
val_precision = precision_score(y_val, val_predictions)
val_recall = recall_score(y_val, val_predictions)
val_f1 = f1_score(y_val, val_predictions)
val_auc = roc_auc_score(y_val, val_probabilities)

print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Validation Precision: {val_precision:.4f}")
print(f"Validation Recall: {val_recall:.4f}")
print(f"Validation F1-Score: {val_f1:.4f}")
print(f"Validation AUC-ROC: {val_auc:.4f}")

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_val, val_predictions)
print(cm)

# Cross-validation for more robust evaluation
print("\nPerforming cross-validation...")
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
print(f"Cross-validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Check for overfitting - evaluate on training set
train_predictions = model.predict(X_train)
train_accuracy = accuracy_score(y_train, train_predictions)
print(f"\nTraining Accuracy: {train_accuracy:.4f}")
if train_accuracy > val_accuracy + 0.05:  # If train accuracy is much higher
    print("Warning: Possible overfitting detected!")

# Generate submission
generate_submission(model, X_test, test_df)