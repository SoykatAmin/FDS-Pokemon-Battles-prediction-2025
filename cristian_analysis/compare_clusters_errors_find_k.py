import joblib
import os
import pandas as pd
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# --- Import your custom functions ---
try:
    from load_data import load_train_data
    from features import create_simple_features, add_interaction_features
except ImportError:
    print("Error: Could not import 'load_data.py' or 'features.py'.")
    print("Please ensure these files are in '..' or in your PYTHONPATH.")
    sys.exit(1)

# --- Configuration ---
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
MODEL_DIR = 'models'
BEST_MODEL_NAME = 'stacking_best.joblib' # <-- Needs your model
BEST_FEATURES_PATH = os.path.join(MODEL_DIR, 'stacking_best_features.joblib')
MODEL_PATH = os.path.join(MODEL_DIR, BEST_MODEL_NAME)

# Define the range of k values to test
MIN_K = 2
MAX_K = 15
K_RANGE = range(MIN_K, MAX_K + 1)
# ---

os.makedirs('reports', exist_ok=True) 

# --- 1. Load Model and Feature List ---
print(f"Loading model {MODEL_PATH}...")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}")
    sys.exit(1)

print(f"Loading feature list from {BEST_FEATURES_PATH}...")
try:
    features = joblib.load(BEST_FEATURES_PATH)
    print(f"Successfully loaded {len(features)} features.")
except FileNotFoundError:
    print(f"Error: Feature list not found at {BEST_FEATURES_PATH}")
    sys.exit(1)

# --- 2. Re-create the training data ---
print("Loading training data and creating all features...")
train_data = load_train_data(TRAIN_PATH)
base_feature_df = create_simple_features(train_data)
full_feature_df = add_interaction_features(base_feature_df) 

analysis_df = full_feature_df[features].copy()

# Add 'player_won'
if 'player_won' in base_feature_df.columns:
    analysis_df['player_won'] = base_feature_df['player_won']
else:
    print("Error: 'player_won' not in base_feature_df.")
    sys.exit(1)

X = analysis_df[features].values
y = analysis_df['player_won'].values

# --- 3. Scale ALL Data (to get a consistent scaler) ---
print("Scaling all data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 4. Get Model Predictions & Find Errors ---
print("Generating predictions to find errors...")
try:
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
except AttributeError as e:
    print(f"\nCRITICAL ERROR: {e}")
    print(f"This likely means your '{BEST_MODEL_NAME}' file is NOT a model.")
    sys.exit(1)

analysis_df['prediction'] = y_pred
analysis_df['is_correct'] = (analysis_df['prediction'] == analysis_df['player_won'])

df_errors = analysis_df[analysis_df['is_correct'] == False]
print(f"Found {len(df_errors)} errors to cluster.")

if len(df_errors) <= MAX_K:
    print(f"Warning: Very few errors ({len(df_errors)}). Clustering may not be meaningful.")
    # You might want to exit here, but we'll let it run
    
if len(df_errors) == 0:
    print("No errors found! Cannot create elbow plot.")
    sys.exit(0)

# --- 5. Prepare Error Data for Clustering ---
X_errors = df_errors[features].values
X_errors_scaled = scaler.transform(X_errors) # Use the same scaler

# --- 6. Run K-Means for each k on ERRORS ONLY ---
print(f"Calculating inertia for k from {MIN_K} to {MAX_K} on ERROR data...")
inertias = []
for k in K_RANGE:
    if k > len(df_errors):
        print(f"  Skipping k={k} (more clusters than samples)")
        break
        
    print(f"  Testing k={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_errors_scaled)
    inertias.append(kmeans.inertia_)

print("Inertia calculation complete.")

# --- 7. Plot the Elbow Curve ---
print(f"Displaying elbow plot for ERRORS...")
plt.figure(figsize=(10, 6))
plt.plot(K_RANGE[:len(inertias)], inertias, 'bo-') # Only plot for k's we ran
plt.xlabel('Number of Error Clusters (k)')
plt.ylabel('Inertia (Sum of squared distances)')
plt.title('Elbow Plot for K-Means on Errors')
plt.xticks(K_RANGE[:len(inertias)])
plt.grid(True)
plt.show()

print("\n" + "="*50)
print("✓ Error elbow plot generation complete.")
print("Look for the 'elbow' (a bend in the line) in the plot window,")
print("then set N_ERROR_CLUSTERS in 'analyze_errors.py' to that number.")
print("="*50)