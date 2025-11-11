import joblib
import os
import pandas as pd
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# --- Import your custom functions ---
try:
    from load_data import load_train_data
    from features import create_simple_features, add_interaction_features
except ImportError:
    print("Error: Could not import 'load_data.py' or 'features.py'.")
    sys.exit(1)

# --- Configuration ---
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
MODEL_DIR = 'models'
BEST_FEATURES_PATH = os.path.join(MODEL_DIR, 'stacking_best_features.joblib')

# Define the range of k values to test
MIN_K = 2
MAX_K = 15
K_RANGE = range(MIN_K, MAX_K + 1)
# ---

os.makedirs('reports', exist_ok=True) # Ensure 'reports' directory exists

# --- 1. Load Feature List ---
print(f"Loading feature list from {BEST_FEATURES_PATH}...")
try:
    features = joblib.load(BEST_FEATURES_PATH)
    print(f"Successfully loaded {len(features)} features.")
except FileNotFoundError:
    print(f"Error: Feature list not found at {BEST_FEATURES_PATH}")
    sys.exit(1)
except Exception as e:
    print(f"Error loading feature list: {e}")
    sys.exit(1)

# --- 2. Re-create the training data ---
print("Loading training data and creating all features...")
train_data = load_train_data(TRAIN_PATH)
base_feature_df = create_simple_features(train_data)
full_feature_df = add_interaction_features(base_feature_df) 

# Ensure all loaded features are present in the dataframe
missing_in_df = [f for f in features if f not in full_feature_df.columns]
if missing_in_df:
    print(f"Error: The 'full_feature_df' is missing {len(missing_in_df)} features.")
    print(f"Missing features: {missing_in_df[:5]}...")
    sys.exit(1)
    
# Prepare array for sklearn
X = full_feature_df[features].values

# --- 3. Scale Data ---
print("Scaling data for clustering...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 4. Run K-Means for each k and find inertia ---
print(f"Calculating inertia for k from {MIN_K} to {MAX_K}...")
inertias = []
for k in K_RANGE:
    print(f"  Testing k={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

print("Inertia calculation complete.")

# --- 5. Plot the Elbow Curve ---
print(f"Displaying elbow plot...")
plt.figure(figsize=(10, 6))
plt.plot(K_RANGE, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Sum of squared distances)')
plt.title('Elbow Plot for K-Means')
plt.xticks(K_RANGE)
plt.grid(True)
plt.show()  # <-- Changed from savefig

print("\n" + "="*50)
print("✓ Elbow plot generation complete.")
print("Look for the 'elbow' (a bend in the line) in the plot window,")
print("then set N_CLUSTERS in 'analyze_errors.py' to that number.")
print("="*50)