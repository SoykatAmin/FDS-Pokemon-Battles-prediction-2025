import joblib
import os
import pandas as pd
import numpy as np
import sys
import json
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances # <-- Added

# --- [NEW] Add parent directory to path ---
# This allows importing from the '..' directory
sys.path.append(os.path.abspath('..'))
# ---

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
BEST_MODEL_NAME = 'stacking_best.joblib' 

# 'k' for clustering ALL battles
N_CLUSTERS = 7

# --- [NEW] ---
# 'k' for clustering only the ERROR battles
# You should tune this value, perhaps with a modified 'find_k.py'
N_ERROR_CLUSTERS = 7
# ---

MODEL_PATH = os.path.join(MODEL_DIR, BEST_MODEL_NAME)
BEST_FEATURES_PATH = os.path.join(MODEL_DIR, 'stacking_best_features.joblib')
os.makedirs('reports', exist_ok=True) 

# --- 0. Load Model and Feature List ---
print(f"Loading model {MODEL_PATH} for error analysis...")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}")
    sys.exit(1)
except Exception as e:
    print(f"Error loading model: {e}. Check if it's a valid .joblib file.")
    sys.exit(1)

print(f"Loading feature list from {BEST_FEATURES_PATH}...")
try:
    features = joblib.load(BEST_FEATURES_PATH)
except FileNotFoundError:
    print(f"Error: Feature list not found at {BEST_FEATURES_PATH}")
    sys.exit(1)
except Exception as e:
    print(f"Error loading feature list: {e}")
    sys.exit(1)

# --- 1. Re-create the training data ---
print("Loading training data and creating all features...")
train_data = load_train_data(TRAIN_PATH)
base_feature_df = create_simple_features(train_data)
full_feature_df = add_interaction_features(base_feature_df) 

# Create the final analysis_df
analysis_df = full_feature_df[features].copy()

# Robustly add core and lead name columns
core_cols = ['battle_id', 'player_won']
for col in core_cols:
    if col in base_feature_df.columns:
        analysis_df[col] = base_feature_df[col]
lead_name_cols = ['p1_lead_name', 'p2_lead_name']
for col in lead_name_cols:
    if col in base_feature_df.columns:
        analysis_df[col] = base_feature_df[col]

X = analysis_df[features].values
y = analysis_df['player_won'].values

# --- 1.5. Run K-Means Clustering on ALL data ---
print(f"\nRunning K-Means clustering on all data with {N_CLUSTERS} clusters...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) # <-- Fit and transform the main scaler

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
print("Clustering complete.")

# --- 2. Get Model Predictions & Probabilities ---
print("Generating predictions on the training data...")
try:
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
except AttributeError as e:
    print(f"\nCRITICAL ERROR: {e}")
    print(f"This likely means your '{BEST_MODEL_NAME}' file is NOT a model.")
    sys.exit(1)
except Exception as e:
    print(f"Error during prediction: {e}")
    sys.exit(1)


# --- 3. Build the Analysis DataFrame ---
print("Building analysis DataFrame...")
analysis_df['cluster'] = cluster_labels
analysis_df['prediction'] = y_pred
analysis_df['is_correct'] = (analysis_df['prediction'] == analysis_df['player_won'])

# --- 4. Perform and Print Analysis ---
print("\n" + "="*50)
print(f"Error Analysis for: {BEST_MODEL_NAME}")
print(f"Clustering with: {N_CLUSTERS} clusters")
print("="*50)

total_battles = len(analysis_df)
total_errors = len(analysis_df[analysis_df['is_correct'] == False])
accuracy = 100 * (1 - (total_errors / total_battles))
print(f"\nOverall Training Accuracy: {accuracy:.2f}% ({total_errors} errors out of {total_battles})")

df_errors = analysis_df[analysis_df['is_correct'] == False].copy() # Use .copy()
df_correct = analysis_df[analysis_df['is_correct'] == True].copy()

# --- Analysis 1: Error Rate by Cluster ---
print("\n--- Analysis 1: Error Rate by (Overall) Cluster ---")
total_per_cluster = analysis_df['cluster'].value_counts().sort_index()
errors_per_cluster = df_errors['cluster'].value_counts().sort_index()

cluster_summary = pd.DataFrame({
    'total_battles': total_per_cluster,
    'total_errors': errors_per_cluster.fillna(0).astype(int)
})
cluster_summary['error_rate_%'] = (cluster_summary['total_errors'] / cluster_summary['total_battles']) * 100
cluster_summary = cluster_summary.sort_values(by='error_rate_%', ascending=False)
print(cluster_summary)
print("\n>> Action: Investigate clusters with a high 'error_rate_%'.")

# --- Analysis 2: Compare Feature Distributions ---
print("\n--- Analysis 2: Feature Distribution Comparison (Errors vs. Correct) ---")
features_to_compare = [
    'p1_team_avg_speed', 'p2_team_avg_speed', 'p1_team_avg_hp', 'p2_team_avg_hp',
    'p1_lead_speed', 'p2_lead_speed', 'p1_lead_atk', 'p2_lead_def'
]
features_to_compare = [f for f in features_to_compare if f in analysis_df.columns]
if features_to_compare:
    desc_errors = df_errors[features_to_compare].describe().T
    desc_correct = df_correct[features_to_compare].describe().T
    comparison = pd.DataFrame({'error_mean': desc_errors['mean'], 'correct_mean': desc_correct['mean']})
    comparison['delta'] = comparison['error_mean'] - comparison['correct_mean']
    print(comparison.sort_values(by='delta', key=abs, ascending=False))
else:
    print("Skipped feature comparison (key features not found).")


# --- Analysis 3: Find Problematic Leads ---
if 'p1_lead_name' in analysis_df.columns and 'p2_lead_name' in analysis_df.columns:
    print("\n--- Analysis 3: Most Common P1 Leads in Errors ---")
    print(df_errors['p1_lead_name'].value_counts().head(10))
    print("\n--- Most Common P2 Leads in Errors ---")
    print(df_errors['p2_lead_name'].value_counts().head(10))
else:
    print("\nSkipped lead analysis (lead name columns not found).")

# --- [NEW] Analysis 4: Clustering on ERRORS Only ---
print("\n" + "="*50)
print(f"Clustering {len(df_errors)} ERRORS into {N_ERROR_CLUSTERS} groups...")
print("="*50)

if len(df_errors) > N_ERROR_CLUSTERS:
    X_errors = df_errors[features].values
    
    # Use the *original* scaler to transform the error data
    X_errors_scaled = scaler.transform(X_errors)
    
    kmeans_errors = KMeans(n_clusters=N_ERROR_CLUSTERS, random_state=42, n_init=10)
    error_cluster_labels = kmeans_errors.fit_predict(X_errors_scaled)
    
    df_errors['error_cluster'] = error_cluster_labels
    
    # --- 1. Error Cluster Sizes ---
    print("\n--- Error Cluster Sizes ---")
    print(df_errors['error_cluster'].value_counts().sort_index())
    
    # --- 2. Intra-Cluster & Inter-Cluster (Silhouette) ---
    print("\n--- Cluster Quality Metrics ---")
    inertia = kmeans_errors.inertia_
    print(f"Intra-Cluster Dist (Inertia): {inertia:.2f} (Lower is tighter)")
    
    sil_score = silhouette_score(X_errors_scaled, error_cluster_labels)
    print(f"Silhouette Score: {sil_score:.3f} (Closer to 1 is better)")
    
    # --- 3. Inter-Cluster (Centroid Distances) ---
    print("\n--- Inter-Cluster Centroid Distances ---")
    centers = kmeans_errors.cluster_centers_
    dist_matrix = pairwise_distances(centers)
    
    # Print the matrix neatly
    print("     ", end="")
    for i in range(N_ERROR_CLUSTERS):
        print(f" C{i}    ", end="")
    print()
    for i in range(N_ERROR_CLUSTERS):
        print(f"C{i}   ", end="")
        for j in range(N_ERROR_CLUSTERS):
            print(f"{dist_matrix[i, j]:<6.2f} ", end="")
        print()
    print("\n(C=Cluster, value = distance between cluster centers)")

else:
    print(f"Skipped error clustering: Not enough errors ({len(df_errors)}) to cluster into {N_ERROR_CLUSTERS} groups.")


print("\nAnalysis complete.")