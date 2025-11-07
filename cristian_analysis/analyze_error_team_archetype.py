import json
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from collections import Counter
import pandas as pd
import seaborn as sns
from tqdm import tqdm 

# --- Configuration ---
TRAIN_FILE = "dataset/train.jsonl"
ERROR_FILE = "reports/sorted_errors.jsonl" 

# Gen 1 types, excluding 'notype'
GEN1_TYPES = [
    'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 
    'poison', 'ground', 'flying', 'psychic', 'bug', 'rock', 'ghost', 'dragon'
]
# The 6 "Signal" features for clustering
TARGET_FEATURES = [
    'avg_hp', 
    'avg_spe', 
    'avg_atk', 
    'type_normal', 
    'type_psychic', 
    'type_ground'
]
# Archetype mapping
ARCHETYPE_MAP = {
    0: "Offensive",
    1: "Stall/Standard",
    2: "Defensive/Ground" 
}
# ---

def featurize_battles_from_file(filepath):
    """
    Loads a .jsonl file and engineers features for each P1 team.
    Returns a DataFrame with static features and (if available) P2 lead.
    """
    battle_feature_rows = []
    
    print(f"Loading and featurizing data from '{filepath}'...")
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        for i, line in enumerate(tqdm(lines, desc=f"Featurizing {os.path.basename(filepath)}")):
            try:
                battle_data = json.loads(line)
                
                if "p1_team_details" not in battle_data or not battle_data["p1_team_details"]:
                    continue
                
                team = battle_data["p1_team_details"]
                
                # --- Feature Engineering ---
                stats = {'hp': [], 'atk': [], 'def': [], 'spa': [], 'spd': [], 'spe': []}
                type_counts = Counter()
                
                for pokemon in team:
                    stats['hp'].append(pokemon['base_hp'])
                    stats['atk'].append(pokemon['base_atk'])
                    stats['def'].append(pokemon['base_def'])
                    stats['spa'].append(pokemon['base_spa'])
                    stats['spd'].append(pokemon['base_spd'])
                    stats['spe'].append(pokemon['base_spe'])
                    type_counts.update(t for t in pokemon['types'] if t in GEN1_TYPES)
                
                # Create the feature row
                feature_row = {
                    'avg_hp': np.mean(stats['hp']),
                    'avg_atk': np.mean(stats['atk']),
                    'avg_def': np.mean(stats['def']),
                    'avg_spa': np.mean(stats['spa']),
                    'avg_spd': np.mean(stats['spd']),
                    'avg_spe': np.mean(stats['spe']),
                    'p2_lead': battle_data['p2_lead_details']['name'],
                }
                
                for t in GEN1_TYPES:
                    feature_row[f'type_{t}'] = type_counts.get(t, 0)
                
                battle_feature_rows.append(feature_row)

            except json.JSONDecodeError:
                print(f"Error decoding JSON on line {i+1}. Skipping.")
            except KeyError as e:
                print(f"Missing expected key {e} on line {i+1}. Skipping.")

        # Create feature names list for later
        stat_names = ['avg_hp', 'avg_atk', 'avg_def', 'avg_spa', 'avg_spd', 'avg_spe']
        type_names = [f'type_{t}' for t in GEN1_TYPES]
        all_feature_names = stat_names + type_names
        
        return pd.DataFrame(battle_feature_rows), all_feature_names

    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return None, None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None, None

def analyze_cluster_centers(scaler, kmeans, feature_names, n_clusters):
    """
    Analyzes and prints the human-readable cluster centers to
    understand what each cluster represents.
    """
    print("\n" + "="*30)
    print(f" CLUSTER ANALYSIS (k={n_clusters}) ")
    print("="*30)
    
    scaled_centers = kmeans.cluster_centers_
    unscaled_centers = scaler.inverse_transform(scaled_centers)
    
    cluster_sizes = Counter(kmeans.labels_)
    
    for i in range(n_clusters):
        print(f"\n--- Cluster {i} (Size: {cluster_sizes[i]} teams) ---")
        center = unscaled_centers[i]
        
        for name, value in zip(feature_names, center):
            if 'type_' in name:
                print(f"  {name}: {value:.2f}")
            else:
                print(f"  {name}: {value:.0f}")

if __name__ == "__main__":
    
    # --- Step 1: Train Clusterer on train.jsonl ---
    
    print("\n--- STAGE 1: Training Clusterer on train.jsonl ---")
    df_train, feature_names_all = featurize_battles_from_file(TRAIN_FILE)
    
    if df_train is None:
        print("Could not load training file. Exiting.")
        sys.exit(1)
        
    print(f"Successfully loaded {len(df_train)} training battles.")
    
    # --- [FIXED BLOCK] ---
    # We no longer need 'target_indices'. We will select by name.
    try:
        # Check if all features are present before trying to select
        for f in TARGET_FEATURES:
            if f not in df_train.columns:
                raise ValueError(f"Required feature '{f}' not found in DataFrame.")
        
        # Select by NAME, not by index. This is robust.
        X_train_pruned = df_train[TARGET_FEATURES].values
        
    except ValueError as e:
        print(f"Error: {e}")
        print("Please ensure 'featurize_battles_from_file' creates all features in TARGET_FEATURES.")
        sys.exit(1)
    # --- [END FIXED BLOCK] ---

    # Scale the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_pruned)
    
    # Run K-Means with k=3
    N_CLUSTERS = 3
    print(f"Running K-Means with k={N_CLUSTERS}...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(X_train_scaled)
    
    print("\nClusterer training complete. Analyzing centers:")
    analyze_cluster_centers(scaler, kmeans, TARGET_FEATURES, N_CLUSTERS)
    
    # --- Step 2: Analyze sorted_errors.jsonl ---
    
    print("\n--- STAGE 2: Analyzing Errors from sorted_errors.jsonl ---")
    df_error, feature_names_all_err = featurize_battles_from_file(ERROR_FILE)
    
    if df_error is None:
        print("Could not load error file. Exiting.")
        sys.exit(1)
        
    print(f"Successfully loaded {len(df_error)} mispredicted battles.")
    
    # --- [FIXED BLOCK] ---
    # Select by NAME for the error data as well
    try:
        X_error_pruned = df_error[TARGET_FEATURES].values
    except KeyError as e:
        print(f"Error: Missing feature {e} in error file.")
        sys.exit(1)
    # --- [END FIXED BLOCK] ---
    
    # Scale the error data USING THE TRAINED SCALER
    X_error_scaled = scaler.transform(X_error_pruned)
    
    # Predict the clusters for the errors
    error_clusters = kmeans.predict(X_error_scaled)
    df_error['p1_archetype'] = pd.Series(error_clusters).map(ARCHETYPE_MAP)
    
    # --- Plot 1: Total Errors by Archetype ---
    print("\n" + "="*50)
    print(" ANALYSIS 1: TOTAL ERRORS BY P1 ARCHETYPE")
    print("="*50)
    
    archetype_counts = df_error['p1_archetype'].value_counts().reindex(ARCHETYPE_MAP.values())
    print("Total Mispredicted Matches:")
    print(archetype_counts.to_string())

    plt.figure(figsize=(10, 6))
    sns.barplot(x=archetype_counts.index, y=archetype_counts.values, 
                palette="rocket", order=ARCHETYPE_MAP.values())
    plt.title('Total Mispredictions by P1 Archetype')
    plt.ylabel('Number of Mispredicted Matches')
    plt.xlabel('P1 Archetype')
    print("\nShowing plot 1 (Total Errors)... (Close it to see plot 2)")
    plt.show()

    # --- Plot 2: Heatmap of Error Distribution ---
    print("\n" + "="*50)
    print(" ANALYSIS 2: DISTRIBUTION OF ERRORS (P1 Archetype vs. P2 Lead) ")
    print("="*50)

    top_6_leads = df_error['p2_lead'].value_counts().head(6).index.tolist()
    print(f"Analyzing error distribution against Top 6 P2 Leads: {top_6_leads}")
    
    df_top_leads = df_error[df_error['p2_lead'].isin(top_6_leads)]
    
    # Create a heatmap of COUNTS
    error_counts_heatmap = df_top_leads.groupby(['p1_archetype', 'p2_lead']).size().unstack(fill_value=0)
    
    print("\nError Count: P1 Archetype vs. P2 Lead")
    print(error_counts_heatmap.to_string())

    plt.figure(figsize=(12, 7))
    sns.heatmap(
        error_counts_heatmap, 
        annot=True,          
        fmt="d",             
        cmap="Reds",         
    )
    plt.title('DISTRIBUTION of Mispredictions (P1 Archetype vs. Top 6 P2 Leads)')
    plt.xlabel('P2 Lead Pokémon')
    plt.ylabel('P1 Archetype')
    print("\nShowing matchup heatmap plot (Error Counts)...")
    plt.show()
    
    print("\nAnalysis complete.")