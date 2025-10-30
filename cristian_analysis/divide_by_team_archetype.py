import json
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE 
from collections import Counter
import pandas as pd
import seaborn as sns
from tqdm import tqdm 

'''
The "Signal" Features (What We Used)
When we use a feature for clustering, we want it to be a strong "signal" that defines an entire build.

type_normal: This is a proxy for the "Stall Core." A high type_normal count (like 2.91 in your Cluster 1) means the team is built around the extreme bulk of Chansey and Snorlax.

type_psychic: This is a proxy for the "Special Attacker Core." A high type_psychic count (like 2.12 in Cluster 1) means the team relies on the "Big 3" Special attackers: Alakazam, Exeggutor, and Starmie.

type_ground: This is a proxy for the "Bulky Ground Counter." A high type_ground count (like 0.99 in your Cluster 2) means the team's identity is built around always having a Rhydon or Golem to counter Snorlax and Zapdos.

These three features define the pillars of a team's strategy.

#------------------------------------------#

The "Noise" Features (What We Excluded)
The types you mentioned are critical to winning a battle but are poor at defining an archetype because almost everyone uses them.

Water (e.g., Starmie, Lapras, Cloyster): Starmie is the ultimate utility Pokémon. It's on Stall teams, Offense teams, and Bulky Ground teams. It's used for its high speed, its Recover move, its ability to spread paralysis with Thunder Wave, and its STAB Surf/Blizzard. Because everyone uses it, its presence doesn't help separate the clusters. (Note: It's also part-Psychic, so it's already included in our type_psychic signal).

Electric (e.g., Zapdos, Jolteon): These are also "role players" found on all archetypes. Their job is to counter Water-types (like Starmie) and spread paralysis. An "Offense" team (Cluster 0) and a "Stall" team (Cluster 1) both might run a Zapdos.

Grass (e.g., Exeggutor): This is the best example. Exeggutor is the only top-tier Grass-type. However, players don't use it for its Grass-typing; they use it for its high Special stat, its Psychic-typing, and its access to Sleep Powder and Explosion. We already capture its presence perfectly with the type_psychic feature.

Fire: This type is almost never used in competitive Gen 1. It's too rare to be a meaningful signal and would just be noise.
'''


# Gen 1 types, excluding 'notype'
GEN1_TYPES = [
    'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 
    'poison', 'ground', 'flying', 'psychic', 'bug', 'rock', 'ghost', 'dragon'
]

def load_and_featurize_battles(filepath):
    """
    Loads the .jsonl file and engineers features for each battle.
    Returns a DataFrame with P1 features, P2 lead, and win status.
    """
    battle_feature_rows = []
    
    print(f"Loading and featurizing data from '{filepath}'...")
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines() # Read all lines to use tqdm
        
        for i, line in enumerate(tqdm(lines, desc="Featurizing battles")):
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
                    'won': 1 if battle_data['player_won'] else 0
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

def plot_elbow_method(X_scaled):
    """
    Plots the K-Means inertia (sum of squared distances) for k=1 to 10
    to help find the optimal number of clusters.
    """
    print("Generating Elbow Method plot to find optimal k...")
    inertias = []
    k_range = range(1, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, marker='o', linestyle='--')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia (Sum of Squared Distances)')
    plt.xticks(k_range)
    plt.grid(True)
    print("Showing Elbow plot. Close it to proceed to clustering...")
    plt.show()

def plot_clusters_tsne(X_scaled, clusters, n_clusters):
    """
    Uses t-SNE to reduce the high-dimensional feature space to 2D
    and plots the clusters. t-SNE is much better than PCA for
    visualizing cluster separation.
    """
    print("Reducing dimensions with t-SNE for plotting (this may take a moment)...")
    
    # [FIX] Removed 'n_init' and 'learning_rate' arguments
    # which are not available in older scikit-learn versions.
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clusters, cmap='viridis', alpha=0.6)
    
    plt.title(f'Team Clusters (k={n_clusters}) Visualized with t-SNE')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    
    # Create a legend
    legend_labels = [f'Cluster {i}' for i in range(n_clusters)]
    plt.legend(handles=scatter.legend_elements()[0], labels=legend_labels)
    
    plt.grid(True)
    print("Showing final cluster plot. This should be much clearer than PCA. Close it to exit.")
    plt.show()

def analyze_cluster_centers(scaler, kmeans, feature_names, n_clusters):
    """
    Analyzes and prints the human-readable cluster centers to
    understand what each cluster represents.
    """
    print("\n" + "="*30)
    print(f" CLUSTER ANALYSIS (k={n_clusters}) ")
    print("="*30)
    
    # Get the scaled centers and inverse-transform them to be human-readable
    scaled_centers = kmeans.cluster_centers_
    unscaled_centers = scaler.inverse_transform(scaled_centers)
    
    cluster_sizes = Counter(kmeans.labels_)
    
    for i in range(n_clusters):
        print(f"\n--- Cluster {i} (Size: {cluster_sizes[i]} teams) ---")
        center = unscaled_centers[i]
        
        for name, value in zip(feature_names, center):
            if 'type_' in name:
                # [FIX] Removed the > 0.1 filter to show all 6 features
                print(f"  {name}: {value:.2f}")
            else:
                # Show avg stats as integers
                print(f"  {name}: {value:.0f}")

if __name__ == "__main__":
    FILE_PATH = "dataset/train.jsonl"
    
    # Use new function to get a full DataFrame
    battle_df, feature_names_all = load_and_featurize_battles(FILE_PATH)
    
    if battle_df is not None:
        print(f"Successfully loaded {len(battle_df)} battles.")
        
        # Extract all P1 features
        X_all = battle_df[feature_names_all].values

        # --- Feature Pruning ---
        TARGET_FEATURES = [
            'avg_hp', 
            'avg_spe', 
            'avg_atk', 
            'type_normal', 
            'type_psychic', 
            'type_ground'
        ]
        
        print(f"\nPruning to {len(TARGET_FEATURES)} strategic features for clustering:")
        print(TARGET_FEATURES)
        
        try:
            target_indices = [feature_names_all.index(f) for f in TARGET_FEATURES]
        except ValueError as e:
            print(f"Error: A target feature was not found in the feature list. {e}")
            sys.exit(1)

        X_pruned = X_all[:, target_indices]
        feature_names_pruned = TARGET_FEATURES

        # --- 1. Scale the (Pruned) Data ---
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pruned)
        
        # --- 2. Plot Elbow Method ---
        plot_elbow_method(X_scaled)
        
        # --- 3. Run K-Means with k=3 ---
        N_CLUSTERS = 3
        print(f"\nRunning K-Means with k={N_CLUSTERS} clusters on pruned data...")
        kmeans = KMeans(n_clusters=N_CLUSTERS, init='k-means++', n_init=10, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)

        # --- Add clusters back to the main DataFrame
        battle_df['p1_cluster'] = clusters
        
        # Use the names you defined in your print statement
        archetype_map = {
            0: "Offensive",
            1: "Stall/Standard",
            2: "Defensive/Ground" 
        }
        battle_df['p1_archetype'] = battle_df['p1_cluster'].map(archetype_map)

        print(f"\nOffensive team (Cluster 0) \nStall/Standard team (Cluster 1) \nDefensive/Golem team (Cluser 2)")
        
        # --- 4. Analyze Cluster Centers ---
        analyze_cluster_centers(scaler, kmeans, feature_names_pruned, N_CLUSTERS)
        
        # --- 5. Plot Matchup Win Rates (The "Battle Class" Analysis) ---
        print("\n" + "="*50)
        print(" ANALYSIS 1: WIN RATE BY BATTLE CLASS (P1 Archetype vs. P2 Lead) ")
        print("="*50)

        # Find the top 6 most common leads
        top_6_leads = battle_df['p2_lead'].value_counts().head(6).index.tolist()
        print(f"Analyzing win rates against Top 6 P2 Leads: {top_6_leads}")
        
        df_top_leads = battle_df[battle_df['p2_lead'].isin(top_6_leads)]
        
        # Calculate win rates
        win_rate_vs_leads = df_top_leads.groupby(['p1_archetype', 'p2_lead'])['won'].mean().unstack() * 100
        
        print("\nWin Rate (%): P1 Archetype vs. P2 Lead")
        print(win_rate_vs_leads.to_string(float_format="%.2f%%"))

        # Plot heatmap
        plt.figure(figsize=(12, 7))
        sns.heatmap(
            win_rate_vs_leads, 
            annot=True,          # Show the numbers in the squares
            fmt=".1f",           # Format numbers to 1 decimal place
            cmap="vlag",         # Use a Blue-White-Red colormap
            center=50            # Center the colormap at 50%
        )
        plt.title('P1 Archetype Win Rate (%) vs. Top 6 P2 Leads')
        plt.xlabel('P2 Lead Pokémon')
        plt.ylabel('P1 Archetype')
        print("\nShowing matchup heatmap plot. Close it to see the t-SNE plot.")
        plt.show()

        # --- [NEW SECTION ADDED] ---
        print("\n" + "="*50)
        print(" ANALYSIS 2: TOTAL MATCHES BY P1 ARCHETYPE")
        print("="*50)
        
        # Get the counts for each archetype
        archetype_counts = battle_df['p1_archetype'].value_counts()
        print("Total Matches:")
        print(archetype_counts.to_string())

        # Plot this as a bar chart
        plt.figure(figsize=(10, 6))
        sns.barplot(x=archetype_counts.index, y=archetype_counts.values, palette="rocket")
        plt.title('Total Matches by P1 Archetype')
        plt.ylabel('Number of Matches')
        plt.xlabel('P1 Archetype')
        print("\nShowing plot 2 (Total Matches)... (Close it to see plot 3)")
        plt.show()
        # --- [END NEW SECTION] ---

        # --- 6. Visualize Clusters with t-SNE ---
        print("\n" + "="*50)
        print(" ANALYSIS 3: T-SNE CLUSTER VISUALIZATION")
        print("="*50)
        plot_clusters_tsne(X_scaled, clusters, N_CLUSTERS)
        
        print("\nClustering complete.")
