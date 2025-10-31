import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from tqdm import tqdm

# --- [NEW] ---
# Point this to your new file of mispredicted battles
ERROR_FILE_PATH = "reports/sorted_errors.jsonl" 
# ---

# --- Define the Key Dynamic Events (Unchanged) ---
STATUS_MOVES = {
    'sleeppowder', 'lovelykiss', 'sing', 'hypnosis'
}
SETUP_MOVES = {
    'amnesia', 'swordsdance', 'agility', 'reflect'
}
SACRIFICE_MOVES = {
    'explosion', 'selfdestruct'
}
# ---

# --- Classifier Function (Unchanged) ---
def classify_battle_dynamics(battle):
    """
    Parses a battle's timeline and assigns it one of 7 mutually exclusive classes.
    Sacrifice events take top priority.
    """
    
    # --- Stage 1: Check for Sacrifice ---
    p1_exploded = False
    p2_exploded = False
    
    timeline = battle.get('battle_timeline', [])
    for turn in timeline:
        p1_move = turn.get('p1_move_details')
        if p1_move and p1_move.get('name') in SACRIFICE_MOVES:
            p1_exploded = True
            
        p2_move = turn.get('p2_move_details')
        if p2_move and p2_move.get('name') in SACRIFICE_MOVES:
            p2_exploded = True

    if p1_exploded and p2_exploded:
        return "Both_Exploded"
    if p1_exploded:
        return "P1_Only_Exploded"
    if p2_exploded:
        return "P2_Only_Exploded"
    
    # --- Stage 2: If no sacrifice, find dominant strategy ---
    setup_count = 0
    status_count = 0
    
    for turn in timeline:
        for move_key in ['p1_move_details', 'p2_move_details']:
            move = turn.get(move_key)
            if move and move.get('name'):
                if move['name'] in SETUP_MOVES:
                    setup_count += 1
                elif move['name'] in STATUS_MOVES:
                    status_count += 1

        for state_key in ['p1_pokemon_state', 'p2_pokemon_state']:
            state = turn.get(state_key)
            if state and state.get('status') == 'frz':
                status_count += 1

    if setup_count > 0 and setup_count == status_count:
        return "Mixed Game"
    if setup_count > status_count:
        return "Setup Game"
    if status_count > setup_count:
        return "Status Game"

    return "Standard Game"
# ---

# --- [MODIFIED] Main Analysis Function ---
def analyze_battles(filepath):
    """
    Loads all *error* battles and classifies them.
    'p1_won' column is no longer needed.
    """
    print(f"Loading error battles from '{filepath}'...")
    
    battle_results = []
    
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        for line in tqdm(lines, desc="Classifying error battles"):
            try:
                battle = json.loads(line)
                
                # Call the classifier
                battle_class = classify_battle_dynamics(battle)
                
                battle_results.append({
                    'battle_class': battle_class
                    # No 'p1_won' needed
                })
            except Exception as e:
                pass
        
        return pd.DataFrame(battle_results)

    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return None
# --- [END MODIFIED] ---

# --- [MODIFIED] Plotting Function ---
def plot_analysis(df, title, order, palette):
    """
    Helper function to create the plots.
    NOW PLOTS COUNTS INSTEAD OF WIN RATES.
    """
    
    # 1. Show the counts
    class_counts = df['battle_class'].value_counts()
    print("Total Mispredicted Battles per Class:")
    print(class_counts.to_string())
    
    # 2. Re-order the counts for a logical plot
    class_counts = class_counts.reindex(order).dropna()

    # 3. Plot the bar chart
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(
        x=class_counts.index, 
        y=class_counts.values, 
        palette=palette,
        order=order
    )
    
    plt.title(f'Total Mispredictions by {title}')
    plt.ylabel('Number of Mispredicted Matches')
    plt.xlabel('Battle Class')
    
    # Add count labels on top of bars
    for p in ax.patches:
        ax.annotate(
            f'n = {int(p.get_height())}', 
            (p.get_x() + p.get_width() / 2., p.get_height()), 
            ha='center', va='center', 
            xytext=(0, 9), 
            textcoords='offset points'
        )
    
    plt.tight_layout()
    plt.show()
# --- [END MODIFIED] ---

if __name__ == "__main__":
    
    df_all = analyze_battles(ERROR_FILE_PATH)
    
    if df_all is not None:
        
        # --- PLOT 1: THE "WHOLE" PLOT ---
        print("\n" + "="*50)
        print(" ANALYSIS 1: ALL MISPREDICTED BATTLE CLASSES (Combined)")
        print("="*50)
        
        all_class_order = [
            "Standard Game", "Status Game", "Setup Game", "Mixed Game",
            "P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"
        ]
        
        plot_analysis(
            df=df_all,
            title="All Battle Classes",
            order=all_class_order,
            palette="Spectral"
        )

        # --- Filter the data for Plots 2 and 3 ---
        sacrifice_classes = ["P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"]
        df_explosion = df_all[df_all['battle_class'].isin(sacrifice_classes)].copy()
        df_dynamic = df_all[~df_all['battle_class'].isin(sacrifice_classes)].copy()


        # --- PLOT 2: "NO SACRIFICE" BATTLES ---
        print("\n" + "="*50)
        print(" ANALYSIS 2: 'NO SACRIFICE' BATTLES")
        print("="*50)
        
        dynamic_order = ["Standard Game", "Status Game", "Setup Game", "Mixed Game"]
        
        plot_analysis(
            df=df_dynamic,
            title="'No Sacrifice' Dominant Strategy",
            order=dynamic_order,
            palette="Blues_d"
        )

        # --- PLOT 3: "SACRIFICE" BATTLES ---
        print("\n" + "="*50)
        print(" ANALYSIS 3: 'SACRIFICE GAME' BATTLES")
        print("="*50)
        
        explosion_order = ["P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"]
        
        plot_analysis(
            df=df_explosion,
            title="'Sacrifice' Battle Class",
            order=explosion_order,
            palette="Oranges_d"
        )