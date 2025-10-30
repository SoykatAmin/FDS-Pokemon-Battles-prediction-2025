import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from tqdm import tqdm

# --- Configuration ---
TRAIN_FILE = "dataset/train.jsonl"

# --- Define the Key Dynamic Events ---

STATUS_MOVES = {
    'sleeppowder', 'lovelykiss', 'sing', 'hypnosis'
}
SETUP_MOVES = {
    'amnesia', 'swordsdance', 'agility', 'reflect'
}
SACRIFICE_MOVES = {
    'explosion', 'selfdestruct'
}

# --- [NEW] Merged, All-in-One Classifier ---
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
        # 1. Count Setup/Status move ATTEMPTS
        for move_key in ['p1_move_details', 'p2_move_details']:
            move = turn.get(move_key)
            if move and move.get('name'):
                if move['name'] in SETUP_MOVES:
                    setup_count += 1
                elif move['name'] in STATUS_MOVES:
                    status_count += 1

        # 2. Count if Freeze status was successfully APPLIED
        for state_key in ['p1_pokemon_state', 'p2_pokemon_state']:
            state = turn.get(state_key)
            if state and state.get('status') == 'frz':
                status_count += 1

    # Classify based on dominant strategy
    if setup_count > 0 and setup_count == status_count:
        return "Mixed Game"
    if setup_count > status_count:
        return "Setup Game"
    if status_count > setup_count:
        return "Status Game"

    return "Standard Game"

# --- Main Analysis Function ---
def analyze_battles(filepath):
    """
    Loads all battles and classifies them into one of the 7 classes.
    """
    print(f"Loading battles from '{filepath}' for two-stage analysis...")
    
    battle_results = []
    
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        for line in tqdm(lines, desc="Classifying all battles"):
            try:
                battle = json.loads(line)
                p1_won = 1 if battle['player_won'] else 0
                
                # --- [MODIFIED] Call the single, merged classifier ---
                battle_class = classify_battle_dynamics(battle)
                
                battle_results.append({
                    'battle_class': battle_class,
                    'p1_won': p1_won
                })
            except Exception as e:
                pass
        
        return pd.DataFrame(battle_results)

    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return None

def plot_analysis(df, title, order, palette, ylim_range):
    """Helper function to create the plots."""
    
    # 1. Show the counts
    class_counts = df['battle_class'].value_counts()
    print("Total Battles per Class:")
    print(class_counts.to_string())
    
    # 2. Calculate and print win rates
    win_rate = df.groupby('battle_class')['p1_won'].mean() * 100
    win_rate = win_rate.reindex(order).dropna() # Use provided order

    print(f"\nOverall P1 Win Rate (%) for {title}:")
    print(win_rate.sort_values(ascending=False).to_string(float_format="%.2f%%"))

    # 3. Plot the bar chart
    plt.figure(figsize=(12, 7)) # Made wider to fit all 7 classes
    ax = sns.barplot(
        x=win_rate.index, 
        y=win_rate.values, 
        palette=palette,
        order=order
    )
    
    plt.title(f'Player 1 Win Rate by {title}')
    plt.ylabel('P1 Win Rate (%)')
    plt.xlabel('Battle Class')
    
    # Set a detailed Y-axis scale
    plt.ylim(ylim_range[0], ylim_range[1])
    
    plt.axhline(50, color='red', linestyle='--', label='50% Baseline')
    plt.legend()
    
    # Add count labels on top of bars
    for i, p in enumerate(ax.patches):
        class_name = ax.get_xticklabels()[i].get_text()
        if class_name in class_counts:
            count = class_counts[class_name]
            ax.annotate(
                f'n = {count}', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', 
                xytext=(0, 9), 
                textcoords='offset points'
            )
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    df_all = analyze_battles(TRAIN_FILE)
    
    if df_all is not None:
        
        # --- [NEW] PLOT 1: THE "WHOLE" PLOT ---
        print("\n" + "="*50)
        print(" ANALYSIS 1: ALL BATTLE CLASSES (Combined)")
        print("="*50)
        
        all_class_order = [
            "Standard Game", "Status Game", "Setup Game", "Mixed Game",
            "P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"
        ]
        
        plot_analysis(
            df=df_all,
            title="All Battle Classes",
            order=all_class_order,
            palette="Spectral",
            ylim_range=(40, 60) # Zoom in
        )

        # --- [NEW] Filter the data for Plots 2 and 3 ---
        sacrifice_classes = ["P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"]
        df_explosion = df_all[df_all['battle_class'].isin(sacrifice_classes)].copy()
        df_dynamic = df_all[~df_all['battle_class'].isin(sacrifice_classes)].copy()


        # --- PLOT 2: "NO SACRIFICE" BATTLES ---
        print("\n" + "="*50)
        print(" ANALYSIS 2: 'NO SACRIFICE' BATTLES (46% of meta)")
        print("="*50)
        
        dynamic_order = ["Standard Game", "Status Game", "Setup Game", "Mixed Game"]
        
        plot_analysis(
            df=df_dynamic,
            title="'No Sacrifice' Dominant Strategy",
            order=dynamic_order,
            palette="Blues_d",
            ylim_range=(40, 60) # Zoom in
        )

        # --- PLOT 3: "SACRIFICE" BATTLES ---
        print("\n" + "="*50)
        print(" ANALYSIS 3: 'SACRIFICE GAME' BATTLES (54% of meta)")
        print("="*50)
        
        explosion_order = ["P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"]
        
        plot_analysis(
            df=df_explosion,
            title="'Sacrifice' Battle Class",
            order=explosion_order,
            palette="Oranges_d",
            ylim_range=(40, 60) # Zoom in
        )