import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from tqdm import tqdm

# --- Configuration ---
# [NEW] Path to the full dataset (for denominators)
# !!! Make sure this points to your full 'train.jsonl' file !!!
TRAIN_FILE = "dataset/train.jsonl" 

# Path to the file of mispredicted battles (for numerators)
# !!! Make sure this points to your 'sorted_errors.jsonl' file !!!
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
def classify_battles_from_file(filepath):
    """
    Loads all battles from a given file and classifies them.
    Returns a DataFrame with one column: 'battle_class'
    """
    print(f"Loading battles from '{filepath}'...")
    
    battle_results = []
    
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        for line in tqdm(lines, desc=f"Classifying {os.path.basename(filepath)}"):
            try:
                battle = json.loads(line)
                
                # Call the classifier
                battle_class = classify_battle_dynamics(battle)
                
                battle_results.append({
                    'battle_class': battle_class
                })
            except Exception as e:
                pass
        
        return pd.DataFrame(battle_results)

    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        print("Please check the TRAIN_FILE and ERROR_FILE_PATH constants at the top of the script.")
        return None
# --- [END MODIFIED] ---

# --- [MODIFIED] Plotting Function ---
def plot_analysis(df_ratios, title, order, palette):
    """
    Helper function to create the plots.
    NOW PLOTS MISPREDICTION RATE (%) INSTEAD OF COUNTS.
    """
    
    # 1. Print the full data table for this plot
    print(f"\nMisprediction Rate Data for: {title}")
    # Reindex, fill NaNs for printing, and format
    print_df = df_ratios.reindex(order).fillna(0)
    print(print_df.to_string(
        float_format="%.2f", 
        formatters={'Error_Count': '{:,.0f}'.format, 'Total_Count': '{:,.0f}'.format}
    ))
    
    # 2. Prepare data for plotting (Error_Rate)
    data_to_plot = df_ratios['Error_Rate'].reindex(order).dropna()

    # 3. Plot the bar chart
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(
        x=data_to_plot.index, 
        y=data_to_plot.values, 
        palette=palette,
        order=order
    )
    
    plt.title(f'Misprediction Rate by {title}')
    plt.ylabel('Misprediction Rate (%)')
    plt.xlabel('Battle Class')
    
    # 4. Add new, detailed annotations
    for i, p in enumerate(ax.patches):
        height = p.get_height()
        class_name = ax.get_xticklabels()[i].get_text()
        
        if class_name in df_ratios.index:
            error_n = df_ratios.loc[class_name, 'Error_Count']
            total_n = df_ratios.loc[class_name, 'Total_Count']
            annotation_text = f'{height:.1f}%\n(n={error_n:,.0f} / {total_n:,.0f})'
            
            ax.annotate(
                annotation_text, 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', 
                xytext=(0, 12), 
                textcoords='offset points'
            )
    
    plt.tight_layout()
    # [CORRECTED] Reverted to plt.show() as requested
    plt.show()
# --- [END MODIFIED] ---

if __name__ == "__main__":
    
    # --- [NEW] STEP 1: Get Total Counts from ALL battles ---
    df_all_battles = classify_battles_from_file(TRAIN_FILE)
    if df_all_battles is None:
        sys.exit()
        
    # Get the denominator: total counts of each class
    total_counts = df_all_battles['battle_class'].value_counts().rename("Total_Count")

    # --- [NEW] STEP 2: Get Error Counts from mispredicted battles ---
    df_error_battles = classify_battles_from_file(ERROR_FILE_PATH)
    if df_error_battles is None:
        sys.exit()
        
    # Get the numerator: error counts of each class
    error_counts = df_error_battles['battle_class'].value_counts().rename("Error_Count")

    # --- [NEW] STEP 3: Combine and Calculate Ratios ---
    print("\n" + "="*50)
    print(" COMBINING TOTALS AND ERRORS")
    print("="*50)
    
    df_ratios = pd.DataFrame([total_counts, error_counts]).T
    
    df_ratios['Error_Count'] = df_ratios['Error_Count'].fillna(0).astype(int)
    df_ratios['Total_Count'] = df_ratios['Total_Count'].fillna(0).astype(int)
    
    df_ratios['Error_Rate'] = (df_ratios['Error_Count'] / df_ratios['Total_Count'].replace(0, pd.NA)) * 100
    
    df_ratios = df_ratios.sort_values(by="Error_Rate", ascending=False)
    
    print("Combined Ratio Analysis (All Classes):")
    print(df_ratios.to_string(
        float_format="%.2f", 
        formatters={'Error_Count': '{:,.0f}'.format, 'Total_Count': '{:,.0f}'.format}
    ))

    # --- [MODIFIED] PLOTTING SECTION ---
    
    df_all_ratios = df_ratios
    
    if df_all_ratios is not None:
        
        # --- PLOT 1: THE "WHOLE" PLOT ---
        print("\n" + "="*50)
        print(" ANALYSIS 1: ALL MISPREDICTED BATTLE CLASSES (Combined)")
        print("="*50)
        
        all_class_order = [
            "Standard Game", "Status Game", "Setup Game", "Mixed Game",
            "P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"
        ]
        
        plot_analysis(
            df_ratios=df_all_ratios,
            title="All Battle Classes",
            order=all_class_order,
            palette="Spectral"
        )

        # --- Filter the data for Plots 2 and 3 ---
        sacrifice_classes = ["P1_Only_Exploded", "P2_Only_Exploded", "Both_Exploded"]
        
        df_explosion_ratios = df_all_ratios[df_all_ratios.index.isin(sacrifice_classes)].copy()
        df_dynamic_ratios = df_all_ratios[~df_all_ratios.index.isin(sacrifice_classes)].copy()


        # --- PLOT 2: "NO SACRIFICE" BATTLES ---
        print("\n" + "="*50)
        print(" ANALYSIS 2: 'NO SACRIFICE' BATTLES")
        print("="*50)
        
        dynamic_order = ["Standard Game", "Status Game", "Setup Game", "Mixed Game"]
        
        plot_analysis(
            df_ratios=df_dynamic_ratios,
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
            df_ratios=df_explosion_ratios,
            title="'Sacrifice' Battle Class",
            order=explosion_order,
            palette="Oranges_d"
        )

    # [CORRECTED] Removed the PNG print statement
    print("\nAnalysis complete.")