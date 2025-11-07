import json
import pandas as pd
import glob
from collections import Counter
import matplotlib.pyplot as plt
import os
import re
import numpy as np 

# --- 1. Get total counts from all battles ---
def get_total_baseline_counts(jsonl_file):
    """
    Reads the entire train.jsonl file *once* to get the
    total counts of all P1 Pokémon, P2 Leads, Statuses,
    Effects, and Moves, plus the total battle count.
    """
    print(f"Starting analysis of *entire* '{jsonl_file}' for baseline counts...")
    p1_team_total = Counter()
    p2_lead_total = Counter()
    statuses_total = Counter()
    effects_total = Counter()
    moves_total = Counter() # <-- ADDED
    
    total_battles = 0
    try:
        with open(jsonl_file, 'r') as f:
            for line in f:
                try:
                    battle = json.loads(line)
                    total_battles += 1
                    
                    if 'p1_team_details' in battle:
                        for pokemon in battle['p1_team_details']:
                            p1_team_total[pokemon['name']] += 1
                    
                    if 'p2_lead_details' in battle and battle['p2_lead_details']:
                        p2_lead_total[battle['p2_lead_details']['name']] += 1
                    
                    for turn in battle.get('battle_timeline', []):
                        # --- ADDED MOVES TO BASELINE ---
                        for move_key in ['p1_move_details', 'p2_move_details']:
                            if turn[move_key]:
                                moves_total[turn[move_key]['name']] += 1
                                
                        for state_key in ['p1_pokemon_state', 'p2_pokemon_state']:
                            if turn[state_key]:
                                status = turn[state_key]['status']
                                if status != 'nostatus':
                                    statuses_total[status] += 1
                                
                                for effect in turn[state_key]['effects']:
                                    if effect != 'noeffect':
                                        effects_total[effect] += 1
                            
                except json.JSONDecodeError:
                    continue # Skip bad lines
                    
    except FileNotFoundError:
        print(f"FATAL ERROR: The file '{jsonl_file}' was not found.")
        return None, 0
    except Exception as e:
        print(f"An error occurred during total analysis: {e}")
        return None, 0
        
    print(f"Baseline analysis complete. Found {total_battles} total battles.")
    
    baseline_counts = {
        'p1_team': p1_team_total,
        'p2_lead': p2_lead_total,
        'statuses': statuses_total,
        'effects': effects_total,
        'moves': moves_total # <-- ADDED
    }
    
    return baseline_counts, total_battles


# --- 2. Analyze a specific fold's error battles ---
def analyze_battles_for_fold(jsonl_file, battle_ids, fold_filename):
    """
    Reads the train.jsonl file and analyzes *only* the battles
    whose IDs are in the battle_ids set for a specific fold.
    (This function is unchanged)
    """
    
    p1_team_pokemon = Counter()
    p2_lead_pokemon = Counter()
    moves_used = Counter()
    statuses_inflicted = Counter()
    effects_applied = Counter()
    
    analyzed_count = 0
    try:
        with open(jsonl_file, 'r') as f:
            for line in f:
                try:
                    battle = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if battle.get('battle_id') not in battle_ids:
                    continue
                
                analyzed_count += 1
                
                if 'p1_team_details' in battle:
                    for pokemon in battle['p1_team_details']:
                        p1_team_pokemon[pokemon['name']] += 1
                
                if 'p2_lead_details' in battle and battle['p2_lead_details']:
                    p2_lead_pokemon[battle['p2_lead_details']['name']] += 1
                
                for turn in battle.get('battle_timeline', []):
                    for move_key in ['p1_move_details', 'p2_move_details']:
                        if turn[move_key]:
                            moves_used[turn[move_key]['name']] += 1
                    
                    for state_key in ['p1_pokemon_state', 'p2_pokemon_state']:
                        if turn[state_key]:
                            status = turn[state_key]['status']
                            if status != 'nostatus':
                                statuses_inflicted[status] += 1
                            
                            for effect in turn[state_key]['effects']:
                                if effect != 'noeffect':
                                    effects_applied[effect] += 1
    except FileNotFoundError:
        print(f"Error: The file '{jsonl_file}' was not found.")
        return None 
    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        return None 

    if analyzed_count == 0:
        print("\nAnalysis complete, but no matching battles were found in the .jsonl file.")
        return None 

    # --- Print Results for the Fold ---
    print(f"\n--- Analysis Complete for {fold_filename} ---")
    print(f"Analyzed a total of {analyzed_count} matching battles.\n")
    # ... (printouts are minimal for speed) ...

    return {
        'p1_team_counts': p1_team_pokemon,
        'p2_lead_counts': p2_lead_pokemon,
        'moves_counts': moves_used,
        'statuses_counts': statuses_inflicted,
        'effects_counts': effects_applied,
        'battles_in_fold': analyzed_count 
    }

# --- 3. Plotting function for stacked charts (unchanged) ---
def plot_stacked_bar_chart(df_data, title, ylabel, top_n=15):
    """
    Creates and SHOWS a stacked horizontal bar chart from a DataFrame.
    """
    if df_data.empty:
        print(f"No data to plot for {title}.")
        return

    df_data['total'] = df_data.sum(axis=1)
    df_top_n = df_data.sort_values(by='total', ascending=True).tail(top_n)
    df_to_plot = df_top_n.drop(columns='total')

    ax = df_to_plot.plot(
        kind='barh', 
        stacked=True, 
        figsize=(14, 10), 
        colormap='tab10'
    )
    
    plt.title(title, fontsize=18)
    plt.xlabel('Total Appearances / Uses', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    
    plt.legend(title='Fold', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout() 
    
    try:
        print(f"Displaying plot for '{title}'...")
        plt.show()
    except Exception as e:
        print(f"Could not display plot. Error: {e}")
    
    plt.close()

# --- 4. Helper function to build rate DataFrames (unchanged) ---
def _get_rate_dataframe(error_counts, normal_counts, error_battles, normal_battles, entity_label='Entity'):
    """
    Calculates rates for all entities (Pokemon, Status, etc.)
    and returns a DataFrame.
    """
    if normal_battles == 0 or error_battles == 0:
        print(f"Cannot calculate rates. Total normal or error battles is zero for {entity_label}.")
        # For P1/P2, rate is per battle, so 0 battles = 0 rate.
        # For Moves/Status/Effects, rate is per... something else. 
        # We'll use per-battle for simplicity, as it's the *relative* diff we care about.
        return pd.DataFrame() # Return empty DataFrame
        
    all_entities = set(error_counts.keys()) | set(normal_counts.keys())
    
    plot_data = []
    for entity in all_entities:
        error_count = error_counts.get(entity, 0)
        normal_count = normal_counts.get(entity, 0)
        
        # Calculate rate *per battle*
        # This is correct for P1/P2 Team/Lead (e.g., % of battles a team had Tauros)
        # For Moves/Statuses/Effects, this is "avg uses/instances per battle" * 100
        # This is still a valid comparison metric.
        error_rate = (error_count / error_battles) * 100
        normal_rate = (normal_count / normal_battles) * 100
        
        plot_data.append({
            entity_label: entity,
            'Error Battle %': error_rate,
            'Normal Battle %': normal_rate,
            'Difference': error_rate - normal_rate # The key difference
        })
        
    return pd.DataFrame(plot_data).set_index(entity_label)


# --- 5. PLOTTING FUNCTION (NORMAL vs ERROR) (unchanged) ---
def plot_rate_comparison_normal_vs_error(df_rates, ylabel, title_prefix, top_n=15):
    """
    Compares rates, sorted by 'Error Battle %'.
    """
    if df_rates.empty:
        print(f"Rate DataFrame for {ylabel} is empty, skipping plot.")
        return
        
    df_plot = df_rates.sort_values(by='Error Battle %', ascending=True).tail(top_n)
    
    ax = df_plot[['Error Battle %', 'Normal Battle %']].plot(kind='barh', figsize=(14, 10))
    
    plt.title(f'{title_prefix}: Error vs. Normal (Sorted by Error %)', fontsize=18)
    plt.xlabel('Appearance Rate / Uses per 100 Battles', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend(title='Battle Type')
    plt.tight_layout()

    try:
        print(f"Displaying plot for '{title_prefix} (by Error %)'...")
        plt.show()
    except Exception as e:
        print(f"Could not display plot. Error: {e}")
    
    plt.close()

# --- 6. PLOTTING FUNCTION (DIFFERENCE) (unchanged) ---
def plot_rate_comparison_by_difference(df_rates, ylabel, title_prefix, top_n=15):
    """
    Compares rates, sorted by 'Difference', AND adds difference labels.
    """
    if df_rates.empty:
        print(f"Rate DataFrame for {ylabel} is empty, skipping plot.")
        return
        
    df_plot = df_rates.sort_values(by='Difference', ascending=True).tail(top_n)
    
    ax = df_plot[['Error Battle %', 'Normal Battle %']].plot(kind='barh', figsize=(14, 10))
    
    plt.title(f'{title_prefix}: Rate (Error vs. Normal) Sorted by Difference', fontsize=18)
    plt.xlabel('Appearance Rate / Uses per 100 Battles', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.legend(title='Battle Type')
    
    ax.text(0.5, 1.02, '(Sorted by biggest difference: Error % - Normal %)', 
            transform=ax.transAxes, ha='center', va='bottom', style='italic')

    # --- Add the difference labels ---
    for i, (entity, row) in enumerate(df_plot.iterrows()):
        x_pos = max(row['Error Battle %'], row['Normal Battle %'])
        diff_val = row['Difference']
        
        diff_str = f"+{diff_val:.2f}%" if diff_val > 0 else f"{diff_val:.2f}%"
        color = 'green' if diff_val > 0 else 'red'
        
        ax.text(x_pos + 0.5, i, diff_str, 
                va='center', ha='left', fontsize=9, fontweight='bold', color=color)

    current_xlim = ax.get_xlim()[1]
    ax.set_xlim(right=current_xlim * 1.20) # Add 20% space
    
    plt.tight_layout()

    try:
        print(f"Displaying plot for '{title_prefix} (by Difference)'...")
        plt.show()
    except Exception as e:
        print(f"Could not display plot. Error: {e}")
    
    plt.close()


# --- *** 7. MODIFIED Main Execution *** ---
if __name__ == "__main__":
    fold_files = sorted(glob.glob("cristian_analysis/csv_folds_errors/fold_*_k50_battle_ids.csv"))
    jsonl_path = 'dataset/train.jsonl' 
    output_dir = "analysis_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. GET TOTAL COUNTS FIRST ---
    total_counts, total_battles_in_file = get_total_baseline_counts(jsonl_path)
    
    if total_counts is None:
        print("Exiting due to error reading total counts from train.jsonl.")
    else:
        # Unpack total counts
        total_p1_counts = total_counts['p1_team']
        total_p2_lead_counts = total_counts['p2_lead']
        total_statuses_counts = total_counts['statuses']
        total_effects_counts = total_counts['effects']
        total_moves_counts = total_counts['moves'] # <-- ADDED

        # --- Lists to build DataFrames for error battles ---
        p1_team_data, p2_lead_data, moves_data, statuses_data, effects_data = [], [], [], [], []
        fold_names_index = []
        all_fold_analysis_data = []
        total_error_battles_found = 0
        
        if not fold_files:
            print("Error: No 'fold_..._k50_battle_ids.csv' files found.")
        else:
            print(f"Found {len(fold_files)} fold files to analyze: {fold_files}\n")
            
            # --- 2. ANALYZE ERROR BATTLES (FOLD BY FOLD) ---
            for fold_file in fold_files:
                print(f"\n=================================================")
                print(f"STARTING ANALYSIS FOR FOLD: {fold_file}")
                print(f"=================================================")
                
                try:
                    df = pd.read_csv(fold_file)
                    fold_battle_ids = set(df['battle_id'])
                    print(f"Loaded {len(fold_battle_ids)} battle IDs from {fold_file}.")
                    
                    results = analyze_battles_for_fold(jsonl_path, fold_battle_ids, fold_file)
                    
                    if results:
                        p1_team_data.append(results['p1_team_counts'])
                        p2_lead_data.append(results['p2_lead_counts'])
                        moves_data.append(results['moves_counts'])
                        statuses_data.append(results['statuses_counts'])
                        effects_data.append(results['effects_counts'])
                        total_error_battles_found += results['battles_in_fold'] 
                        
                        clean_name = os.path.basename(fold_file)
                        clean_name = re.sub(r'_k50_battle_ids\.csv$', '', clean_name)
                        fold_names_index.append(clean_name)
                        
                        serializable_results = {k: dict(v) if isinstance(v, Counter) else v for k, v in results.items()}
                        serializable_results['fold_name'] = fold_file
                        all_fold_analysis_data.append(serializable_results)
                    
                except Exception as e:
                    print(f"Error processing {fold_file}: {e}")
                
                print(f"\n--- END OF ANALYSIS FOR {fold_file} ---\n")

            print("\nAll folds analyzed.")
            
            # --- 3. SAVE JSON DATA ---
            try:
                per_fold_path = os.path.join(output_dir, "all_fold_analysis_data.json")
                with open(per_fold_path, 'w') as f:
                    json.dump(all_fold_analysis_data, f, indent=4)
                print(f"Saved all per-fold analysis data to '{per_fold_path}'")
            except Exception as e:
                print(f"Error saving JSON data: {e}")

            # --- 4. PROCESS AND PLOT STACKED CHARTS ---
            if p1_team_data:
                # Create DataFrames
                df_p1_teams = pd.DataFrame(p1_team_data, index=fold_names_index).transpose().fillna(0).astype(int)
                df_p2_leads = pd.DataFrame(p2_lead_data, index=fold_names_index).transpose().fillna(0).astype(int)
                df_moves = pd.DataFrame(moves_data, index=fold_names_index).transpose().fillna(0).astype(int)
                df_statuses = pd.DataFrame(statuses_data, index=fold_names_index).transpose().fillna(0).astype(int)
                df_effects = pd.DataFrame(effects_data, index=fold_names_index).transpose().fillna(0).astype(int)
                
                print("\nGenerating combined stacked plots for error battles...")
                plot_stacked_bar_chart(df_p1_teams, 'P1 Team (Error Battles, Stacked by Fold)', 'Pokémon', 15)
                plot_stacked_bar_chart(df_p2_leads, 'P2 Lead (Error Battles, Stacked by Fold)', 'Pokémon', 15)
                plot_stacked_bar_chart(df_moves, 'Moves Used (Error Battles, Stacked by Fold)', 'Move', 20)
                plot_stacked_bar_chart(df_statuses, 'Statuses (Error Battles, Stacked by Fold)', 'Status', 5)
                plot_stacked_bar_chart(df_effects, 'Effects (Error Battles, Stacked by Fold)', 'Effect', 5)
                
                # --- 5. CALCULATE RATES & PLOT RATE CHARTS ---
                print("\nCalculating and plotting 'Normal vs Error' rates...")
                
                # --- Aggregate error counters ---
                error_p1_totals = Counter()
                for c in p1_team_data: error_p1_totals.update(c)
                
                error_p2_lead_totals = Counter()
                for c in p2_lead_data: error_p2_lead_totals.update(c)
                
                error_statuses_totals = Counter()
                for c in statuses_data: error_statuses_totals.update(c)
                
                error_effects_totals = Counter()
                for c in effects_data: error_effects_totals.update(c)
                
                error_moves_totals = Counter() # <-- ADDED
                for c in moves_data: error_moves_totals.update(c)

                # --- Calculate normal counts ---
                normal_battles = total_battles_in_file - total_error_battles_found
                normal_p1_counts = total_p1_counts - error_p1_totals
                normal_p2_lead_counts = total_p2_lead_counts - error_p2_lead_totals
                normal_statuses_counts = total_statuses_counts - error_statuses_totals
                normal_effects_counts = total_effects_counts - error_effects_totals
                normal_moves_counts = total_moves_counts - error_moves_totals # <-- ADDED

                print(f"Total Battles: {total_battles_in_file}")
                print(f"Error Battles: {total_error_battles_found}")
                print(f"Normal Battles: {normal_battles}")
                
                # --- Build master rate DataFrames ---
                df_rates_p1 = _get_rate_dataframe(error_p1_totals, normal_p1_counts, total_error_battles_found, normal_battles, 'Pokemon')
                df_rates_p2 = _get_rate_dataframe(error_p2_lead_totals, normal_p2_lead_counts, total_error_battles_found, normal_battles, 'Pokemon')
                df_rates_status = _get_rate_dataframe(error_statuses_totals, normal_statuses_counts, total_error_battles_found, normal_battles, 'Status')
                df_rates_effect = _get_rate_dataframe(error_effects_totals, normal_effects_counts, total_error_battles_found, normal_battles, 'Effect')
                df_rates_moves = _get_rate_dataframe(error_moves_totals, normal_moves_counts, total_error_battles_found, normal_battles, 'Move') # <-- ADDED
                
                # --- Plot P1 Team ---
                plot_rate_comparison_normal_vs_error(df_rates_p1, 'Pokémon', 'P1 Team', 15)
                plot_rate_comparison_by_difference(df_rates_p1, 'Pokémon', 'P1 Team', 15)
                
                # --- Plot P2 Lead ---
                plot_rate_comparison_normal_vs_error(df_rates_p2, 'Pokémon', 'P2 Lead', 15)
                plot_rate_comparison_by_difference(df_rates_p2, 'Pokémon', 'P2 Lead', 15)
                
                # --- Plot Moves ---
                plot_rate_comparison_normal_vs_error(df_rates_moves, 'Move', 'Move', 20) # <-- ADDED
                plot_rate_comparison_by_difference(df_rates_moves, 'Move', 'Move', 20) # <-- ADDED

                # --- Plot Statuses ---
                plot_rate_comparison_normal_vs_error(df_rates_status, 'Status', 'Status', 5)
                plot_rate_comparison_by_difference(df_rates_status, 'Status', 'Status', 5)
                
                # --- Plot Effects ---
                plot_rate_comparison_normal_vs_error(df_rates_effect, 'Effect', 'Effect', 5)
                plot_rate_comparison_by_difference(df_rates_effect, 'Effect', 'Effect', 5)
                
                
                print(f"\nAnalysis complete. Data saved in '{output_dir}' directory.")
            else:
                print("No data was collected from error folds, so no plots will be generated.")