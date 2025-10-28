import joblib
import os
import pandas as pd
import numpy as np
import sys
import json  # <-- Added for saving JSONL
from sklearn.pipeline import Pipeline

# --- Import your custom functions ---
try:
    from load_data import load_train_data
    from features import create_simple_features, add_interaction_features
except ImportError:
    print("Error: Could not import 'load_data.py' or 'features.py'.")
    print("Please ensure these files are in the same directory or in your PYTHONPATH.")
    sys.exit(1)

# --- Configuration ---
TRAIN_PATH = os.path.join('dataset', 'train.jsonl')
MODEL_DIR = 'models'

# Set this to the name of the model you want to analyze
BEST_MODEL_NAME = 'stacking_best.joblib' 

# --- [NEW] ---
# Define where to save the sorted error JSONL file
ERROR_JSONL_PATH = os.path.join('reports', 'sorted_errors.jsonl')
# ---

MODEL_PATH = os.path.join(MODEL_DIR, BEST_MODEL_NAME)
BEST_FEATURES_PATH = os.path.join(MODEL_DIR, f'{BEST_MODEL_NAME.replace(".joblib", "")}_features.joblib')
os.makedirs('reports', exist_ok=True) # Ensure 'reports' directory exists

# --- 0. Load Model and Feature List ---
print(f"Loading model {MODEL_PATH} for error analysis...")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}")
    print("Please make sure you have trained your models first.")
    sys.exit(1)

try:
    print(f"Loading feature list from {BEST_FEATURES_PATH}...")
    features = joblib.load(BEST_FEATURES_PATH)
    print(f"Successfully loaded {len(features)} features used by the model.")
except FileNotFoundError:
    print(f"Error: Feature list not found at {BEST_FEATURES_PATH}")
    print("Please re-run your 'train.py' script (after modifying it) to save the best model AND its feature list.")
    sys.exit(1)
except Exception as e:
    print(f"Error loading feature list: {e}")
    sys.exit(1)


# --- 1. Re-create the training data ---
print("Loading training data and creating all features...")
train_data = load_train_data(TRAIN_PATH)

# Note: Make sure these function calls match the flags you used during training
base_feature_df = create_simple_features(train_data)
full_feature_df = add_interaction_features(base_feature_df) 

# Ensure all loaded features are present in the dataframe
missing_in_df = [f for f in features if f not in full_feature_df.columns]
if missing_in_df:
    print(f"Error: The 'full_feature_df' is missing {len(missing_in_df)} features that the model requires.")
    print(f"Missing features: {missing_in_df[:5]}...")
    sys.exit(1)
    
# Create the final analysis_df
analysis_df = full_feature_df[features].copy()

# Robustly add core and lead name columns, checking if they exist first
core_cols = ['battle_id', 'player_won']
for col in core_cols:
    if col in base_feature_df.columns:
        analysis_df[col] = base_feature_df[col]
    else:
        print(f"CRITICAL Warning: Core column '{col}' not found in base_feature_df.")

lead_name_cols = ['p1_lead_name', 'p2_lead_name']
for col in lead_name_cols:
    if col in base_feature_df.columns:
        analysis_df[col] = base_feature_df[col]
    else:
        print(f"Warning: Lead name column '{col}' not found. Analysis 3 will be skipped.")

# Prepare arrays for sklearn
if 'player_won' not in analysis_df.columns:
    print("Error: 'player_won' column is missing. Cannot continue.")
    sys.exit(1)
    
X = analysis_df[features].values
y = analysis_df['player_won'].values


# --- 2. Get Model Predictions & Probabilities ---
print("Generating predictions on the training data...")
try:
    y_pred_proba = model.predict_proba(X)[:, 1] # Get probability of "Won" (class 1)
    y_pred = (y_pred_proba >= 0.5).astype(int)
except Exception as e:
    print(f"Error during prediction: {e}")
    sys.exit(1)

# --- 3. Build the Analysis DataFrame ---
print("Building analysis DataFrame...")
analysis_df['prediction'] = y_pred
analysis_df['probability_win'] = y_pred_proba
analysis_df['is_correct'] = (analysis_df['prediction'] == analysis_df['player_won'])

analysis_df['error_confidence'] = np.where(
    analysis_df['is_correct'] == False,
    np.abs(analysis_df['probability_win'] - 0.5) * 2, # Scale 0-1
    0
)

# Sort by the most confident errors
analysis_df = analysis_df.sort_values(by='error_confidence', ascending=False)

# --- 4. Perform and Print Analysis ---
print("\n" + "="*50)
print(f"Error Analysis for: {BEST_MODEL_NAME}")
print("="*50)

total_battles = len(analysis_df)
total_errors = len(analysis_df[analysis_df['is_correct'] == False])
accuracy = 100 * (1 - (total_errors / total_battles))
print(f"\nOverall Training Accuracy: {accuracy:.2f}% ({total_errors} errors out of {total_battles})")

# --- Analysis 1: Show Most Confident Errors ---
print("\n--- 10 Most Confident Errors (Model was sure, but WRONG) ---")
df_errors = analysis_df[analysis_df['is_correct'] == False]
confident_errors = df_errors.head(10)
print(confident_errors[['battle_id', 'player_won', 'prediction', 'probability_win', 'error_confidence']])
print("\n>> Action: Look up these 'battle_id's in 'train.jsonl' to see what happened in the timeline!")

# --- Analysis 2: Compare Feature Distributions ---
# (This section is unchanged, will print comparison)
print("\n--- Feature Distribution Comparison (Errors vs. Correct) ---")
df_correct = analysis_df[analysis_df['is_correct'] == True]
features_to_compare = [
    'p1_team_avg_speed', 'p2_team_avg_speed', 'p1_team_avg_hp', 'p2_team_avg_hp',
    'p1_lead_speed', 'p2_lead_speed', 'p1_team_type_count_water',
    'p1_team_type_count_normal', 'p1_lead_atk', 'p2_lead_def'
]
features_to_compare = [f for f in features_to_compare if f in analysis_df.columns]
if features_to_compare:
    desc_errors = df_errors[features_to_compare].describe().T
    desc_correct = df_correct[features_to_compare].describe().T
    comparison = pd.DataFrame({'error_mean': desc_errors['mean'], 'correct_mean': desc_correct['mean']})
    comparison['delta'] = comparison['error_mean'] - comparison['correct_mean']
    print("Comparing mean values for key features (sorted by absolute difference):")
    print(comparison.sort_values(by='delta', key=abs, ascending=False))
else:
    print("Skipped feature comparison (key features not found).")

# --- Analysis 3: Find Problematic Leads ---
# (This section is unchanged, will print lead counts)
if 'p1_lead_name' in analysis_df.columns and 'p2_lead_name' in analysis_df.columns:
    print("\n--- Most Common P1 Leads in Errors ---")
    print(df_errors['p1_lead_name'].value_counts().head(10))
    print("\n--- Most Common P2 Leads in Errors ---")
    print(df_errors['p2_lead_name'].value_counts().head(10))
else:
    print("Skipped lead analysis (lead name columns not found).")


# --- Section 5: Save Sorted Errors to JSONL ---
print("\n" + "="*50)
print(f"Saving sorted error battles to {ERROR_JSONL_PATH}...")
if not df_errors.empty:
    sorted_error_ids = df_errors['battle_id'].tolist()
    error_id_set = set(sorted_error_ids)
    battles_by_id = {}
    
    print(f"Buffering original battles from {TRAIN_PATH}...")
    try:
        with open(TRAIN_PATH, 'r', encoding='utf-8') as f_in:
            for line in f_in:
                if not line.strip():
                    continue
                try:
                    # Parse to get the ID
                    battle = json.loads(line)
                    battle_id = battle.get('battle_id')
                    
                    # If this is an error battle, store the raw line
                    if battle_id in error_id_set:
                        battles_by_id[battle_id] = line.strip()
                        
                except json.JSONDecodeError:
                    print(f"Warning: Skipping malformed JSON line in {TRAIN_PATH}")
        
        print(f"Writing {len(sorted_error_ids)} sorted error battles...")
        with open(ERROR_JSONL_PATH, 'w', encoding='utf-8') as f_out:
            for battle_id in sorted_error_ids:
                battle_line = battles_by_id.get(battle_id)
                if battle_line:
                    f_out.write(battle_line + '\n')
                else:
                    print(f"Warning: Could not find battle_id {battle_id} in buffer.")
        
        print(f"✓ Successfully saved sorted errors to {ERROR_JSONL_PATH}")

    except FileNotFoundError:
        print(f"Error: Original data file not found at {TRAIN_PATH}. Cannot save errors.")
    except Exception as e:
        print(f"An error occurred during saving: {e}")
        
else:
    print("No errors found to save.")

print("\nAnalysis complete.")
