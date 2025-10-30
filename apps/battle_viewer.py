import streamlit as st
import pandas as pd
import json
import os
import numpy as np
import sys
from pathlib import Path
import joblib
sys.path.append(str(Path(__file__).parent.parent))
from load_data import load_train_data
from features import (
    create_simple_features, add_interaction_features
)

# --- Constants ---
MODELS_DIR = 'models'
REPORTS_DIR = 'reports'
DATA_PATH = os.path.join('dataset', 'train.jsonl')

# --- Loaders ---
@st.cache_data
def load_data():
    data = load_train_data(DATA_PATH)
    return data

@st.cache_resource
def load_model(model_path):
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        st.error(f"Model not found at {model_path}")
        return None

@st.cache_data
def load_features_from_csv(csv_path):
    try:
        df = pd.read_csv(csv_path)
        if 'feature' not in df.columns:
            st.error(f"CSV file at {csv_path} must have a 'feature' column.")
            return None
        return df['feature'].tolist()
    except FileNotFoundError:
        st.warning(f"Feature CSV not found at {csv_path}. Using all features.")
        return None

@st.cache_data
def get_available_files(directory, extension):
    if not os.path.isdir(directory):
        return []
    return [f for f in os.listdir(directory) if f.endswith(extension)]

FEATURES_CSV = os.path.join('reports', 'feature_importances.csv')
DEFAULT_TOP_K = 300

def load_top_features(top_k=DEFAULT_TOP_K):
    if os.path.exists(FEATURES_CSV):
        try:
            df = pd.read_csv(FEATURES_CSV)
            if 'feature' in df.columns:
                # Handle different feature importance formats
                if 'selected' in df.columns and 'ranking' in df.columns:
                    sel = df[df['selected'] == True]
                    if not sel.empty:
                        df_top = sel.sort_values('ranking', ascending=True)
                        if top_k == 0:
                            return [f for f in df_top['feature'].tolist()]
                        return [f for f in df_top['feature'].tolist()[:top_k]]
                elif 'importance' in df.columns:
                    df_top = df.sort_values('importance', ascending=False)
                    if top_k == 0:
                        return [f for f in df_top['feature'].tolist()]
                    return [f for f in df_top['feature'].tolist()[:top_k]]
                # Fallback for other formats
                if top_k == 0:
                    return [f for f in df['feature'].tolist()]
                return [f for f in df['feature'].tolist()[:top_k]]
        except Exception as e:
            print(f'Warning: could not read {FEATURES_CSV}: {e}')
    print(f'No feature importances found at {FEATURES_CSV}; will use all features from test dataset')
    return None

def _get_model_feature_names(model):
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None:
            if hasattr(pre, 'feature_names_in_'):
                return list(pre.feature_names_in_)
            if hasattr(pre, 'steps'):
                for _, step in getattr(pre, 'steps'):
                    if hasattr(step, 'feature_names_in_'):
                        return list(step.feature_names_in_)
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    return None

def _get_model_n_features(model):
    if hasattr(model, 'named_steps'):
        pre = model.named_steps.get('pre')
        if pre is not None and hasattr(pre, 'n_features_in_'):
            return int(pre.n_features_in_)
        for _, step in model.named_steps.items():
            if hasattr(step, 'n_features_in_'):
                return int(step.n_features_in_)
    if hasattr(model, 'n_features_in_'):
        return int(model.n_features_in_)
    return None


def align_df_for_model(df, feature_list, model):
    # Ensure df contains the chosen feature_list
    if feature_list is not None:
        # Only keep columns that exist; missing ones will be added as NaN below
        df_use = df.copy()
        missing_cols = [c for c in feature_list if c not in df_use.columns]
        if missing_cols:
            # create a small DataFrame of NaNs and concat once to avoid fragmentation
            add = pd.DataFrame({c: np.nan for c in missing_cols}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        df_use = df_use[feature_list]
    else:
        # use all columns except battle_id/player_won
        df_use = df[[c for c in df.columns if c not in ['battle_id', 'player_won']]].copy()

    # Now align to model expected inputs
    model_feat = _get_model_feature_names(model)
    if model_feat is not None:
        # add missing
        for c in model_feat:
            if c not in df_use.columns:
                df_use[c] = np.nan
        return df_use[model_feat]

    nreq = _get_model_n_features(model)
    if nreq is not None:
        if df_use.shape[1] < nreq:
            n_missing = nreq - df_use.shape[1]
            add = pd.DataFrame({f'__pad_{i}': np.nan for i in range(n_missing)}, index=df_use.index)
            df_use = pd.concat([df_use, add], axis=1)
        return df_use.iloc[:, :nreq]

    return df_use



# --- Feature Generation ---
@st.cache_data
def generate_all_features(_data):
    """Generates features for the entire dataset at once and caches the result."""
    st.info("Generating features for all battles... (this happens once)")
    df = create_simple_features(list(_data))
    df = add_interaction_features(df)
    st.success("Feature generation complete.")
    return df

@st.cache_data
def load_predictions():
    """Load prediction results from CSV file generated by run_predictions.py"""
    predictions_path = os.path.join('reports', 'battle_predictions.csv')
    if not os.path.exists(predictions_path):
        return None
    
    try:
        return pd.read_csv(predictions_path)
    except Exception as e:
        st.error(f"Error loading predictions: {e}")
        return None

def get_prediction_indices(predictions_df):
    """Get correct and incorrect battle indices from predictions dataframe."""
    if predictions_df is None:
        return [], []
    
    correct_indices = predictions_df[predictions_df['is_correct'] == True]['battle_index'].tolist()
    incorrect_indices = predictions_df[predictions_df['is_correct'] == False]['battle_index'].tolist()
    
    return correct_indices, incorrect_indices


# --- UI Rendering ---
def render_battle(battle, predictions_df):
    st.header(f"Battle {battle.get('battle_id', 'unknown')}")

    # --- Prediction Section ---
    st.subheader("Model Prediction")
    
    battle_index = battle['battle_index']
    
    if predictions_df is not None:
        # Get prediction from loaded results
        pred_row = predictions_df[predictions_df['battle_index'] == battle_index]
        
        if not pred_row.empty:
            prediction = pred_row.iloc[0]['prediction']
            ground_truth = pred_row.iloc[0]['ground_truth']
            is_correct = pred_row.iloc[0]['is_correct']
            
            winner = "Player 1" if prediction == 1 else "Player 2"
            actual_winner = "Player 1" if ground_truth == 1 else "Player 2"
            
            # Show probability if available
            if 'probability_p1_win' in pred_row.columns:
                prob = pred_row.iloc[0]['probability_p1_win']
                st.metric("Predicted Winner", winner, f"{prob:.2%} confidence")
            else:
                st.metric("Predicted Winner", winner, "Probability not available")
            
            st.metric("Actual Winner", actual_winner)
            
            if is_correct:
                st.success("Prediction was CORRECT")
            else:
                st.error("Prediction was INCORRECT")
        else:
            st.warning("No prediction data for this battle")
    else:
        st.info("Run 'python run_predictions.py' to generate predictions")

    st.subheader('Basic info')
    st.write({
        'player_1_id': battle.get('p1_id'),
        'player_2_id': battle.get('p2_id'),
        'winner': 'Player 1' if battle.get('p1_won') else 'Player 2',
    })


    timeline = battle.get('battle_timeline', [])
    if not timeline:
        st.warning('No timeline data for this battle')
        return

    st.subheader('Turn-by-turn')
    for i, turn_data in enumerate(timeline, start=1):
        st.markdown(f"### Turn {turn_data.get('turn', i)}")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Player 1**")
            if turn_data.get('p1_pokemon_state'):
                st.json(turn_data['p1_pokemon_state'])
            if turn_data.get('p1_move_details'):
                st.write("*Move Details*")
                st.json(turn_data['p1_move_details'])

        with col2:
            st.write("**Player 2**")
            if turn_data.get('p2_pokemon_state'):
                st.json(turn_data['p2_pokemon_state'])
            if turn_data.get('p2_move_details'):
                st.write("*Move Details*")
                st.json(turn_data['p2_move_details'])


def main():
    st.title('Battle Viewer & Predictor')
    st.write('Load battles, inspect turn-by-turn progression, and see model predictions.')

    # --- Sidebar for selections ---
    st.sidebar.title('Configuration')
    
    data = load_data()
    if not data:
        st.error('No data loaded. Check dataset path.')
        return
        
    # Add an index to each battle dictionary for easy lookup
    for i, battle in enumerate(data):
        battle['battle_index'] = i

    # Load predictions if available
    predictions_df = load_predictions()

    # --- Battle Selection ---
    st.sidebar.header("Battle Selection")
    
    # Default to showing all battles
    battle_indices_to_show = list(range(len(data)))
    
    if predictions_df is not None:
        correct_indices, incorrect_indices = get_prediction_indices(predictions_df)
        
        # Let the user choose which list to view
        view_mode = st.sidebar.radio(
            "Filter Battles By Prediction",
            ('All', 'Correct', 'Incorrect'),
            captions=[
                f"{len(data)} battles",
                f"{len(correct_indices)} correct",
                f"{len(incorrect_indices)} incorrect"
            ]
        )

        if view_mode == 'Correct':
            battle_indices_to_show = correct_indices
        elif view_mode == 'Incorrect':
            battle_indices_to_show = incorrect_indices
    else:
        st.sidebar.info("Run 'python run_predictions.py --model <model> --feature-csv <csv>' to enable prediction filtering")
    
    if not battle_indices_to_show:
        st.sidebar.warning("No battles in this category.")
        return

    selected_battle_index = st.sidebar.selectbox("Select Battle Index", battle_indices_to_show)
    
    battle = data[selected_battle_index]

    # --- Main Panel ---
    render_battle(battle, predictions_df)
    
    # The rest of the timeline rendering
    timeline = battle.get('battle_timeline', [])
    if not timeline:
        st.warning('No timeline data for this battle')
        return

    st.subheader('Turn-by-turn')
    for i, turn_data in enumerate(timeline, start=1):
        st.markdown(f"### Turn {turn_data.get('turn', i)}")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Player 1**")
            if turn_data.get('p1_pokemon_state'):
                st.json(turn_data['p1_pokemon_state'])
            if turn_data.get('p1_move_details'):
                st.write("*Move Details*")
                st.json(turn_data['p1_move_details'])

        with col2:
            st.write("**Player 2**")
            if turn_data.get('p2_pokemon_state'):
                st.json(turn_data['p2_pokemon_state'])
            if turn_data.get('p2_move_details'):
                st.write("*Move Details*")
                st.json(turn_data['p2_move_details'])

if __name__ == '__main__':
    main()
