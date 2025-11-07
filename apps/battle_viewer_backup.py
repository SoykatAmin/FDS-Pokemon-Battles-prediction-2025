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
TRAIN_DATA_PATH = os.path.join('dataset', 'train.jsonl')
TEST_DATA_PATH = os.path.join('dataset', 'test.jsonl')

# --- Loaders ---
@st.cache_data
def load_train_data():
    data = load_train_data(TRAIN_DATA_PATH)
    return data

@st.cache_data
def load_test_data():
    """Load test data (without player_won field)"""
    try:
        test_data = []
        with open(TEST_DATA_PATH, 'r') as f:
            for line in f:
                if line.strip():
                    battle = json.loads(line.strip())
                    test_data.append(battle)
        return test_data
    except FileNotFoundError:
        st.error(f"Test data file not found at {TEST_DATA_PATH}")
        return []
    except Exception as e:
        st.error(f"Error loading test data: {e}")
        return []

@st.cache_data
def load_data_by_type(data_type):
    """Load data based on type selection"""
    if data_type == "Train Data":
        return load_train_data(), True  # has_ground_truth
    else:  # Test Data
        return load_test_data(), False  # no ground truth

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

def load_top_features_from_file(csv_path, top_k=DEFAULT_TOP_K):
    """Load top features from a specific CSV file"""
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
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
            print(f'Warning: could not read {csv_path}: {e}')
    print(f'No feature file found at {csv_path}; will use all features from dataset')
    return None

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
def generate_predictions_with_model(_model, _data, feature_list, model_name, feature_source, has_ground_truth=True):
    """Generate predictions using the selected model and features"""
    try:
        # Create a unique key for this prediction configuration
        config_key = f"{model_name}_{feature_source}_{len(feature_list) if feature_list else 'all'}"
        
        # Generate features for all battles
        df_all = generate_all_features(_data)
        
        # Align features to model requirements
        df_aligned = align_df_for_model(df_all, feature_list, _model)
        
        # Generate predictions
        predictions = _model.predict(df_aligned)
        
        # Get probabilities if available
        try:
            probabilities = _model.predict_proba(df_aligned)[:, 1]  # P(class=1)
        except:
            probabilities = None
        
        # Create results dataframe
        results = []
        for i, battle in enumerate(_data):
            result = {
                'battle_index': i,
                'battle_id': battle.get('battle_id', f'battle_{i}'),
                'prediction': int(predictions[i]),
                'config_key': config_key
            }
            
            # Only add ground truth and correctness if available
            if has_ground_truth:
                ground_truth = int(battle.get('player_won', battle.get('p1_won', 0)))
                result['ground_truth'] = ground_truth
                result['is_correct'] = int(predictions[i]) == ground_truth
            else:
                # For test data, set defaults
                result['ground_truth'] = None
                result['is_correct'] = None
            
            if probabilities is not None:
                result['probability_p1_win'] = float(probabilities[i])
                # Calculate confidence (distance from 0.5)
                result['confidence'] = abs(float(probabilities[i]) - 0.5) * 2
            else:
                result['confidence'] = 1.0  # Full confidence if no probabilities available
            
            results.append(result)
        
        return pd.DataFrame(results)
        
    except Exception as e:
        st.error(f"Error generating predictions: {e}")
        return None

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

def get_prediction_indices(predictions_df, has_ground_truth=True):
    """Get correct and incorrect battle indices from predictions dataframe."""
    if predictions_df is None:
        return [], []
    
    if not has_ground_truth:
        # For test data, return all indices as "unknown"
        all_indices = predictions_df['battle_index'].tolist()
        return [], []  # No correct/incorrect distinction without ground truth
    
    correct_indices = predictions_df[predictions_df['is_correct'] == True]['battle_index'].tolist()
    incorrect_indices = predictions_df[predictions_df['is_correct'] == False]['battle_index'].tolist()
    
    return correct_indices, incorrect_indices



# --- UI Rendering ---
def render_battle(battle, predictions_df, all_features_df=None, selected_features=None, has_ground_truth=True):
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
            
            # Show different layouts for train vs test data
            if has_ground_truth and ground_truth is not None:
                actual_winner = "Player 1" if ground_truth == 1 else "Player 2"
                
                # Show probability and confidence if available (with ground truth)
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if 'probability_p1_win' in pred_row.columns:
                        prob = pred_row.iloc[0]['probability_p1_win']
                        st.metric("Predicted Winner", winner, f"{prob:.2%} prob.")
                    else:
                        st.metric("Predicted Winner", winner)
                
                with col2:
                    if 'confidence' in pred_row.columns:
                        confidence = pred_row.iloc[0]['confidence']
                        st.metric("Confidence", f"{confidence:.1%}", "Model certainty")
                    else:
                        st.metric("Actual Winner", actual_winner)
                
                with col3:
                    st.metric("Actual Winner", actual_winner)
                
                if is_correct:
                    st.success("✅ Prediction was CORRECT")
                else:
                    st.error("❌ Prediction was INCORRECT")
            else:
                # Test data - no ground truth available
                col1, col2 = st.columns(2)
                
                with col1:
                    if 'probability_p1_win' in pred_row.columns:
                        prob = pred_row.iloc[0]['probability_p1_win']
                        st.metric("Predicted Winner", winner, f"{prob:.2%} prob.")
                    else:
                        st.metric("Predicted Winner", winner)
                
                with col2:
                    if 'confidence' in pred_row.columns:
                        confidence = pred_row.iloc[0]['confidence']
                        st.metric("Confidence", f"{confidence:.1%}", "Model certainty")
                
                st.info("📊 **Test Data** - No ground truth available for accuracy verification")
            
        else:
            st.warning("No predictions available for this battle")
    else:
        st.info("Generate predictions to see model output")
    
    # --- Feature Analysis Section ---
    if all_features_df is not None and battle_index < len(all_features_df):
        st.subheader("Feature Analysis")
        
        # Get features for this battle
        battle_features = all_features_df.iloc[battle_index]
        available_features = [col for col in all_features_df.columns 
                            if col not in ['battle_id', 'player_won']]
        
        # Create tabs for different feature views
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🔍 Search", "⭐ Selected", "📊 Outliers", "📋 All Features", "📈 Statistics"
        ])
        
        with tab1:
            st.write("**Search for specific features:**")
            search_term = st.text_input("Feature name contains:", placeholder="e.g., hp, attack, type")
            
            if search_term:
                matching_features = [f for f in available_features if search_term.lower() in f.lower()]
                if matching_features:
                    st.write(f"Found **{len(matching_features)}** features matching '{search_term}':")
                    
                    # Show matching features with values
                    search_data = []
                    for feature in matching_features[:20]:  # Limit to first 20 matches
                        value = battle_features[feature]
                        search_data.append({
                            'Feature': feature,
                            'Value': f"{value:.4f}" if isinstance(value, (int, float)) else str(value)
                        })
                    
                    if search_data:
                        st.dataframe(pd.DataFrame(search_data), width='stretch')
                    
                    if len(matching_features) > 20:
                        st.info(f"Showing first 20 of {len(matching_features)} matches. Refine search for more specific results.")
                else:
                    st.info(f"No features found containing '{search_term}'")
            else:
                st.info("Enter a search term to find features")
        
        with tab2:
            
            with col1:
                if 'probability_p1_win' in pred_row.columns:
                    prob = pred_row.iloc[0]['probability_p1_win']
                    st.metric("Predicted Winner", winner, f"{prob:.2%} prob.")
                else:
                    st.metric("Predicted Winner", winner)
            
            with col2:
                if 'confidence' in pred_row.columns:
                    confidence = pred_row.iloc[0]['confidence']
                    st.metric("Confidence", f"{confidence:.1%}", "Model certainty")
                else:
                    st.metric("Actual Winner", actual_winner)
            
            with col3:
                st.metric("Actual Winner", actual_winner)
            
            if is_correct:
                st.success("✅ Prediction was CORRECT")
            else:
                st.error("❌ Prediction was INCORRECT")
        else:
            st.warning("No prediction data for this battle")
    else:
        st.info("Run 'python run_predictions.py' to generate predictions")

    # --- Feature Inspection Section ---
    if all_features_df is not None:
        st.subheader("Feature Inspection")
        
        battle_index = battle['battle_index']
        
        # Get the feature values for this battle
        if battle_index < len(all_features_df):
            battle_features = all_features_df.iloc[battle_index]
            
            # Create tabs for different feature categories
            tab1, tab2, tab3, tab4 = st.tabs(["Search Features", "Selected Features", "Outlier Features", "All Features"])
            
            with tab1:
                st.write("**Search and inspect specific features:**")
                
                # Get all available feature names (excluding metadata columns)
                available_features = [col for col in all_features_df.columns 
                                    if col not in ['battle_id', 'player_won']]
                
                # Search box for features
                feature_search = st.text_input(
                    "Search for features (type partial name):",
                    help="Type part of a feature name to find it"
                )
                
                if feature_search:
                    # Filter features based on search
                    matching_features = [f for f in available_features 
                                       if feature_search.lower() in f.lower()]
                    
                    if matching_features:
                        st.write(f"Found {len(matching_features)} matching features:")
                        
                        # Show matching features in a selectbox
                        selected_feature = st.selectbox(
                            "Select feature to inspect:",
                            matching_features,
                            key="feature_search_select"

                        )
                        
                        if selected_feature:
                            feature_value = battle_features[selected_feature]
                            st.metric(
                                label=selected_feature,
                                value=f"{feature_value:.4f}" if isinstance(feature_value, (int, float)) else str(feature_value)
                            )
                            
                            # Show some context about this feature across all battles
                            if isinstance(feature_value, (int, float)):
                                feature_stats = all_features_df[selected_feature].describe()
                                mean_val = feature_stats['mean']
                                std_val = feature_stats['std']
                                
                                # Calculate z-score (how many standard deviations from mean)
                                z_score = (feature_value - mean_val) / std_val if std_val > 0 else 0
                                
                                st.write("**Feature statistics across all battles:**")
                                col1, col2, col3, col4, col5 = st.columns(5)
                                with col1:
                                    st.metric("Mean", f"{mean_val:.4f}")
                                with col2:
                                    st.metric("Std", f"{std_val:.4f}")
                                with col3:
                                    st.metric("Min", f"{feature_stats['min']:.4f}")
                                with col4:
                                    st.metric("Max", f"{feature_stats['max']:.4f}")
                                with col5:
                                    # Color code the z-score based on how extreme it is
                                    if abs(z_score) > 2.0:
                                        st.metric("Z-Score", f"{z_score:.2f}", "🔴 Extreme")
                                    elif abs(z_score) > 1.5:
                                        st.metric("Z-Score", f"{z_score:.2f}", "🟡 Notable")
                                    else:
                                        st.metric("Z-Score", f"{z_score:.2f}", "🟢 Normal")
                                
                                # Explanation of the z-score
                                if abs(z_score) > 2.0:
                                    st.warning(f"⚠️ This battle's value ({feature_value:.4f}) is **{abs(z_score):.1f} standard deviations** from the mean - very unusual!")
                                elif abs(z_score) > 1.5:
                                    st.info(f"ℹ️ This battle's value ({feature_value:.4f}) is **{abs(z_score):.1f} standard deviations** from the mean - notably different.")
                                else:
                                    st.success(f"✅ This battle's value ({feature_value:.4f}) is within **{abs(z_score):.1f} standard deviations** of the mean - typical.")
                                
                                # Show percentile
                                percentile = (all_features_df[selected_feature] <= feature_value).mean() * 100
                                st.write(f"**Percentile:** {percentile:.1f}% of battles have lower values for this feature")
                    else:
                        st.warning(f"No features found matching '{feature_search}'")
                else:
                    st.info("Type in the search box to find features")
            
            with tab2:
                if selected_features:
                    st.write(f"**Features used by the model ({len(selected_features)} total):**")
                    
                    # Show selected features in groups of 10
                    features_per_page = 10
                    total_pages = (len(selected_features) + features_per_page - 1) // features_per_page
                    
                    if total_pages > 1:
                        page = st.selectbox("Page", range(1, total_pages + 1), key="selected_features_page") - 1

                        start_idx = page * features_per_page
                        end_idx = min(start_idx + features_per_page, len(selected_features))
                        features_to_show = selected_features[start_idx:end_idx]
                        st.write(f"Showing features {start_idx + 1}-{end_idx} of {len(selected_features)}")
                    else:
                        features_to_show = selected_features
                    
                    # Display features in a table with deviation info
                    feature_data = []
                    for feature in features_to_show:
                        if feature in battle_features.index:
                            value = battle_features[feature]
                            
                            # Calculate deviation from mean for numeric features
                            deviation_info = ""
                            if isinstance(value, (int, float)):
                                if feature in all_features_df.columns:
                                    mean_val = all_features_df[feature].mean()
                                    std_val = all_features_df[feature].std()
                                    if std_val > 0:
                                        z_score = (value - mean_val) / std_val
                                        if abs(z_score) > 2.0:
                                            deviation_info = f"🔴 {z_score:+.1f}σ"
                                        elif abs(z_score) > 1.5:
                                            deviation_info = f"🟡 {z_score:+.1f}σ"
                                        else:
                                            deviation_info = f"🟢 {z_score:+.1f}σ"
                            
                            feature_data.append({
                                'Feature': feature,
                                'Value': f"{value:.4f}" if isinstance(value, (int, float)) else str(value),
                                'Deviation': deviation_info
                            })
                    
                    if feature_data:
                        st.dataframe(pd.DataFrame(feature_data), width='stretch')
                else:
                    st.info("No specific features selected - showing model used all available features")
            
            with tab3:
                st.write("**Features with unusual values for this battle:**")
                st.info("Features with values >1.5 standard deviations from the mean are shown")
                
                # Find outlier features (more than 1.5 standard deviations from mean)
                outlier_features = []
                for feature in available_features:
                    if feature in battle_features.index:
                        value = battle_features[feature]
                        if isinstance(value, (int, float)):
                            if feature in all_features_df.columns:
                                mean_val = all_features_df[feature].mean()
                                std_val = all_features_df[feature].std()
                                if std_val > 0:
                                    z_score = (value - mean_val) / std_val
                                    if abs(z_score) > 1.5:  # Threshold for outlier
                                        percentile = (all_features_df[feature] <= value).mean() * 100
                                        outlier_features.append({
                                            'Feature': feature,
                                            'Value': f"{value:.4f}",
                                            'Mean': f"{mean_val:.4f}",
                                            'Z-Score': f"{z_score:+.2f}",
                                            'Percentile': f"{percentile:.1f}%",
                                            'Severity': "🔴 Extreme" if abs(z_score) > 2.0 else "🟡 Notable"
                                        })
                
                if outlier_features:
                    # Sort by absolute z-score (most extreme first)
                    outlier_features.sort(key=lambda x: abs(float(x['Z-Score'])), reverse=True)
                    st.write(f"Found **{len(outlier_features)} outlier features** for this battle:")
                    
                    outlier_df = pd.DataFrame(outlier_features)
                    st.dataframe(outlier_df, width='stretch')
                    
                    # Show explanation
                    st.write("**Legend:**")
                    st.write("- **Z-Score**: How many standard deviations from the mean (+/- indicates above/below)")
                    st.write("- **🔴 Extreme**: >2.0 standard deviations (very unusual)")
                    st.write("- **🟡 Notable**: 1.5-2.0 standard deviations (moderately unusual)")
                    st.write("- **Percentile**: % of battles with lower values")
                    
                else:
                    st.success("✅ This battle has no significantly outlier features - all values are within 1.5 standard deviations of the mean.")
            
            with tab4:
                st.write(f"**All available features ({len(available_features)} total):**")
                st.info("Use the search tab to find specific features more easily, or the outlier tab to see unusual values")
                
                # Show all features in a searchable dataframe with deviation info
                all_feature_data = []
                for feature in available_features:
                    value = battle_features[feature]
                    
                    # Calculate deviation from mean for numeric features
                    deviation_info = ""
                    if isinstance(value, (int, float)):
                        if feature in all_features_df.columns:
                            mean_val = all_features_df[feature].mean()
                            std_val = all_features_df[feature].std()
                            if std_val > 0:
                                z_score = (value - mean_val) / std_val
                                if abs(z_score) > 2.0:
                                    deviation_info = f"🔴 {z_score:+.1f}σ"
                                elif abs(z_score) > 1.5:
                                    deviation_info = f"🟡 {z_score:+.1f}σ"
                                else:
                                    deviation_info = f"🟢 {z_score:+.1f}σ"
                    
                    all_feature_data.append({
                        'Feature': feature,
                        'Value': f"{value:.4f}" if isinstance(value, (int, float)) else str(value),
                        'Deviation': deviation_info
                    })
                
                # Create a dataframe and make it searchable
                all_features_display = pd.DataFrame(all_feature_data)
                st.dataframe(all_features_display, width='stretch', height=400)
        else:
            st.error("Feature data not available for this battle")
    else:
        st.info("Feature data not available - generate predictions to enable feature inspection")

    st.subheader('Basic info')
    
    # Basic battle information
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Battle Details:**")
        st.write({
            'player_1_id': battle.get('p1_id'),
            'player_2_id': battle.get('p2_id'),
            'winner': 'Player 1' if battle.get('p1_won') else 'Player 2',
        })
    
    with col2:
        st.write("**Battle ID:**")
        st.write(battle.get('battle_id', 'Unknown'))
    
    # Team compositions
    st.write("**Team Compositions:**")
    
    team_col1, team_col2 = st.columns(2)
    
    with team_col1:
        st.write("**Player 1 Team:**")
        p1_team = battle.get('p1_team_details', [])
        if p1_team:
            p1_pokemon_names = [pokemon.get('name', 'Unknown') for pokemon in p1_team if pokemon.get('name')]
            if p1_pokemon_names:
                for i, pokemon_name in enumerate(p1_pokemon_names, 1):
                    st.write(f"{i}. {pokemon_name.title()}")
            else:
                st.write("No Pokemon names available")
        else:
            st.write("No team data available")
    
    with team_col2:
        st.write("**Player 2 Team:**")
        p2_team = battle.get('p2_team_details', [])
        if p2_team:
            p2_pokemon_names = [pokemon.get('name', 'Unknown') for pokemon in p2_team if pokemon.get('name')]
            if p2_pokemon_names:
                for i, pokemon_name in enumerate(p2_pokemon_names, 1):
                    st.write(f"{i}. {pokemon_name.title()}")
            else:
                st.write("No Pokemon names available")
        else:
            # If P2 team details aren't available, try to extract from timeline
            st.write("*Team data not available - showing Pokemon from battle:*")
            timeline = battle.get('battle_timeline', [])
            p2_pokemon_seen = set()
            for turn_data in timeline:
                p2_state = turn_data.get('p2_pokemon_state', {})
                if p2_state and p2_state.get('name'):
                    p2_pokemon_seen.add(p2_state.get('name'))
            
            if p2_pokemon_seen:
                for i, pokemon_name in enumerate(sorted(p2_pokemon_seen), 1):
                    st.write(f"{i}. {pokemon_name.title()}")
            else:
                st.write("No Pokemon data available")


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
    
    # --- Data Source Selection ---
    st.sidebar.header("Data Source")
    data_type = st.sidebar.radio(
        "Choose Data Type",
        ('Train Data', 'Test Data'),
        help="Train data has ground truth labels, test data does not"
    )
    
    # Load data based on selection
    data, has_ground_truth = load_data_by_type(data_type)
    if not data:
        st.error(f'No {data_type.lower()} loaded. Check dataset path.')
        return
    
    # Add an index to each battle dictionary for easy lookup
    for i, battle in enumerate(data):
        battle['battle_index'] = i
    
    # Display data info
    if has_ground_truth:
        st.sidebar.success(f"✅ Loaded {len(data)} battles with ground truth")
    else:
        st.sidebar.info(f"📊 Loaded {len(data)} test battles (no ground truth)")
    
    # --- Model Selection ---
    st.sidebar.header("Model & Feature Selection")
    
    # Get available models
    available_models = get_available_files(MODELS_DIR, '.joblib')
    if not available_models:
        st.sidebar.error("No .joblib models found in models/ directory")
        return
    
    selected_model = st.sidebar.selectbox(
        "Choose Model", 
        available_models,
        help="Select the trained model to use for predictions"
    )
    
    # Get available feature CSV files from both reports/ and reports/greedy_features/
    available_feature_csvs = []
    
    # Add CSV files from reports/ directory
    reports_csvs = get_available_files(REPORTS_DIR, '.csv')
    for csv_file in reports_csvs:
        available_feature_csvs.append(f"reports/{csv_file}")
    
    # Add CSV files from reports/greedy_features/ directory
    greedy_features_dir = os.path.join(REPORTS_DIR, 'greedy_features')
    if os.path.isdir(greedy_features_dir):
        greedy_csvs = get_available_files(greedy_features_dir, '.csv')
        for csv_file in greedy_csvs:
            available_feature_csvs.append(f"greedy_features/{csv_file}")
    
    # Create options list with default
    feature_csv_options = ['Use default (feature_importances.csv)'] + available_feature_csvs
    
    selected_feature_option = st.sidebar.selectbox(
        "Choose Feature List",
        feature_csv_options,
        help="Select the feature importance/selection CSV file to use"
    )
    
    # Determine the actual feature CSV path
    if selected_feature_option == 'Use default (feature_importances.csv)':
        feature_csv_path = FEATURES_CSV
    elif selected_feature_option.startswith('greedy_features/'):
        # File is in reports/greedy_features/ subdirectory
        csv_filename = selected_feature_option.replace('greedy_features/', '')
        feature_csv_path = os.path.join(REPORTS_DIR, 'greedy_features', csv_filename)
    elif selected_feature_option.startswith('reports/'):
        # File is in reports/ directory
        csv_filename = selected_feature_option.replace('reports/', '')
        feature_csv_path = os.path.join(REPORTS_DIR, csv_filename)
    else:
        # Fallback: assume it's in reports/
        feature_csv_path = os.path.join(REPORTS_DIR, selected_feature_option)
    
    # Feature count selection
    max_features = st.sidebar.number_input(
        "Max Features to Use", 
        min_value=1, 
        max_value=1000, 
        value=DEFAULT_TOP_K,
        help="Maximum number of top features to use from the selected CSV"
    )
    
    # Load the selected model and features
    model_path = os.path.join(MODELS_DIR, selected_model)
    model = load_model(model_path)
    if model is None:
        return
    
    # Load features based on selection
    if st.sidebar.checkbox("Use all features", help="Use all available features instead of top-k"):
        selected_features = load_top_features_from_file(feature_csv_path, top_k=0)  # 0 means all
    else:
        selected_features = load_top_features_from_file(feature_csv_path, top_k=max_features)
    
    # Display current configuration
    st.sidebar.info(f"**Model:** {selected_model}")
    st.sidebar.info(f"**Features:** {len(selected_features) if selected_features else 'All'} features")
    st.sidebar.info(f"**Feature Source:** {os.path.basename(feature_csv_path)}")
    
    # Generate predictions with selected model and features
    st.sidebar.header("Prediction Generation")
    
    # Initialize session state for predictions and features
    if 'generated_predictions' not in st.session_state:
        st.session_state.generated_predictions = None
    if 'current_config' not in st.session_state:
        st.session_state.current_config = None
    if 'all_features_df' not in st.session_state:
        st.session_state.all_features_df = None
    
    # Track current configuration
    current_config = f"{selected_model}_{os.path.basename(feature_csv_path)}_{len(selected_features) if selected_features else 'all'}"
    
    # Check if we need to regenerate predictions
    config_changed = st.session_state.current_config != current_config
    
    generate_button = st.sidebar.button("Generate Predictions", help="Generate predictions using selected model and features")
    
    if generate_button or config_changed:
        with st.spinner("Generating predictions..."):
            # Generate all features first (this is cached)
            all_features_df = generate_all_features(data)
            st.session_state.all_features_df = all_features_df
            
            # Generate predictions
            st.session_state.generated_predictions = generate_predictions_with_model(
                model, data, selected_features, selected_model, os.path.basename(feature_csv_path), has_ground_truth
            )
            st.session_state.current_config = current_config
            
        if st.session_state.generated_predictions is not None:
            st.sidebar.success(f"Generated predictions for {len(st.session_state.generated_predictions)} battles")
        else:
            st.sidebar.error("Failed to generate predictions")
    
    # Use generated predictions if available, otherwise try cached
    if st.session_state.generated_predictions is not None:
        predictions_df = st.session_state.generated_predictions
        st.sidebar.info("Using generated predictions")
    else:
        # Try to load existing predictions (fallback)
        predictions_df = load_predictions()
        if predictions_df is not None:
            st.sidebar.info("Using cached predictions from file")
        else:
            st.sidebar.warning("Click 'Generate Predictions' to create predictions")
            predictions_df = None
    
    # Add confidence filtering controls
    if predictions_df is not None and 'confidence' in predictions_df.columns:
        st.sidebar.subheader("Confidence Filtering")
        min_confidence = st.sidebar.slider(
            "Minimum Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="Filter battles by prediction confidence"
        )
    else:
        min_confidence = 0.0

    # --- Battle Selection ---
    st.sidebar.header("Battle Selection")
    
    # Default to showing all battles
    battle_indices_to_show = list(range(len(data)))
    
    if predictions_df is not None:
        # Apply confidence filtering first
        filtered_predictions = predictions_df.copy()
        if 'confidence' in predictions_df.columns and min_confidence > 0:
            filtered_predictions = predictions_df[predictions_df['confidence'] >= min_confidence]
            st.sidebar.info(f"Confidence filter: {len(filtered_predictions)}/{len(predictions_df)} battles")
        
        # Get prediction indices from filtered data
        correct_indices, incorrect_indices = get_prediction_indices(filtered_predictions, has_ground_truth)
        
        # Adjust UI based on whether we have ground truth
        if has_ground_truth:
            # Train data - show correct/incorrect filtering
            view_mode = st.sidebar.radio(
                "Filter Battles By Prediction",
                ('All', 'Correct', 'Incorrect'),
                captions=[
                    f"{len(filtered_predictions)} battles",
                    f"{len(correct_indices)} correct",
                    f"{len(incorrect_indices)} incorrect"
                ]
            )

            if view_mode == 'All':
                battle_indices_to_show = filtered_predictions['battle_index'].tolist()
            elif view_mode == 'Correct':
                battle_indices_to_show = correct_indices
            elif view_mode == 'Incorrect':
                battle_indices_to_show = incorrect_indices
        else:
            # Test data - only show all battles (no correct/incorrect)
            st.sidebar.info("Test data: No accuracy filtering available")
            battle_indices_to_show = filtered_predictions['battle_index'].tolist()
    else:
        if has_ground_truth:
            st.sidebar.info("Generate predictions to enable filtering by accuracy")
        else:
            st.sidebar.info("Generate predictions to view model outputs")
    
    if not battle_indices_to_show:
        st.sidebar.warning("No battles in this category.")
        return

    selected_battle_index = st.sidebar.selectbox("Select Battle Index", battle_indices_to_show)

    battle = data[selected_battle_index]
    # --- Main Panel ---
    render_battle(battle, predictions_df, st.session_state.all_features_df, selected_features, has_ground_truth)

if __name__ == '__main__':
    main()
