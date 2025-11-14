"""
Model Training module.

Handles the final training on the full dataset and saving models.
"""

import os
import joblib
from sklearn.base import clone
from config import MODEL_DIR

def train_and_save_models(models, X, y, features, df_report):
    """
    Trains all models on the full dataset and saves them.
    Also saves the best model and its feature list separately.
    
    Args:
        models (dict): Dictionary of model pipelines to train.
        X (pd.DataFrame): Full feature matrix.
        y (np.ndarray): Full target vector.
        features (list): List of feature names used.
        df_report (pd.DataFrame): The CV results report to identify the best model.
    """
    trained_models = {}

    print(f"\nTraining {len(models)} models on full dataset and saving...")
    for name, mdl in models.items():
        print(f"Training {name} on full dataset...")
        mdl_clone = clone(mdl)
        
        # Note: We don't use early stopping for the final model
        # It's trained for the full duration
        try:
            mdl_clone.fit(X, y)
            trained_models[name] = mdl_clone
            
            # Save each model
            model_path = os.path.join(MODEL_DIR, f'{name}.joblib')
            print(f"Saving {name} to {model_path}...")
            joblib.dump(mdl_clone, model_path)
            print(f'✓ {name} saved successfully!')
        except Exception as e:
            print(f"ERROR: Failed to train or save {name}: {e}")

    # Identify and save the best model separately
    if df_report.empty:
        print("Warning: Report dataframe is empty, cannot identify best model.")
        return

    try:
        best_name = df_report.iloc[0]['model']
        best_auc = df_report.iloc[0]['roc_auc_mean']
    except Exception as e:
        print(f"Error identifying best model from report: {e}")
        return
    
    if best_name not in trained_models:
        print(f"Warning: Best model '{best_name}' failed training. Cannot save as best.")
        return

    print(f"\n✓ Best model from CV: {best_name} (AUC: {best_auc:.4f})")
    best_model_path = os.path.join(MODEL_DIR, f'{best_name}_best.joblib')
    best_features_path = os.path.join(MODEL_DIR, f'{best_name}_best_features.joblib')

    print(f"Saving best model to {best_model_path}...")
    joblib.dump(trained_models[best_name], best_model_path)
    
    print(f"Saving feature list for best model to {best_features_path}...")
    joblib.dump(features, best_features_path) 
    
    print('✓ Best model and feature list saved successfully!')