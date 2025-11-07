import argparse
import joblib
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import argparse
import joblib

def train_model(X_train, y_train, feature_names, save_features=False, model_type='logreg'):
    """
    Train a model.
    """
    if model_type == 'logreg':
        print("Training Logistic Regression with tuned hyperparameters...")
        model = LogisticRegression(random_state=42, max_iter=10000, solver='saga', penalty='l1', C=0.11242100350620862)
    elif model_type == 'lgb':
        print("Training LightGBM with tuned hyperparameters...")
        model = lgb.LGBMClassifier(random_state=42, n_estimators=500, learning_rate=0.05, num_leaves=31) # Example params
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.fit(X_train, y_train)
    print("Model training complete.")

    if save_features:
        features_path = f"models/{model_type}_features.joblib"
        joblib.dump(feature_names, features_path)
        print(f"Saved feature list to {features_path}")

    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a model.')
    parser.add_argument('--model-type', type=str, default='logreg', choices=['logreg', 'lgb'], help='Type of model to train.')
    parser.add_argument('--save-features', action='store_true', help='Save the list of features used for training.')
    args = parser.parse_args()

    # This is a simplified training script. 
    # In a real scenario, you would load data and features here.
    # For demonstration, we'll assume X_train, y_train and feature_names are available.
    
    # Example Data (replace with actual data loading)
    from sklearn.datasets import make_classification
    from load_data import load_train_data
    from features import create_simple_features, add_interaction_features
    
    print("Loading training data...")
    train_data = load_train_data('dataset/train.jsonl')
    print("Generating features...")
    df = create_simple_features(train_data)
    df = add_interaction_features(df)
    
    y = df['player_won'].values
    feature_names = [col for col in df.columns if col not in ['battle_id', 'player_won']]
    X = df[feature_names].values

    from sklearn.model_selection import train_test_split
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    model = train_model(X_train, y_train, feature_names, args.save_features, args.model_type)
    
    # Save the model
    model_path = f"models/{args.model_type}.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")