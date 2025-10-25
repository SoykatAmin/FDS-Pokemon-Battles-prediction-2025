from sklearn.linear_model import LogisticRegression

def train_model(X_train, y_train):
    """
    Train a Logistic Regression model with TUNED hyperparameters.
    Best CV score: 0.8979 (from RandomizedSearchCV)
    """
    print("Training Logistic Regression with tuned hyperparameters...")
    # TUNED (improved): solver='saga', penalty='l1', C=0.11242100350620862 (CV ROC-AUC: 0.899416)
    model = LogisticRegression(random_state=42, max_iter=10000, solver='saga', penalty='l1', C=0.11242100350620862)
    model.fit(X_train, y_train)
    print("Model training complete.")
    return model