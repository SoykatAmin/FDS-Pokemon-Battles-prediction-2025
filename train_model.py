from sklearn.linear_model import LogisticRegression

def train_model(X_train, y_train):
    """
    Train a Logistic Regression model.
    """
    print("Training a simple Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=10000)
    model.fit(X_train, y_train)
    print("Model training complete.")
    return model