def to_numpy(X):
    return X.values if hasattr(X, 'values') else X
