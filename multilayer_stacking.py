"""
Multi-layer stacking ensemble implementation.
"""
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression


class MultiLayerStacking:
    """
    Multi-layer stacking ensemble.
    layers: list of layers, where each layer is a list of (name, estimator) pairs.
    Each layer is trained on the current feature matrix; their output (probabilities)
    are stacked as features for the next layer. The final_estimator is trained on
    the last-layer outputs.
    """
    def __init__(self, layers, final_estimator=None, random_state=42):
        self.layers = layers
        self.final_estimator = final_estimator if final_estimator is not None else LogisticRegression(random_state=random_state)
        self.random_state = random_state
        self.fitted_layers_ = []
        self.meta_ = None

    def fit(self, X, y):
        current_X = X
        self.fitted_layers_ = []
        for layer in self.layers:
            layer_fitted = []
            layer_outputs = []
            for name, est in layer:
                est_clone = clone(est)
                # Fit on current features
                est_clone.fit(current_X, y)
                layer_fitted.append((name, est_clone))

                # Get probability-like output
                if hasattr(est_clone, 'predict_proba'):
                    out = est_clone.predict_proba(current_X)[:, 1]
                elif hasattr(est_clone, 'decision_function'):
                    d = est_clone.decision_function(current_X)
                    out = (d - d.min()) / (d.max() - d.min() + 1e-10)
                else:
                    out = est_clone.predict(current_X)
                layer_outputs.append(out)

            # Stack outputs as next-layer features
            current_X = np.column_stack(layer_outputs)
            self.fitted_layers_.append(layer_fitted)

        # Train final estimator on last-layer outputs
        self.meta_ = clone(self.final_estimator)
        self.meta_.fit(current_X, y)
        return self

    def predict_proba(self, X):
        current_X = X
        for layer_fitted in self.fitted_layers_:
            layer_outputs = []
            for name, est in layer_fitted:
                if hasattr(est, 'predict_proba'):
                    out = est.predict_proba(current_X)[:, 1]
                elif hasattr(est, 'decision_function'):
                    d = est.decision_function(current_X)
                    out = (d - d.min()) / (d.max() - d.min() + 1e-10)
                else:
                    out = est.predict(current_X)
                layer_outputs.append(out)
            current_X = np.column_stack(layer_outputs)

        # Meta estimator should implement predict_proba
        if hasattr(self.meta_, 'predict_proba'):
            return self.meta_.predict_proba(current_X)
        else:
            # convert binary predictions to probability-like output
            preds = self.meta_.predict(current_X)
            return np.column_stack([1 - preds, preds])

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
