# Project File Documentation

## features.py
Defines all feature engineering logic for Pokémon battle data.
- Contains type effectiveness chart and helper functions (`type_multiplier`, `average_type_multiplier`).
- Main function: `create_simple_features(data)`
  - Extracts features from raw battle data, including team stats, matchup differentials, move effectiveness, stat boosts, status effects, timeline-based features, and derived ratios.
  - Handles per-turn and per-battle aggregations for use in model training.

**Usage:**
Import and call `create_simple_features(data)` to convert raw battle JSONs into a pandas DataFrame of features.

---

## feature_selection.py
Ranks and selects the most important features for model training.
- Loads training data and engineered features.
- Supports multiple selection methods:
  - RandomForest feature importances
  - Permutation importance
  - Recursive Feature Elimination (RFE)
- Outputs a CSV (`reports/feature_importances.csv`) listing features by importance/ranking.

**Usage:**
Run as a script to generate feature rankings.
Command-line options allow choosing method and number of top features.

---

## train_compare_models.py
Trains and compares multiple machine learning models using cross-validation.
- Loads features and labels from training data.
- Supports training on all features or top-K selected features (via CLI `--top-k`).
- Models: Logistic Regression, Random Forest, LightGBM, XGBoost, Stacking, Voting.
- Implements progress bars for folds and boosting iterations.
- Applies early stopping and regularization for boosting models.
- Saves per-fold metrics, model comparison report, and trained models (`models/`).

**Usage:**
Run as a script to train and compare models.
Outputs best model and metrics for downstream use.

---

## make_submission_top_features.py
Generates competition submission predictions using a trained model and top-K features.
- Loads test data and applies the same feature engineering as training.
- Selects top-K features (from feature selection output).
- Loads a trained model and aligns test features to model expectations.
- Produces a submission CSV for competition.

**Usage:**
Run as a script after training and feature selection.
Specify model and top-K value as needed.

---

For more details or usage examples, see the README or source code comments.