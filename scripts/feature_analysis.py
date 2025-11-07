"""
Comprehensive Feature Analysis Script
Performs EDA, feature importance, SHAP analysis, PDP, and interaction detection.
"""
import argparse
import warnings
import numpy as np
import pandas as pd

# Force matplotlib to use non-interactive backend (fixes threading issues)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import spearmanr
from scipy.cluster import hierarchy
import joblib

warnings.filterwarnings('ignore')

# Import project modules
import sys
sys.path.append(str(Path(__file__).parent.parent))
from load_data import load_train_data
from features import create_simple_features, add_interaction_features

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class FeatureAnalyzer:
    """Comprehensive feature analysis toolkit"""
    
    def __init__(self, output_dir='reports'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def load_and_prepare_data(self, top_k=None, n_features_expected=None, feature_list=None):
        """Load data and create features
        
        Args:
            top_k: Number of top variance features to select (if None, use all)
            n_features_expected: Expected number of features (auto-detect from model if provided)
            feature_list: Explicit list of feature names OR path to CSV file containing feature names.
                         If provided, this takes precedence over top_k and n_features_expected.
                         CSV should have a 'feature' column or feature names in first column.
        """
        print("Loading data and creating features...")
        train_data = load_train_data('dataset/train.jsonl')
        if train_data is None:
            raise ValueError("Failed to load training data")
        
        X_train_feat = create_simple_features(train_data)
        
        # Always add interaction features
        print(f"Adding interaction features...")
        X_train_feat = add_interaction_features(X_train_feat)
        
        # Determine how many features to use
        feature_cols = [c for c in X_train_feat.columns if c not in ['battle_id', 'player_won']]
        total_features = len(feature_cols)
        
        # Priority 1: Use explicit feature list if provided
        if feature_list is not None:
            # Check if feature_list is a path to a CSV file
            if isinstance(feature_list, str) and feature_list.endswith('.csv'):
                print(f"Loading feature list from: {feature_list}")
                feature_df = pd.read_csv(feature_list)
                
                # Try to find feature column (check common names)
                feature_col = None
                for col_name in ['feature', 'Feature', 'feature_name', 'features']:
                    if col_name in feature_df.columns:
                        feature_col = col_name
                        break
                
                if feature_col is None:
                    # Use first column if no standard name found
                    feature_col = feature_df.columns[0]
                    print(f"No 'feature' column found, using first column: '{feature_col}'")
                
                selected_features = feature_df[feature_col].tolist()
            else:
                # feature_list is already a list of feature names
                selected_features = list(feature_list)
            
            # Validate that selected features exist in the dataset
            available_features = set(feature_cols)
            valid_features = [f for f in selected_features if f in available_features]
            missing_features = [f for f in selected_features if f not in available_features]
            
            if missing_features:
                print(f"Warning: {len(missing_features)} features from list not found in dataset")
                if len(missing_features) <= 10:
                    print(f"Missing features: {missing_features}")
                else:
                    print(f"First 10 missing: {missing_features[:10]}")
            
            print(f"Loaded {len(valid_features)} features from provided list (out of {len(selected_features)} requested)")
            
            # If top_k is also specified, select top-k by variance from the feature list
            print(f"DEBUG: top_k={top_k}, len(valid_features)={len(valid_features)}, top_k is not None={top_k is not None}, top_k < len(valid_features)={top_k < len(valid_features) if top_k is not None else 'N/A'}")
            if top_k is not None and top_k < len(valid_features):
                print(f"Further selecting top {top_k} features by variance from the {len(valid_features)} loaded features")
                variances = X_train_feat[valid_features].var()
                valid_features = variances.nlargest(top_k).index.tolist()
                print(f"Selected {len(valid_features)} features after variance filtering")
            else:
                print(f"Using all {len(valid_features)} features from the list (no variance filtering)")
            
            X_train_feat = X_train_feat[valid_features + ['battle_id', 'player_won']]
            print(f"DataFrame shape after feature selection: {X_train_feat.shape}")
        
        # Priority 2: If n_features_expected is provided, use it
        elif n_features_expected is not None:
            if n_features_expected == total_features:
                print(f"Using all {total_features} features (matches model expectation)")
            elif n_features_expected < total_features:
                print(f"Selecting top {n_features_expected} features by variance (model expects {n_features_expected})")
                variances = X_train_feat[feature_cols].var()
                top_features = variances.nlargest(n_features_expected).index.tolist()
                X_train_feat = X_train_feat[top_features + ['battle_id', 'player_won']]
            else:
                print(f"Warning: Model expects {n_features_expected} features but only {total_features} available")
        
        # Priority 3: Use top_k if specified
        elif top_k is not None and top_k < total_features:
            print(f"Selecting top {top_k} features by variance")
            variances = X_train_feat[feature_cols].var()
            top_features = variances.nlargest(top_k).index.tolist()
            X_train_feat = X_train_feat[top_features + ['battle_id', 'player_won']]
        
        # Priority 4: Use all features
        else:
            print(f"Using all {total_features} features")
        
        y_train = X_train_feat['player_won']
        X_train_feat = X_train_feat.drop(columns=['battle_id', 'player_won'], errors='ignore')
        
        print(f"Dataset shape: {X_train_feat.shape}")
        print(f"Number of features: {X_train_feat.shape[1]}")
        print(f"Class balance: {y_train.value_counts().to_dict()}")
        
        self.X = X_train_feat
        self.y = y_train
        self.feature_names = X_train_feat.columns.tolist()
        
        return X_train_feat, y_train
    
    def basic_eda(self):
        """Perform basic exploratory data analysis"""
        print("\n=== Basic EDA ===")
        
        # Missing values
        missing = self.X.isnull().sum()
        missing_pct = (missing / len(self.X)) * 100
        missing_df = pd.DataFrame({
            'feature': self.X.columns,
            'missing_count': missing.values,
            'missing_pct': missing_pct.values
        }).sort_values('missing_pct', ascending=False)
        
        print(f"\nFeatures with missing values: {(missing > 0).sum()}")
        if (missing > 0).sum() > 0:
            print(missing_df[missing_df['missing_pct'] > 0].head(10))
        
        # Feature statistics
        stats = self.X.describe().T
        stats['variance'] = self.X.var()
        stats['zeros_pct'] = (self.X == 0).sum() / len(self.X) * 100
        stats['unique_values'] = self.X.nunique()
        
        # Save summary
        stats.to_csv(self.output_dir / 'feature_summary.csv')
        print(f"\nSaved feature summary to {self.output_dir / 'feature_summary.csv'}")
        
        # Low variance features
        low_var = stats[stats['variance'] < 0.01].sort_values('variance')
        if len(low_var) > 0:
            print(f"\nLow variance features ({len(low_var)}):")
            print(low_var[['mean', 'variance']].head(10))
        
        return stats
    
    def correlation_analysis(self):
        """Analyze feature correlations"""
        print("\n=== Correlation Analysis ===")
        
        # Compute correlation matrix
        corr = self.X.corr()
        
        # Save full correlation matrix
        corr.to_csv(self.output_dir / 'feature_correlation.csv')
        print(f"Saved correlation matrix to {self.output_dir / 'feature_correlation.csv'}")
        
        # Find highly correlated pairs
        corr_pairs = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                if abs(corr.iloc[i, j]) > 0.8:
                    corr_pairs.append({
                        'feature1': corr.columns[i],
                        'feature2': corr.columns[j],
                        'correlation': corr.iloc[i, j]
                    })
        
        if corr_pairs:
            corr_df = pd.DataFrame(corr_pairs).sort_values('correlation', 
                                                          key=abs, 
                                                          ascending=False)
            print(f"\nHighly correlated pairs (|r| > 0.8): {len(corr_df)}")
            print(corr_df.head(20))
            corr_df.to_csv(self.output_dir / 'high_correlations.csv', index=False)
        else:
            print("\nNo highly correlated pairs found (|r| > 0.8)")
        
        # Plot correlation heatmap for top features
        if len(self.feature_names) > 50:
            # Use top 50 most variable features
            top_features = self.X.var().nlargest(50).index
            corr_subset = self.X[top_features].corr()
        else:
            corr_subset = corr
        
        plt.figure(figsize=(16, 14))
        sns.heatmap(corr_subset, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   vmin=-1, vmax=1)
        plt.title('Feature Correlation Heatmap (Top 50 by Variance)', fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation heatmap to {self.output_dir / 'correlation_heatmap.png'}")
        
        return corr
    
    def model_based_importance(self, model_paths=None):
        """Extract feature importance from trained models"""
        print("\n=== Model-Based Feature Importance ===")
        
        if model_paths is None:
            model_paths = {
                'lgb': 'models/lgb.joblib',
                'xgb': 'models/xgb.joblib',
                'catboost': 'models/catboost.joblib',
                'rf': 'models/rf.joblib'
            }
        
        importances = {}

       
        for name, path in model_paths.items():
            try:
                model = joblib.load(path)

                # Extract classifier from pipeline if present
                if hasattr(model, 'named_steps'):
                    clf = model.named_steps['clf']
                else:
                    clf = model
                
                if hasattr(clf, 'feature_importances_'):
                    importances[name] = clf.feature_importances_
                    print(f"Loaded {name} importances")
                else:
                    print(f"✗ {name} has no feature_importances_ attribute")

            except FileNotFoundError:
                print(f"✗ Model not found: {path}")
            except Exception as e:
                print(f"✗ Error loading {name}: {e}")
        
        if not importances:
            print("No model importances available")
            return None
        
        # Create importance dataframe
        imp_df = pd.DataFrame(importances, index=self.feature_names)
        imp_df['mean'] = imp_df.mean(axis=1)
        imp_df['std'] = imp_df.std(axis=1)
        imp_df = imp_df.sort_values('mean', ascending=False)
        
        # Save
        imp_df.to_csv(self.output_dir / 'model_feature_importances.csv')
        print(f"\nSaved importances to {self.output_dir / 'model_feature_importances.csv'}")
        
        # Print top features
        print("\nTop 20 features by mean importance:")
        print(imp_df[['mean', 'std']].head(20))
        
        # Plot top 30
        plt.figure(figsize=(10, 12))
        top_30 = imp_df.head(30)
        
        # Plot each model's importance
        x = np.arange(len(top_30))
        width = 0.8 / len(importances)
        
        for i, model_name in enumerate(importances.keys()):
            plt.barh(x + i * width, top_30[model_name], width, 
                    label=model_name.upper(), alpha=0.8)
        
        plt.yticks(x + width * (len(importances) - 1) / 2, top_30.index)
        plt.xlabel('Feature Importance')
        plt.title('Top 30 Features by Model Importance')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance_comparison.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved plot to {self.output_dir / 'feature_importance_comparison.png'}")
        
        return imp_df
    
    def permutation_importance_analysis(self, model_path='models/lgb.joblib', n_repeats=10):
        """Compute permutation importance"""
        print("\n=== Permutation Importance ===")
        
        try:
            model = joblib.load(model_path)
            print(f"Loaded model from {model_path}")
        except FileNotFoundError:
            print(f"Model not found: {model_path}")
            return None
        
        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"Computing permutation importance (n_repeats={n_repeats})...")
        result = permutation_importance(
            model, X_val, y_val, 
            n_repeats=n_repeats, 
            random_state=42, 
            n_jobs=-1
        )
        
        # Create dataframe
        perm_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance_mean': result.importances_mean,
            'importance_std': result.importances_std
        }).sort_values('importance_mean', ascending=False)
        
        # Save
        model_name = Path(model_path).stem
        perm_df.to_csv(self.output_dir / f'permutation_importance_{model_name}.csv', 
                      index=False)
        print(f"Saved to {self.output_dir / f'permutation_importance_{model_name}.csv'}")
        
        # Print top features
        print("\nTop 20 features by permutation importance:")
        print(perm_df.head(20))
        
        # Plot top 30
        plt.figure(figsize=(10, 12))
        top_30 = perm_df.head(30)
        plt.barh(range(len(top_30)), top_30['importance_mean'], 
                xerr=top_30['importance_std'], alpha=0.8, color='steelblue')
        plt.yticks(range(len(top_30)), top_30['feature'])
        plt.xlabel('Permutation Importance')
        plt.title(f'Top 30 Features - Permutation Importance ({model_name.upper()})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(self.output_dir / f'permutation_importance_{model_name}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved plot to {self.output_dir / f'permutation_importance_{model_name}.png'}")
        
        return perm_df
    
    def shap_analysis(self, model_path='models/lgb.joblib', max_samples=1000):
        """Perform SHAP analysis"""
        print("\n=== SHAP Analysis ===")
        
        try:
            import shap
        except ImportError:
            print("SHAP not installed. Install with: pip install shap")
            return None
        
        try:
            model = joblib.load(model_path)
            print(f"Loaded model from {model_path}")
            
            # Extract classifier from pipeline
            if hasattr(model, 'named_steps'):
                clf = model.named_steps['clf']
                # Need to preprocess data
                preprocessor = model.named_steps['pre']
                X_processed = preprocessor.transform(self.X)
                X_sample = X_processed[:max_samples]
            else:
                clf = model
                X_sample = self.X.iloc[:max_samples].values
            
            print(f"Computing SHAP values for {max_samples} samples...")
            
            # Create explainer
            if hasattr(clf, 'predict_proba'):
                explainer = shap.TreeExplainer(clf)
            else:
                explainer = shap.Explainer(clf)
            
            shap_values = explainer.shap_values(X_sample)
            
            # For binary classification, get positive class
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            model_name = Path(model_path).stem
            
            # Summary plot
            plt.figure(figsize=(12, 10))
            shap.summary_plot(shap_values, X_sample, 
                            feature_names=self.feature_names,
                            max_display=30, show=False)
            plt.tight_layout()
            plt.savefig(self.output_dir / 'shap' / f'shap_summary_{model_name}.png', 
                       dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved SHAP summary to {self.output_dir / 'shap' / f'shap_summary_{model_name}.png'}")
            
            # Bar plot
            plt.figure(figsize=(10, 12))
            shap.summary_plot(shap_values, X_sample, 
                            feature_names=self.feature_names,
                            plot_type='bar', max_display=30, show=False)
            plt.tight_layout()
            plt.savefig(self.output_dir / 'shap' / f'shap_bar_{model_name}.png', 
                       dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved SHAP bar plot to {self.output_dir / 'shap' / f'shap_bar_{model_name}.png'}")
            
            # Get top features by mean abs SHAP
            mean_shap = np.abs(shap_values).mean(axis=0)
            shap_df = pd.DataFrame({
                'feature': self.feature_names,
                'mean_abs_shap': mean_shap
            }).sort_values('mean_abs_shap', ascending=False)
            
            shap_df.to_csv(self.output_dir / 'shap' / f'shap_values_{model_name}.csv', 
                          index=False)
            print(f"Saved SHAP values to {self.output_dir / 'shap' / f'shap_values_{model_name}.csv'}")
            
            print("\nTop 15 features by mean |SHAP|:")
            print(shap_df.head(15))
            
            # Dependence plots for top 5 features
            top_features = shap_df.head(5)['feature'].tolist()
            for feat in top_features:
                feat_idx = self.feature_names.index(feat)
                plt.figure(figsize=(10, 6))
                shap.dependence_plot(feat_idx, shap_values, X_sample, 
                                    feature_names=self.feature_names,
                                    show=False)
                plt.tight_layout()
                safe_name = feat.replace('/', '_').replace(' ', '_')
                plt.savefig(self.output_dir / 'shap' / f'shap_dependence_{safe_name}_{model_name}.png', 
                           dpi=150, bbox_inches='tight')
                plt.close()
            
            print(f"Saved dependence plots for top 5 features to {self.output_dir / 'shap'}/")
            
            return shap_df
            
        except Exception as e:
            print(f"Error in SHAP analysis: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def partial_dependence_plots(self, model_path='models/lgb.joblib', top_n=10):
        """Create partial dependence plots"""
        print("\n=== Partial Dependence Plots ===")
        
        try:
            model = joblib.load(model_path)
            print(f"Loaded model from {model_path}")
        except FileNotFoundError:
            print(f"Model not found: {model_path}")
            return None
        
        # Get top features from model importance
        if hasattr(model, 'named_steps'):
            clf = model.named_steps['clf']
        else:
            clf = model
        
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
            top_indices = np.argsort(importances)[-top_n:][::-1]
            top_features = [self.feature_names[i] for i in top_indices]
        else:
            # Use first N features
            top_features = self.feature_names[:top_n]
            top_indices = list(range(top_n))
        
        print(f"Creating PDP for top {top_n} features...")
        model_name = Path(model_path).stem
        
        # Create PDPs
        fig, axes = plt.subplots(5, 2, figsize=(14, 16))
        axes = axes.ravel()
        
        display = PartialDependenceDisplay.from_estimator(
            model, self.X, top_indices[:10],
            feature_names=self.feature_names,
            ax=axes, n_jobs=-1, grid_resolution=50
        )
        
        plt.suptitle(f'Partial Dependence Plots - Top 10 Features ({model_name.upper()})', 
                    fontsize=14, y=1.0)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'pdp' / f'pdp_top10_{model_name}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved PDPs to {self.output_dir / 'pdp' / f'pdp_top10_{model_name}.png'}")
        
        return top_features
    
    def hierarchical_clustering_features(self, threshold=0.8):
        """Cluster features by correlation"""
        print("\n=== Hierarchical Feature Clustering ===")
        
        # Compute correlation matrix
        corr = self.X.corr()
        
        # Handle NaN/inf values (from constant or zero-variance features)
        corr = corr.fillna(0)
        corr = np.clip(corr, -1, 1)  # Ensure valid correlation range
        
        # Convert to distance matrix
        corr_dist = 1 - np.abs(corr)
        
        # Replace any remaining NaN/inf with max distance
        corr_dist = np.nan_to_num(corr_dist, nan=1.0, posinf=1.0, neginf=1.0)
        
        # Perform clustering
        linkage = hierarchy.linkage(corr_dist, method='ward')
        
        # Plot dendrogram
        plt.figure(figsize=(20, 10))
        dendro = hierarchy.dendrogram(linkage, labels=self.feature_names, 
                                     leaf_rotation=90, leaf_font_size=8)
        plt.axhline(y=threshold, color='r', linestyle='--', 
                   label=f'Threshold = {threshold}')
        plt.title('Hierarchical Clustering of Features (by correlation)')
        plt.xlabel('Feature')
        plt.ylabel('Distance')
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_clustering_dendrogram.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved dendrogram to {self.output_dir / 'feature_clustering_dendrogram.png'}")
        
        # Get clusters
        clusters = hierarchy.fcluster(linkage, threshold, criterion='distance')
        
        cluster_df = pd.DataFrame({
            'feature': self.feature_names,
            'cluster': clusters
        }).sort_values('cluster')
        
        cluster_df.to_csv(self.output_dir / 'feature_clusters.csv', index=False)
        print(f"Saved clusters to {self.output_dir / 'feature_clusters.csv'}")
        
        print(f"\nNumber of clusters: {clusters.max()}")
        print(f"Cluster sizes:")
        print(cluster_df['cluster'].value_counts().sort_index())
        
        return cluster_df
    
    def dimensionality_reduction(self, n_components=2):
        """PCA and visualization"""
        print("\n=== Dimensionality Reduction ===")
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X)
        
        # PCA
        pca = PCA(n_components=min(50, self.X.shape[1]))
        X_pca = pca.fit_transform(X_scaled)
        
        # Explained variance
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(cum_var) + 1), cum_var, 'bo-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('PCA Explained Variance')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / 'embeddings' / 'pca_variance.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved PCA variance plot to {self.output_dir / 'embeddings' / 'pca_variance.png'}")
        
        n_95 = np.argmax(cum_var >= 0.95) + 1
        print(f"\nComponents for 95% variance: {n_95}")
        
        # 2D visualization
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=self.y, 
                            cmap='coolwarm', alpha=0.6, s=10)
        plt.colorbar(scatter, label='Target')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('PCA 2D Projection')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'embeddings' / 'pca_2d.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved PCA 2D plot to {self.output_dir / 'embeddings' / 'pca_2d.png'}")
        
        # Try UMAP if available
        try:
            from umap import UMAP
            print("\nComputing UMAP embedding...")
            umap = UMAP(n_components=2, random_state=42, n_jobs=-1)
            X_umap = umap.fit_transform(X_scaled)
            
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(X_umap[:, 0], X_umap[:, 1], c=self.y, 
                                cmap='coolwarm', alpha=0.6, s=10)
            plt.colorbar(scatter, label='Target')
            plt.xlabel('UMAP 1')
            plt.ylabel('UMAP 2')
            plt.title('UMAP 2D Projection')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'embeddings' / 'umap_2d.png', 
                       dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved UMAP plot to {self.output_dir / 'embeddings' / 'umap_2d.png'}")
        except ImportError:
            print("UMAP not installed. Skipping UMAP visualization.")
        
        return pca, X_pca


def main():
    parser = argparse.ArgumentParser(description='Feature Analysis')
    parser.add_argument('--top-k', type=int, default=None,
                       help='Number of top features to use. If used with --feature-list, selects top-k by variance from the loaded features.')
    parser.add_argument('--feature-list', type=str, default=None,
                       help='Path to CSV file with feature names OR comma-separated feature names. Can be combined with --top-k to further filter.')
    parser.add_argument('--model', type=str, default='models/lgb.joblib',
                       help='Model path for analysis')
    parser.add_argument('--skip-shap', action='store_true',
                       help='Skip SHAP analysis (can be slow)')
    parser.add_argument('--skip-pdp', action='store_true',
                       help='Skip PDP analysis')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Max samples for SHAP')
    
    args = parser.parse_args()
    
    print("="*60)
    print("FEATURE ANALYSIS PIPELINE")
    print("="*60)
    
    analyzer = FeatureAnalyzer(output_dir='reports')
    
    # Parse feature list if provided
    feature_list = None
    if args.feature_list:
        if args.feature_list.endswith('.csv'):
            # Path to CSV file
            feature_list = args.feature_list
            print(f"Will use feature list from: {feature_list}")
        else:
            # Comma-separated feature names
            feature_list = [f.strip() for f in args.feature_list.split(',')]
            print(f"Will use {len(feature_list)} features from command line")
    
    # Detect expected features from model if provided
    n_features_expected = None
    if args.model and Path(args.model).exists() and not feature_list:
        try:
            import joblib
            model = joblib.load(args.model)
            
            # Try to get n_features from model
            if hasattr(model, 'n_features_in_'):
                n_features_expected = model.n_features_in_
            elif hasattr(model, 'named_steps'):
                # Pipeline - check first transformer
                first_step = list(model.named_steps.values())[0]
                if hasattr(first_step, 'n_features_in_'):
                    n_features_expected = first_step.n_features_in_
            
            if n_features_expected:
                print(f"Detected model expects {n_features_expected} features")
        except Exception as e:
            print(f"Could not detect model features: {e}")
    
    # Load data with correct number of features
    if feature_list:
        analyzer.load_and_prepare_data(feature_list=feature_list, top_k=args.top_k)
    elif n_features_expected:
        analyzer.load_and_prepare_data(n_features_expected=n_features_expected)
    else:
        analyzer.load_and_prepare_data(top_k=args.top_k)
    
    # Run analyses
    analyzer.basic_eda()
    analyzer.correlation_analysis()
    analyzer.model_based_importance()
    analyzer.permutation_importance_analysis(model_path=args.model)
    
    if not args.skip_shap:
        analyzer.shap_analysis(model_path=args.model, max_samples=args.max_samples)
    
    if not args.skip_pdp:
        analyzer.partial_dependence_plots(model_path=args.model)
    
    analyzer.hierarchical_clustering_features()
    analyzer.dimensionality_reduction()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: reports/")
    print("\nGenerated files:")
    print("  - feature_summary.csv")
    print("  - feature_correlation.csv")
    print("  - model_feature_importances.csv")
    print("  - permutation_importance_*.csv")
    print("  - shap/* (if not skipped)")
    print("  - pdp/* (if not skipped)")
    print("  - embeddings/*")
    print("  - feature_clusters.csv")


if __name__ == '__main__':
    main()
