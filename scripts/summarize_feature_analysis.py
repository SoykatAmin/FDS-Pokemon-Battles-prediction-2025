"""
Summarize Feature Analysis Results
Reads all generated reports and creates a comprehensive summary
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

def summarize_results(reports_dir='reports'):
    """Generate comprehensive summary of feature analysis"""
    reports_dir = Path(reports_dir)
    
    print("="*80)
    print("FEATURE ANALYSIS SUMMARY")
    print("="*80)
    
    # 1. Feature Summary Stats
    if (reports_dir / 'feature_summary.csv').exists():
        print("\n" + "="*80)
        print("1. FEATURE STATISTICS")
        print("="*80)
        
        stats = pd.read_csv(reports_dir / 'feature_summary.csv', index_col=0)
        
        # Low variance features
        low_var = stats[stats['variance'] < 0.01].sort_values('variance')
        print(f"\n✗ Low Variance Features ({len(low_var)}): Consider removing")
        if len(low_var) > 0:
            print(low_var[['mean', 'variance', 'std']].head(10))
        
        # High variance features
        high_var = stats.nlargest(20, 'variance')
        print(f"\n✓ Highest Variance Features (Top 20): Most informative")
        print(high_var[['mean', 'variance', 'std']])
        
        # Missing values
        missing = stats[stats['count'] < stats['count'].max()]
        if len(missing) > 0:
            print(f"\n⚠ Features with Missing Values ({len(missing)}):")
            print(missing[['count', 'mean', 'std']])
    
    # 2. Correlation Analysis
    if (reports_dir / 'high_correlations.csv').exists():
        print("\n" + "="*80)
        print("2. HIGHLY CORRELATED FEATURES")
        print("="*80)
        
        high_corr = pd.read_csv(reports_dir / 'high_correlations.csv')
        print(f"\nFound {len(high_corr)} highly correlated pairs (|r| > 0.8)")
        print("\nTop 15 most correlated pairs:")
        print(high_corr.head(15))
        
        print("\n💡 Recommendation: Consider removing one feature from each pair to reduce multicollinearity")
    
    # 3. Model-Based Importances
    if (reports_dir / 'model_feature_importances.csv').exists():
        print("\n" + "="*80)
        print("3. MODEL-BASED FEATURE IMPORTANCE")
        print("="*80)
        
        importances = pd.read_csv(reports_dir / 'model_feature_importances.csv', index_col=0)
        
        print("\nTop 20 Most Important Features (averaged across models):")
        print(importances[['mean', 'std']].head(20))
        
        # Features with low importance
        low_imp = importances[importances['mean'] < 0.001]
        print(f"\n✗ Low Importance Features ({len(low_imp)}): Consider removing")
        if len(low_imp) > 0:
            print(low_imp[['mean', 'std']].head(10))
    
    # 4. Permutation Importance
    perm_files = list(reports_dir.glob('permutation_importance_*.csv'))
    if perm_files:
        print("\n" + "="*80)
        print("4. PERMUTATION IMPORTANCE (Model-Agnostic)")
        print("="*80)
        
        for perm_file in perm_files:
            model_name = perm_file.stem.replace('permutation_importance_', '')
            perm_imp = pd.read_csv(perm_file)
            
            print(f"\n{model_name.upper()} - Top 20 Features:")
            print(perm_imp[['feature', 'importance_mean', 'importance_std']].head(20))
    
    # 5. SHAP Values
    shap_files = list((reports_dir / 'shap').glob('shap_values_*.csv'))
    if shap_files:
        print("\n" + "="*80)
        print("5. SHAP FEATURE IMPORTANCE")
        print("="*80)
        
        for shap_file in shap_files:
            model_name = shap_file.stem.replace('shap_values_', '')
            shap_vals = pd.read_csv(shap_file)
            
            print(f"\n{model_name.upper()} - Top 15 Features by Mean |SHAP|:")
            print(shap_vals[['feature', 'mean_abs_shap']].head(15))
    
    # 6. Feature Clusters
    if (reports_dir / 'feature_clusters.csv').exists():
        print("\n" + "="*80)
        print("6. FEATURE CLUSTERING (Redundancy Analysis)")
        print("="*80)
        
        clusters = pd.read_csv(reports_dir / 'feature_clusters.csv')
        
        # Show cluster sizes
        cluster_sizes = clusters['cluster'].value_counts().sort_index()
        print(f"\nNumber of clusters: {clusters['cluster'].max()}")
        print(f"\nCluster size distribution:")
        print(cluster_sizes.head(20))
        
        # Show largest clusters (potential redundancy)
        largest_clusters = cluster_sizes.nlargest(5)
        print(f"\n💡 Largest clusters (potential redundancy):")
        for cluster_id in largest_clusters.index:
            cluster_features = clusters[clusters['cluster'] == cluster_id]['feature'].tolist()
            print(f"\nCluster {cluster_id} ({len(cluster_features)} features):")
            print(", ".join(cluster_features[:10]))
            if len(cluster_features) > 10:
                print(f"  ... and {len(cluster_features) - 10} more")
    
    # 7. Generated Visualizations
    print("\n" + "="*80)
    print("7. GENERATED VISUALIZATIONS")
    print("="*80)
    
    viz_files = {
        'Correlation Heatmap': reports_dir / 'correlation_heatmap.png',
        'Feature Importance Comparison': reports_dir / 'feature_importance_comparison.png',
        'Feature Clustering Dendrogram': reports_dir / 'feature_clustering_dendrogram.png',
        'PCA Variance': reports_dir / 'embeddings' / 'pca_variance.png',
        'PCA 2D Projection': reports_dir / 'embeddings' / 'pca_2d.png',
        'UMAP 2D Projection': reports_dir / 'embeddings' / 'umap_2d.png',
    }
    
    print("\nGenerated visualizations:")
    for name, path in viz_files.items():
        if path.exists():
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: Not generated")
    
    # SHAP plots
    shap_dir = reports_dir / 'shap'
    if shap_dir.exists():
        shap_plots = list(shap_dir.glob('*.png'))
        if shap_plots:
            print(f"\n  ✓ SHAP visualizations ({len(shap_plots)} files): {shap_dir}")
    
    # PDP plots
    pdp_dir = reports_dir / 'pdp'
    if pdp_dir.exists():
        pdp_plots = list(pdp_dir.glob('*.png'))
        if pdp_plots:
            print(f"  ✓ Partial Dependence Plots ({len(pdp_plots)} files): {pdp_dir}")
    
    # 8. Key Recommendations
    print("\n" + "="*80)
    print("8. KEY RECOMMENDATIONS")
    print("="*80)
    
    recommendations = []
    
    # Check for low variance
    if (reports_dir / 'feature_summary.csv').exists():
        stats = pd.read_csv(reports_dir / 'feature_summary.csv', index_col=0)
        low_var_count = len(stats[stats['variance'] < 0.01])
        if low_var_count > 0:
            recommendations.append(
                f"📊 Remove {low_var_count} low-variance features (variance < 0.01)"
            )
    
    # Check for high correlations
    if (reports_dir / 'high_correlations.csv').exists():
        high_corr = pd.read_csv(reports_dir / 'high_correlations.csv')
        if len(high_corr) > 0:
            recommendations.append(
                f"🔗 Address {len(high_corr)} highly correlated feature pairs (|r| > 0.8)"
            )
    
    # Check for low importance
    if (reports_dir / 'model_feature_importances.csv').exists():
        importances = pd.read_csv(reports_dir / 'model_feature_importances.csv', index_col=0)
        low_imp_count = len(importances[importances['mean'] < 0.001])
        if low_imp_count > 0:
            recommendations.append(
                f"⚖️ Consider removing {low_imp_count} low-importance features (mean < 0.001)"
            )
    
    # Check for large clusters
    if (reports_dir / 'feature_clusters.csv').exists():
        clusters = pd.read_csv(reports_dir / 'feature_clusters.csv')
        large_clusters = clusters['cluster'].value_counts()
        very_large = (large_clusters > 10).sum()
        if very_large > 0:
            recommendations.append(
                f"🎯 Investigate {very_large} large feature clusters (>10 features) for redundancy"
            )
    
    # General recommendations
    recommendations.extend([
        "📈 Review SHAP dependence plots to understand non-linear relationships",
        "🔍 Check partial dependence plots for interaction effects",
        "🎨 Examine PCA/UMAP embeddings for class separability",
        "⚡ Consider feature engineering based on top SHAP features",
        "🧹 Run feature selection (RFE, LASSO) to optimize feature set"
    ])
    
    print("\n" + "\n".join(f"{i+1}. {rec}" for i, rec in enumerate(recommendations)))
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nAll results saved to: {reports_dir.absolute()}")
    print("\nNext Steps:")
    print("  1. Review generated visualizations")
    print("  2. Remove/consolidate redundant features")
    print("  3. Focus feature engineering on top SHAP features")
    print("  4. Run experiments with reduced feature sets")
    print("  5. Monitor model performance with new features")

if __name__ == '__main__':
    summarize_results()
