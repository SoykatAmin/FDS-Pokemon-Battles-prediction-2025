"""
Intelligent Feature Reduction Script
Removes redundant features while preserving predictive power
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import json

class FeatureReducer:
    """Intelligently reduce feature set based on analysis results"""
    
    def __init__(self, reports_dir='reports'):
        self.reports_dir = Path(reports_dir)
        self.features_to_keep = set()
        self.features_to_remove = set()
        self.removal_reasons = {}
        
    def load_analysis_results(self):
        """Load feature analysis results"""
        print("Loading feature analysis results...")
        
        # Load correlation data
        self.high_corr = pd.read_csv(self.reports_dir / 'high_correlations.csv')
        print(f"  ✓ Loaded {len(self.high_corr)} highly correlated pairs")
        
        # Load feature importances
        self.importances = pd.read_csv(self.reports_dir / 'model_feature_importances.csv', index_col=0)
        print(f"  ✓ Loaded importances for {len(self.importances)} features")
        
        # Load SHAP values if available
        shap_files = list((self.reports_dir / 'shap').glob('shap_values_*.csv'))
        if shap_files:
            self.shap_values = pd.read_csv(shap_files[0])
            print(f"  ✓ Loaded SHAP values for {len(self.shap_values)} features")
        else:
            self.shap_values = None
            print("  ⚠ No SHAP values found")
        
        # Load clusters
        self.clusters = pd.read_csv(self.reports_dir / 'feature_clusters.csv')
        print(f"  ✓ Loaded {self.clusters['cluster'].nunique()} feature clusters")
        
    def remove_zero_importance_features(self):
        """Remove features with zero importance across all models"""
        print("\n" + "="*80)
        print("1. Removing Zero-Importance Features")
        print("="*80)
        
        zero_imp = self.importances[self.importances['mean'] == 0].index.tolist()
        
        for feat in zero_imp:
            self.features_to_remove.add(feat)
            self.removal_reasons[feat] = "Zero importance across all models"
        
        print(f"Removing {len(zero_imp)} zero-importance features:")
        for feat in zero_imp:
            print(f"  ✗ {feat}")
    
    def remove_low_variance_features(self, threshold=0.001):
        """Remove extremely low variance features"""
        print("\n" + "="*80)
        print("2. Removing Low-Variance Features")
        print("="*80)
        
        stats = pd.read_csv(self.reports_dir / 'feature_summary.csv', index_col=0)
        low_var = stats[stats['variance'] < threshold].index.tolist()
        
        # Only remove if not already important
        for feat in low_var:
            if feat in self.importances.index:
                if self.importances.loc[feat, 'mean'] < 0.01:
                    self.features_to_remove.add(feat)
                    self.removal_reasons[feat] = f"Very low variance ({stats.loc[feat, 'variance']:.6f})"
        
        removed = [f for f in low_var if f in self.features_to_remove]
        print(f"Removing {len(removed)} low-variance features")
    
    def resolve_correlated_pairs(self, strategy='keep_important'):
        """
        Resolve highly correlated feature pairs
        Strategy: keep_important (default) - keep the one with higher importance
        """
        print("\n" + "="*80)
        print("3. Resolving Highly Correlated Pairs")
        print("="*80)
        
        # Group correlations to avoid removing both features in a pair
        processed_pairs = set()
        removed_count = 0
        
        for _, row in self.high_corr.iterrows():
            feat1, feat2 = row['feature1'], row['feature2']
            
            # Skip if already processed
            pair = tuple(sorted([feat1, feat2]))
            if pair in processed_pairs:
                continue
            processed_pairs.add(pair)
            
            # Skip if either already removed
            if feat1 in self.features_to_remove or feat2 in self.features_to_remove:
                continue
            
            # Decide which to keep based on importance
            if strategy == 'keep_important':
                imp1 = self.importances.loc[feat1, 'mean'] if feat1 in self.importances.index else 0
                imp2 = self.importances.loc[feat2, 'mean'] if feat2 in self.importances.index else 0
                
                if imp1 >= imp2:
                    to_remove = feat2
                    to_keep = feat1
                else:
                    to_remove = feat1
                    to_keep = feat2
                
                self.features_to_remove.add(to_remove)
                self.removal_reasons[to_remove] = f"Highly correlated with {to_keep} (r={row['correlation']:.3f}), lower importance"
                removed_count += 1
        
        print(f"Removed {removed_count} features from {len(self.high_corr)} correlated pairs")
        print(f"Kept the more important feature from each pair")
    
    def remove_redundant_cumulative_features(self):
        """
        Remove redundant cumulative turn features (e.g., keep only _total, remove _up_to_X)
        """
        print("\n" + "="*80)
        print("4. Removing Redundant Cumulative Features")
        print("="*80)
        
        # Patterns to detect cumulative features
        patterns = [
            '_up_to_',
        ]
        
        all_features = set(self.importances.index)
        removed_count = 0
        
        for pattern in patterns:
            # Find all features matching pattern
            matching = [f for f in all_features if pattern in f and f not in self.features_to_remove]
            
            # Group by base name (before _up_to_)
            groups = {}
            for feat in matching:
                base = feat.split(pattern)[0]
                if base not in groups:
                    groups[base] = []
                groups[base].append(feat)
            
            # For each group, keep only the most important or the _total version
            for base, feats in groups.items():
                if len(feats) <= 1:
                    continue
                
                # Check if there's a _total version
                total_feat = f"{base}_total"
                
                if total_feat in all_features and total_feat not in self.features_to_remove:
                    # Keep _total, remove all _up_to_X
                    for feat in feats:
                        self.features_to_remove.add(feat)
                        self.removal_reasons[feat] = f"Redundant cumulative feature, {total_feat} kept"
                        removed_count += 1
                else:
                    # No _total version, keep the most important one
                    importances_dict = {f: self.importances.loc[f, 'mean'] if f in self.importances.index else 0 
                                       for f in feats}
                    best_feat = max(importances_dict, key=importances_dict.get)
                    
                    for feat in feats:
                        if feat != best_feat:
                            self.features_to_remove.add(feat)
                            self.removal_reasons[feat] = f"Redundant cumulative feature, {best_feat} kept"
                            removed_count += 1
        
        print(f"Removed {removed_count} redundant cumulative features")
    
    def remove_cluster_redundancy(self, max_per_cluster=3):
        """
        Within large clusters, keep only the most important features
        """
        print("\n" + "="*80)
        print("5. Reducing Large Feature Clusters")
        print("="*80)
        
        # Get cluster sizes
        cluster_sizes = self.clusters['cluster'].value_counts()
        large_clusters = cluster_sizes[cluster_sizes > max_per_cluster].index
        
        removed_count = 0
        for cluster_id in large_clusters:
            cluster_features = self.clusters[self.clusters['cluster'] == cluster_id]['feature'].tolist()
            
            # Filter out already removed features
            cluster_features = [f for f in cluster_features if f not in self.features_to_remove]
            
            if len(cluster_features) <= max_per_cluster:
                continue
            
            # Rank by importance
            importances_dict = {f: self.importances.loc[f, 'mean'] if f in self.importances.index else 0 
                               for f in cluster_features}
            
            # Keep top N, remove rest
            sorted_feats = sorted(importances_dict.items(), key=lambda x: x[1], reverse=True)
            to_keep = [f for f, _ in sorted_feats[:max_per_cluster]]
            to_remove_from_cluster = [f for f, _ in sorted_feats[max_per_cluster:]]
            
            for feat in to_remove_from_cluster:
                self.features_to_remove.add(feat)
                self.removal_reasons[feat] = f"Redundant in cluster {cluster_id}, keeping top {max_per_cluster}"
                removed_count += 1
        
        print(f"Removed {removed_count} features from {len(large_clusters)} large clusters")
    
    def generate_feature_list(self):
        """Generate final list of features to keep"""
        print("\n" + "="*80)
        print("GENERATING FINAL FEATURE LIST")
        print("="*80)
        
        all_features = set(self.importances.index)
        self.features_to_keep = all_features - self.features_to_remove
        
        print(f"\n📊 Feature Reduction Summary:")
        print(f"  • Original features: {len(all_features)}")
        print(f"  • Features removed: {len(self.features_to_remove)}")
        print(f"  • Features kept: {len(self.features_to_keep)}")
        print(f"  • Reduction: {len(self.features_to_remove) / len(all_features) * 100:.1f}%")
        
        return sorted(self.features_to_keep)
    
    def save_results(self, output_file='reports/reduced_features.json'):
        """Save reduction results"""
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        results = {
            'features_to_keep': sorted(self.features_to_keep),
            'features_removed': sorted(self.features_to_remove),
            'removal_reasons': self.removal_reasons,
            'statistics': {
                'original_count': len(self.importances.index),
                'removed_count': len(self.features_to_remove),
                'kept_count': len(self.features_to_keep),
                'reduction_percentage': len(self.features_to_remove) / len(self.importances.index) * 100
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Saved results to: {output_file}")
        
        # Also save a simple list for easy use
        features_list_file = output_file.parent / 'reduced_features_list.txt'
        with open(features_list_file, 'w') as f:
            f.write('\n'.join(sorted(self.features_to_keep)))
        
        print(f"✓ Saved feature list to: {features_list_file}")
        
        # Save removal report
        removal_report = output_file.parent / 'feature_removal_report.csv'
        removal_df = pd.DataFrame([
            {'feature': feat, 'reason': reason}
            for feat, reason in self.removal_reasons.items()
        ])
        removal_df.to_csv(removal_report, index=False)
        print(f"✓ Saved removal report to: {removal_report}")
    
    def show_top_kept_features(self, n=20):
        """Show top N features that were kept"""
        print("\n" + "="*80)
        print(f"TOP {n} FEATURES KEPT (by importance)")
        print("="*80)
        
        kept_importances = self.importances.loc[list(self.features_to_keep)]
        top_features = kept_importances.nlargest(n, 'mean')
        
        print("\n{:<45} {:>15} {:>15}".format("Feature", "Mean Importance", "Std"))
        print("-" * 80)
        for feat, row in top_features.iterrows():
            print("{:<45} {:>15.2f} {:>15.2f}".format(feat, row['mean'], row['std']))


def main():
    parser = argparse.ArgumentParser(description='Reduce feature set intelligently')
    parser.add_argument('--strategy', type=str, default='aggressive',
                       choices=['conservative', 'moderate', 'aggressive'],
                       help='Reduction strategy')
    parser.add_argument('--output-dir', type=str, default='reports',
                       help='Output directory for results')
    parser.add_argument('--max-per-cluster', type=int, default=3,
                       help='Maximum features to keep per cluster')
    
    args = parser.parse_args()
    
    print("="*80)
    print("INTELLIGENT FEATURE REDUCTION")
    print("="*80)
    print(f"Strategy: {args.strategy}")
    print(f"Max features per cluster: {args.max_per_cluster}")
    
    reducer = FeatureReducer(reports_dir=args.output_dir)
    
    # Load analysis results
    reducer.load_analysis_results()
    
    # Apply reduction strategies
    reducer.remove_zero_importance_features()
    
    if args.strategy in ['moderate', 'aggressive']:
        reducer.remove_low_variance_features(threshold=0.001 if args.strategy == 'moderate' else 0.01)
    
    if args.strategy in ['aggressive']:
        reducer.remove_redundant_cumulative_features()
    
    reducer.resolve_correlated_pairs(strategy='keep_important')
    
    if args.strategy in ['moderate', 'aggressive']:
        max_cluster = 5 if args.strategy == 'moderate' else args.max_per_cluster
        reducer.remove_cluster_redundancy(max_per_cluster=max_cluster)
    
    # Generate final feature list
    final_features = reducer.generate_feature_list()
    
    # Show top features
    reducer.show_top_kept_features(n=20)
    
    # Save results
    reducer.save_results(output_file=f'{args.output_dir}/reduced_features_{args.strategy}.json')
    
    # Also save kept features as CSV
    csv_file = Path(args.output_dir) / f"reduced_features_{args.strategy}.csv"
    pd.DataFrame(sorted(reducer.features_to_keep), columns=['feature']).to_csv(csv_file, index=False)
    print(f"✓ Saved kept features CSV to: {csv_file}")
    print("\n" + "="*80)
    print("REDUCTION COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print(f"  1. python train_compare_models.py --top-k {len(final_features)}")
    print(f"  2. Compare performance with baseline (350 features)")
    print(f"  3. If better, use reduced set; if worse, try 'moderate' strategy")


if __name__ == '__main__':
    main()
