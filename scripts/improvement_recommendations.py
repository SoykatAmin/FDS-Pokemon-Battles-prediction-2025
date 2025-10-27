"""
Generate concrete improvement recommendations based on error analysis results.
Analyzes misprediction patterns and suggests actionable next steps.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import argparse


def analyze_probability_distribution(summary_csv, mispred_csv):
    """Analyze confidence/probability distribution of mispredictions"""
    print("\n" + "="*70)
    print("CONFIDENCE ANALYSIS")
    print("="*70)
    
    mis = pd.read_csv(mispred_csv)
    
    # Analyze probability distribution
    low_conf = mis[mis['prob'].between(0.4, 0.6)]
    med_conf = mis[mis['prob'].apply(lambda x: (x < 0.4) or (x > 0.6))]
    high_conf = mis[mis['prob'].apply(lambda x: (x < 0.2) or (x > 0.8))]
    
    print(f"\nTotal mispredictions: {len(mis)}")
    print(f"Low confidence errors (prob 0.4-0.6): {len(low_conf)} ({len(low_conf)/len(mis)*100:.1f}%)")
    print(f"  → These are close calls, hard to predict")
    print(f"Medium confidence errors (prob 0.2-0.4 or 0.6-0.8): {len(med_conf)-len(low_conf)} ({(len(med_conf)-len(low_conf))/len(mis)*100:.1f}%)")
    print(f"High confidence errors (prob <0.2 or >0.8): {len(high_conf)} ({len(high_conf)/len(mis)*100:.1f}%)")
    print(f"  → These are systematic errors - model is confidently wrong!")
    
    recommendations = []
    
    if len(high_conf) > len(mis) * 0.1:
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Model Calibration',
            'issue': f'{len(high_conf)} high-confidence errors ({len(high_conf)/len(mis)*100:.1f}%)',
            'action': 'Apply probability calibration (Platt scaling or isotonic regression)',
            'command': 'from sklearn.calibration import CalibratedClassifierCV; calibrated = CalibratedClassifierCV(model, cv=5, method="isotonic")'
        })
    
    if len(low_conf) > len(mis) * 0.5:
        recommendations.append({
            'priority': 'MEDIUM',
            'category': 'Feature Engineering',
            'issue': f'{len(low_conf)} low-confidence errors - close battles',
            'action': 'Add tie-breaker features (momentum, clutch performance, late-game features)',
            'command': 'Review feature_diffs_*.csv for features that differ most between correct/mispredicted'
        })
    
    return recommendations


def analyze_feature_gaps(feature_diff_csv, top_n=15):
    """Identify features with largest difference between mispred and correct"""
    print("\n" + "="*70)
    print("FEATURE GAP ANALYSIS")
    print("="*70)
    
    df = pd.read_csv(feature_diff_csv)
    top_diffs = df.head(top_n)
    
    print(f"\nTop {top_n} features with largest mean difference:")
    print("(These features behave very differently in mispredicted battles)\n")
    
    for idx, row in top_diffs.iterrows():
        feat = row['feature']
        diff = row['abs_mean_diff']
        mean_mis = row['mean_mispred']
        mean_cor = row['mean_correct']
        
        direction = "higher" if mean_mis > mean_cor else "lower"
        print(f"{idx+1:2d}. {feat:45s} | Diff: {diff:12,.2f} ({direction} in mispred)")
    
    recommendations = []
    
    # Check for specific patterns
    top_features = top_diffs['feature'].tolist()
    
    if any('status' in f.lower() for f in top_features[:5]):
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Feature Engineering',
            'issue': 'Status-related features show large gaps',
            'action': 'Create more granular status features: turn-by-turn status effects, status timing, status combination features',
            'command': 'Add features like: status_infliction_timing, multi_status_overlap, status_switch_count'
        })
    
    if any('control' in f.lower() for f in top_features[:5]):
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Feature Engineering',
            'issue': 'Control metrics (field/switch control) show large gaps',
            'action': 'Refine control features: normalize by turn count, add control momentum, control volatility',
            'command': 'Review how control features are computed in features.py'
        })
    
    if any('late' in f.lower() or 'early' in f.lower() for f in top_features[:10]):
        recommendations.append({
            'priority': 'MEDIUM',
            'category': 'Feature Engineering',
            'issue': 'Game phase (early/late) features show differences',
            'action': 'Add mid-game features, create phase-transition features, weight recent turns more',
            'command': 'Add features: mid_game_hp_advantage (turns 11-20), phase_momentum_change'
        })
    
    # Check for extreme outliers
    outliers = df[df['abs_mean_diff'] > df['abs_mean_diff'].quantile(0.95)]
    if len(outliers) > 5:
        recommendations.append({
            'priority': 'MEDIUM',
            'category': 'Data Quality',
            'issue': f'{len(outliers)} features have extreme value differences',
            'action': 'Check for outliers, apply feature scaling/clipping, consider log transforms',
            'command': f'Review features: {", ".join(outliers.head(5)["feature"].tolist())}'
        })
    
    return recommendations


def analyze_battle_patterns(mispred_csv):
    """Look for patterns in battle characteristics of mispredictions"""
    print("\n" + "="*70)
    print("BATTLE PATTERN ANALYSIS")
    print("="*70)
    
    mis = pd.read_csv(mispred_csv)
    
    # Check if specific columns exist
    recommendations = []
    
    # Analyze turn counts (proxy via faint timing)
    if 'turn_of_first_faint' in mis.columns:
        avg_turn = mis['turn_of_first_faint'].mean()
        print(f"\nAverage first faint turn in mispredictions: {avg_turn:.1f}")
        
        if avg_turn < 5:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Feature Engineering',
                'issue': 'Mispredictions tend to be short battles (early faints)',
                'action': 'Add early-game momentum features, first-blood impact, early pressure features',
                'command': 'Add: first_faint_momentum, early_sweep_risk, opening_advantage'
            })
    
    # Analyze prediction patterns
    false_pos = mis[mis['pred'] == 1]
    false_neg = mis[mis['pred'] == 0]
    
    print(f"\nFalse Positives (predicted win, actually lost): {len(false_pos)}")
    print(f"False Negatives (predicted loss, actually won): {len(false_neg)}")
    
    imbalance = abs(len(false_pos) - len(false_neg)) / len(mis)
    if imbalance > 0.2:
        direction = "wins" if len(false_pos) > len(false_neg) else "losses"
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Model Bias',
            'issue': f'Model over-predicts {direction} ({abs(len(false_pos)-len(false_neg))} difference)',
            'action': 'Adjust class weights, apply threshold tuning, or use balanced ensembles',
            'command': 'Try: class_weight="balanced" or adjust decision threshold from 0.5'
        })
    
    # Check comeback scenarios
    if 'comeback_score' in mis.columns:
        avg_comeback = mis['comeback_score'].mean()
        print(f"\nAverage comeback score in mispredictions: {avg_comeback:.2f}")
        
        if abs(avg_comeback) > 2:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Feature Engineering',
                'issue': 'Comeback scenarios are hard to predict',
                'action': 'Enhance comeback features: HP recovery detection, momentum swings, psychological factors',
                'command': 'Add: late_game_reversal, hp_recovery_count, momentum_swing_magnitude'
            })
    
    return recommendations


def generate_hyperparameter_recommendations(summary_csv):
    """Suggest hyperparameter tuning based on performance metrics"""
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING RECOMMENDATIONS")
    print("="*70)
    
    summary = pd.read_csv(summary_csv)
    row = summary.iloc[0]
    
    acc = row['accuracy']
    auc = row['roc_auc'] if pd.notna(row.get('roc_auc')) else None
    
    print(f"\nCurrent Performance:")
    print(f"  Accuracy: {acc:.4f}")
    if auc:
        print(f"  ROC-AUC:  {auc:.4f}")
    
    recommendations = []
    
    if auc and (auc - acc) > 0.05:
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Threshold Tuning',
            'issue': f'AUC ({auc:.4f}) much higher than accuracy ({acc:.4f})',
            'action': 'Optimize decision threshold (currently 0.5)',
            'command': 'from sklearn.metrics import precision_recall_curve; find optimal threshold'
        })
    
    if acc < 0.90:
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Ensemble Diversity',
            'issue': 'Accuracy below 90% - need more diverse models',
            'action': 'Add diverse base learners: Neural nets, SVM with different kernels, KNN',
            'command': 'Try: MLPClassifier, SVC(kernel="rbf"), KNeighborsClassifier with distance weighting'
        })
    
    recommendations.append({
        'priority': 'MEDIUM',
        'category': 'Stacking Meta-Learner',
        'issue': 'Current meta-learner may not be optimal',
        'action': 'Try different meta-learners: XGBoost, LightGBM, or calibrated LogisticRegression',
        'command': 'Replace meta-learner in StackingClassifier with: lgb.LGBMClassifier(max_depth=3)'
    })
    
    return recommendations


def suggest_ensemble_improvements():
    """Suggest specific ensemble architecture changes"""
    print("\n" + "="*70)
    print("ENSEMBLE ARCHITECTURE RECOMMENDATIONS")
    print("="*70)
    
    recommendations = [
        {
            'priority': 'HIGH',
            'category': 'Weighted Voting',
            'issue': 'Equal weight voting may not be optimal',
            'action': 'Use weighted voting based on individual model validation scores',
            'command': 'VotingClassifier(..., weights=[0.3, 0.25, 0.2, 0.15, 0.1])'
        },
        {
            'priority': 'MEDIUM',
            'category': 'Feature Subsampling',
            'issue': 'All models see same features',
            'action': 'Train base models on different feature subsets to increase diversity',
            'command': 'Use ColumnTransformer to give each model different feature views'
        },
        {
            'priority': 'MEDIUM',
            'category': 'Bagging Meta-Ensemble',
            'issue': 'Single stacking model may overfit',
            'action': 'Create multiple stacking models with bootstrap samples',
            'command': 'BaggingClassifier(base_estimator=stacking_model, n_estimators=5)'
        },
        {
            'priority': 'LOW',
            'category': 'Multi-Layer Stacking',
            'issue': 'Single-layer stacking may miss complex patterns',
            'action': 'Add second stacking layer',
            'command': 'Stack predictions from first-layer stackers as features for final meta-model'
        }
    ]
    
    for rec in recommendations:
        print(f"\n[{rec['priority']}] {rec['category']}")
        print(f"  Issue:  {rec['issue']}")
        print(f"  Action: {rec['action']}")
        print(f"  Code:   {rec['command']}")
    
    return recommendations


def main():
    parser = argparse.ArgumentParser(description='Generate improvement recommendations from error analysis')
    parser.add_argument('--model-name', default='stacking', help='Model name (e.g., stacking, lgb)')
    parser.add_argument('--output-dir', default='reports/error_analysis', help='Error analysis output directory')
    args = parser.parse_args()
    
    base_dir = Path(args.output_dir)
    model = args.model_name
    
    summary_csv = base_dir / f'summary_{model}.csv'
    mispred_csv = base_dir / f'mispredictions_{model}.csv'
    feature_diff_csv = base_dir / f'feature_diffs_{model}.csv'
    
    # Check files exist
    for f in [summary_csv, mispred_csv, feature_diff_csv]:
        if not f.exists():
            print(f"Error: {f} not found. Run error_analysis.py first.")
            return
    
    print("="*70)
    print(f"IMPROVEMENT RECOMMENDATIONS FOR: {model.upper()}")
    print("="*70)
    
    all_recommendations = []
    
    # Run analyses
    all_recommendations.extend(analyze_probability_distribution(summary_csv, mispred_csv))
    all_recommendations.extend(analyze_feature_gaps(feature_diff_csv))
    all_recommendations.extend(analyze_battle_patterns(mispred_csv))
    all_recommendations.extend(generate_hyperparameter_recommendations(summary_csv))
    all_recommendations.extend(suggest_ensemble_improvements())
    
    # Summarize by priority
    print("\n" + "="*70)
    print("PRIORITIZED ACTION PLAN")
    print("="*70)
    
    for priority in ['HIGH', 'MEDIUM', 'LOW']:
        recs = [r for r in all_recommendations if r['priority'] == priority]
        if recs:
            print(f"\n{priority} PRIORITY ({len(recs)} items):")
            for i, rec in enumerate(recs, 1):
                print(f"\n{i}. [{rec['category']}] {rec['issue']}")
                print(f"   → {rec['action']}")
                print(f"   → {rec['command']}")
    
    # Save to file
    rec_df = pd.DataFrame(all_recommendations)
    output_file = base_dir / f'recommendations_{model}.csv'
    rec_df.to_csv(output_file, index=False)
    print(f"\n\nRecommendations saved to: {output_file}")
    
    print("\n" + "="*70)
    print("QUICK START COMMANDS")
    print("="*70)
    print("\n1. Feature Engineering (add new features to features.py):")
    print("   - Status timing features")
    print("   - Control momentum/volatility")
    print("   - Phase-transition features")
    
    print("\n2. Model Calibration:")
    print("   python -c \"from sklearn.calibration import CalibratedClassifierCV; import joblib; m = joblib.load('models/stacking.joblib'); cal = CalibratedClassifierCV(m, cv=5); cal.fit(X_train, y_train); joblib.dump(cal, 'models/stacking_calibrated.joblib')\"")
    
    print("\n3. Threshold Optimization:")
    print("   python scripts/optimize_threshold.py --model models/stacking.joblib")
    
    print("\n4. Re-train with weighted voting:")
    print("   Edit train_compare_models.py to add weights=[...] to VotingClassifier")
    
    print("\n5. Add diverse models (MLP, SVM):")
    print("   python train_mlp.py  # already exists")
    print("   python train_svm.py  # create this")


if __name__ == '__main__':
    main()
