"""
Example usage of nested cross-validation evaluation with statistical significance testing.

This script demonstrates how to use the NestedCVEvaluator to compare multiple survival models
with comprehensive statistical testing.
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from evaluation.nested_cv import NestedCVEvaluator
from data.loader import SurvivalDataLoader
from preprocessing.clinical_features import ClinicalFeatureEngineer
from preprocessing.molecular_features import MolecularFeatureEngineer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_data():
    """Create sample AML survival data for demonstration."""
    np.random.seed(42)
    n_samples = 200
    
    # Create clinical features
    clinical_data = pd.DataFrame({
        'ID': [f'P{i:03d}' for i in range(n_samples)],
        'age': np.random.normal(60, 15, n_samples),
        'wbc': np.random.lognormal(2, 1, n_samples),
        'blast_pct': np.random.uniform(0, 100, n_samples),
        'cytogenetic_risk': np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.5, 0.2]),
        'center': np.random.choice(['A', 'B', 'C'], n_samples, p=[0.4, 0.4, 0.2])
    })
    
    # Create molecular features (simplified)
    molecular_data = pd.DataFrame({
        'ID': clinical_data['ID'],
        'flt3_mutation': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'npm1_mutation': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
        'cebpa_mutation': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'mutation_count': np.random.poisson(3, n_samples),
        'max_vaf': np.random.uniform(0.1, 0.9, n_samples)
    })
    
    # Create survival outcomes with some correlation to features
    risk_score = (
        (clinical_data['age'] - 60) * 0.02 +
        np.log(clinical_data['wbc']) * 0.1 +
        clinical_data['blast_pct'] * 0.005 +
        clinical_data['cytogenetic_risk'] * 0.3 +
        molecular_data['flt3_mutation'] * 0.4 +
        molecular_data['npm1_mutation'] * (-0.2) +  # Favorable
        molecular_data['mutation_count'] * 0.1
    )
    
    # Generate survival times
    hazard = np.exp(risk_score * 0.1)
    survival_times = np.random.exponential(1 / hazard) * 5  # Scale to years
    
    # Generate censoring (40% censoring rate)
    censoring_times = np.random.exponential(3, n_samples)
    observed_times = np.minimum(survival_times, censoring_times)
    events = survival_times <= censoring_times
    
    # Create survival target
    survival_data = pd.DataFrame({
        'ID': clinical_data['ID'],
        'OS_YEARS': observed_times,
        'OS_STATUS': events.astype(int)
    })
    
    return clinical_data, molecular_data, survival_data


def main():
    """Run nested CV evaluation example."""
    logger.info("Creating sample AML survival data...")
    clinical_data, molecular_data, survival_data = create_sample_data()
    
    # Merge clinical and molecular data
    merged_data = clinical_data.merge(molecular_data, on='ID')
    
    # Prepare features and target
    feature_cols = [col for col in merged_data.columns if col != 'ID']
    X = merged_data[feature_cols]
    y = survival_data[['OS_YEARS', 'OS_STATUS']]
    
    logger.info(f"Dataset: {len(X)} samples, {len(feature_cols)} features")
    logger.info(f"Event rate: {y['OS_STATUS'].mean():.2%}")
    logger.info(f"Median follow-up: {y['OS_YEARS'].median():.2f} years")
    
    # Define models to compare
    models = {
        'cox_basic': {
            'type': 'cox',
            'params': {'alpha': 1.0}
        },
        'cox_regularized': {
            'type': 'cox', 
            'params': {'alpha': 10.0}
        },
        'rsf_small': {
            'type': 'rsf',
            'params': {
                'n_estimators': 50,
                'max_depth': 3,
                'min_samples_split': 10
            }
        },
        'rsf_large': {
            'type': 'rsf',
            'params': {
                'n_estimators': 100,
                'max_depth': 5,
                'min_samples_split': 5
            }
        }
    }
    
    # Initialize nested CV evaluator
    evaluator = NestedCVEvaluator(
        outer_cv_folds=5,
        inner_cv_folds=3,
        random_state=42,
        tau=5.0,  # 5-year evaluation horizon
        n_bootstrap=500,  # Reduced for faster execution
        n_permutations=200  # Reduced for faster execution
    )
    
    logger.info("Starting nested cross-validation evaluation...")
    
    # Run nested CV evaluation
    results = evaluator.nested_cv_evaluation(
        X=X,
        y=y,
        models=models,
        stratify_cols=['center']  # Stratify by clinical center
    )
    
    # Print results summary
    logger.info("\n" + "="*80)
    logger.info("NESTED CV EVALUATION RESULTS")
    logger.info("="*80)
    
    # Model performance
    print("\nMODEL PERFORMANCE:")
    print("-" * 40)
    for model_name, model_results in results['aggregated_results'].items():
        if 'mean_cindex' in model_results:
            print(f"{model_name:15s}: {model_results['mean_cindex']:.4f} ± {model_results['std_cindex']:.4f}")
    
    # Statistical comparisons
    if 'statistical_tests' in results and 'pairwise_comparisons' in results['statistical_tests']:
        print("\nSTATISTICAL COMPARISONS:")
        print("-" * 40)
        
        pairwise = results['statistical_tests']['pairwise_comparisons']
        for comparison, test_results in pairwise.items():
            models_compared = comparison.replace('_vs_', ' vs ')
            p_value = test_results['paired_t_test']['p_value']
            significant = test_results['paired_t_test']['significant']
            effect_size = test_results['effect_size']['cohens_d']
            
            print(f"{models_compared:25s}: p={p_value:.4f} {'*' if significant else ' '}, "
                  f"d={effect_size:.3f}")
    
    # Permutation tests
    if 'permutation_tests' in results['statistical_tests']:
        print("\nPERMUTATION TESTS (vs Random):")
        print("-" * 40)
        
        perm_tests = results['statistical_tests']['permutation_tests']
        for model_name, perm_results in perm_tests.items():
            p_value = perm_results['p_value']
            significant = perm_results['significant']
            observed = perm_results['observed_mean_cindex']
            
            print(f"{model_name:15s}: C-index={observed:.4f}, p={p_value:.4f} {'*' if significant else ''}")
    
    # Feature importance
    if 'feature_importance_tests' in results:
        print("\nFEATURE IMPORTANCE SIGNIFICANCE:")
        print("-" * 40)
        
        for model_name, feat_results in results['feature_importance_tests'].items():
            n_sig = feat_results['n_significant_features']
            n_total = feat_results['n_features_tested']
            print(f"{model_name:15s}: {n_sig}/{n_total} significant features")
            
            # Show top significant features
            sig_features = [f for f in feat_results['feature_importance_tests'] 
                          if f['significant_adjusted']]
            if sig_features:
                sig_features.sort(key=lambda x: x['p_value_adjusted'])
                print(f"  Top features: {', '.join([f['feature'] for f in sig_features[:3]])}")
    
    # Generate full statistical report
    print("\n" + "="*80)
    print("DETAILED STATISTICAL REPORT")
    print("="*80)
    report = evaluator.generate_statistical_report()
    print(report)
    
    logger.info("Nested CV evaluation completed successfully!")
    
    return results


if __name__ == '__main__':
    results = main()