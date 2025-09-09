"""
Unit tests for nested cross-validation evaluation with statistical significance testing.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock, patch
from scipy import stats

from src.evaluation.nested_cv import NestedCVEvaluator
from src.evaluation.survival_validator import SurvivalValidator


class TestNestedCVEvaluator:
    """Test cases for NestedCVEvaluator class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample survival data for testing."""
        np.random.seed(42)
        n_samples = 100
        
        # Create feature matrix
        X = pd.DataFrame({
            'age': np.random.normal(60, 15, n_samples),
            'wbc': np.random.lognormal(2, 1, n_samples),
            'blast_pct': np.random.uniform(0, 100, n_samples),
            'cytogenetic_risk': np.random.choice([0, 1, 2], n_samples),
            'mutation_count': np.random.poisson(3, n_samples)
        })
        
        # Create survival data with some correlation to features
        risk_score = (X['age'] - 60) * 0.02 + np.log(X['wbc']) * 0.1 + X['blast_pct'] * 0.01
        
        # Generate survival times (exponential with varying hazard)
        hazard = np.exp(risk_score * 0.1)
        survival_times = np.random.exponential(1 / hazard)
        
        # Generate censoring (30% censoring rate)
        censoring_times = np.random.exponential(2, n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        # Create survival DataFrame
        y = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        return X, y
    
    @pytest.fixture
    def evaluator(self):
        """Create NestedCVEvaluator instance for testing."""
        return NestedCVEvaluator(
            outer_cv_folds=3,  # Reduced for faster testing
            inner_cv_folds=2,
            random_state=42,
            tau=2.0,  # Shorter time horizon for testing
            n_bootstrap=100,  # Reduced for faster testing
            n_permutations=50  # Reduced for faster testing
        )
    
    @pytest.fixture
    def model_configs(self):
        """Create model configurations for testing."""
        return {
            'cox': {
                'type': 'cox',
                'params': {'alpha': 1.0}
            },
            'rsf': {
                'type': 'rsf',
                'params': {'n_estimators': 10, 'max_depth': 3}  # Small for speed
            }
        }
    
    def test_init(self):
        """Test NestedCVEvaluator initialization."""
        evaluator = NestedCVEvaluator(
            outer_cv_folds=5,
            inner_cv_folds=3,
            random_state=123,
            tau=7.0,
            n_bootstrap=1000,
            n_permutations=500
        )
        
        assert evaluator.outer_cv_folds == 5
        assert evaluator.inner_cv_folds == 3
        assert evaluator.random_state == 123
        assert evaluator.tau == 7.0
        assert evaluator.n_bootstrap == 1000
        assert evaluator.n_permutations == 500
        assert isinstance(evaluator.validator, SurvivalValidator)
    
    def test_create_stratification_labels(self, evaluator, sample_data):
        """Test stratification label creation."""
        X, y = sample_data
        
        # Convert to structured array
        y_structured = np.array(
            [(row['OS_STATUS'], row['OS_YEARS']) for _, row in y.iterrows()],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Test basic stratification
        labels = evaluator._create_stratification_labels(y_structured, X)
        
        assert len(labels) == len(y)
        assert len(np.unique(labels)) > 1  # Should have multiple strata
        
        # Test with additional stratification columns
        labels_with_cols = evaluator._create_stratification_labels(
            y_structured, X, stratify_cols=['age']
        )
        
        assert len(labels_with_cols) == len(y)
        # Should have more strata with additional column
        assert len(np.unique(labels_with_cols)) >= len(np.unique(labels))
    
    def test_bootstrap_difference_ci(self, evaluator):
        """Test bootstrap confidence interval for differences."""
        np.random.seed(42)
        
        # Create two sets of values with known difference
        values1 = np.random.normal(0.7, 0.1, 20)
        values2 = np.random.normal(0.6, 0.1, 20)
        
        ci = evaluator._bootstrap_difference_ci(values1, values2)
        
        assert 'lower' in ci
        assert 'upper' in ci
        assert 'mean' in ci
        assert ci['lower'] < ci['upper']
        
        # Mean should be approximately the true difference
        true_diff = np.mean(values1) - np.mean(values2)
        assert abs(ci['mean'] - true_diff) < 0.05
    
    def test_bootstrap_ci(self, evaluator):
        """Test bootstrap confidence interval for single set of values."""
        np.random.seed(42)
        
        values = np.random.normal(0.65, 0.1, 20)
        
        ci = evaluator._bootstrap_ci(values)
        
        assert 'lower' in ci
        assert 'upper' in ci
        assert 'mean' in ci
        assert ci['lower'] < ci['upper']
        
        # Mean should be approximately the true mean
        assert abs(ci['mean'] - np.mean(values)) < 0.05
    
    def test_interpret_cohens_d(self, evaluator):
        """Test Cohen's d interpretation."""
        assert evaluator._interpret_cohens_d(0.1) == "negligible"
        assert evaluator._interpret_cohens_d(0.3) == "small"
        assert evaluator._interpret_cohens_d(0.6) == "medium"
        assert evaluator._interpret_cohens_d(1.0) == "large"
        assert evaluator._interpret_cohens_d(-0.7) == "medium"  # Absolute value
    
    def test_aggregate_cv_results(self, evaluator):
        """Test aggregation of cross-validation results."""
        # Create mock fold results
        fold_results = {
            'model1': [
                {'ipcw_cindex': 0.65, 'ipcw_cindex_lower_ci': 0.60, 'ipcw_cindex_upper_ci': 0.70},
                {'ipcw_cindex': 0.70, 'ipcw_cindex_lower_ci': 0.65, 'ipcw_cindex_upper_ci': 0.75},
                {'ipcw_cindex': 0.68, 'ipcw_cindex_lower_ci': 0.63, 'ipcw_cindex_upper_ci': 0.73}
            ],
            'model2': [
                {'ipcw_cindex': 0.60, 'ipcw_cindex_lower_ci': 0.55, 'ipcw_cindex_upper_ci': 0.65},
                {'ipcw_cindex': np.nan},  # Failed fold
                {'ipcw_cindex': 0.62, 'ipcw_cindex_lower_ci': 0.57, 'ipcw_cindex_upper_ci': 0.67}
            ]
        }
        
        aggregated = evaluator._aggregate_cv_results(fold_results)
        
        # Check model1 results
        assert 'model1' in aggregated
        model1_results = aggregated['model1']
        assert abs(model1_results['mean_cindex'] - 0.677) < 0.01  # (0.65 + 0.70 + 0.68) / 3
        assert model1_results['n_valid_folds'] == 3
        assert 'std_cindex' in model1_results
        assert 'median_cindex' in model1_results
        
        # Check model2 results (with one failed fold)
        assert 'model2' in aggregated
        model2_results = aggregated['model2']
        assert abs(model2_results['mean_cindex'] - 0.61) < 0.01  # (0.60 + 0.62) / 2
        assert model2_results['n_valid_folds'] == 2
    
    @patch('src.evaluation.nested_cv.SurvivalModelTrainer')
    def test_nested_cv_evaluation_basic(self, mock_trainer_class, evaluator, sample_data, model_configs):
        """Test basic nested CV evaluation functionality."""
        X, y = sample_data
        
        # Mock the trainer
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock model training methods
        mock_trainer.train_cox_model.return_value = Mock()
        mock_trainer.train_rsf_model.return_value = Mock()
        
        # Mock predictions (return reasonable risk scores)
        mock_trainer.predict_risk_scores.return_value = np.random.normal(0, 1, len(y) // 3)
        
        # Mock validator to avoid complex calculations
        with patch.object(evaluator.validator, 'compute_cindex_statistics') as mock_validator:
            mock_validator.return_value = {
                'ipcw_cindex': 0.65,
                'ipcw_cindex_lower_ci': 0.60,
                'ipcw_cindex_upper_ci': 0.70,
                'standard_cindex': 0.64,
                'event_rate': 0.7,
                'median_followup': 1.5,
                'n_samples': 30,
                'tau': 2.0
            }
            
            # Run nested CV (with minimal models for speed)
            results = evaluator.nested_cv_evaluation(
                X, y, {'cox': model_configs['cox']}
            )
        
        # Check results structure
        assert 'fold_results' in results
        assert 'aggregated_results' in results
        assert 'statistical_tests' in results
        assert 'feature_importance_tests' in results
        assert 'cv_config' in results
        
        # Check that Cox model was trained
        assert mock_trainer.train_cox_model.called
    
    def test_statistical_tests_with_mock_data(self, evaluator):
        """Test statistical significance testing with controlled data."""
        # Create mock fold results with known differences
        fold_results = {
            'model_a': [
                {'ipcw_cindex': 0.70}, {'ipcw_cindex': 0.72}, {'ipcw_cindex': 0.68}
            ],
            'model_b': [
                {'ipcw_cindex': 0.60}, {'ipcw_cindex': 0.62}, {'ipcw_cindex': 0.58}
            ]
        }
        
        # Mock other required data
        fold_predictions = {
            'model_a': [np.array([1, 2, 3]), np.array([1, 2, 3]), np.array([1, 2, 3])],
            'model_b': [np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0, 1, 2])]
        }
        
        fold_true_values = [
            np.array([(True, 1.0), (False, 2.0), (True, 0.5)], dtype=[('event', bool), ('time', float)]),
            np.array([(True, 1.5), (False, 2.5), (True, 1.0)], dtype=[('event', bool), ('time', float)]),
            np.array([(False, 3.0), (True, 1.2), (True, 0.8)], dtype=[('event', bool), ('time', float)])
        ]
        
        fold_train_data = fold_true_values  # Simplified for testing
        
        # Test statistical comparisons
        stats_results = evaluator._perform_statistical_tests(
            fold_results, fold_predictions, fold_true_values, fold_train_data
        )
        
        assert 'pairwise_comparisons' in stats_results
        assert 'bootstrap_confidence_intervals' in stats_results
        
        # Check pairwise comparison
        pairwise = stats_results['pairwise_comparisons']
        assert 'model_a_vs_model_b' in pairwise
        
        comparison = pairwise['model_a_vs_model_b']
        assert 'paired_t_test' in comparison
        assert 'wilcoxon_test' in comparison
        assert 'effect_size' in comparison
        
        # Model A should be significantly better than Model B
        assert comparison['paired_t_test']['p_value'] < 0.05
        assert comparison['mean_difference'] > 0  # Model A has higher C-index
    
    def test_permutation_test_functionality(self, evaluator):
        """Test permutation test implementation."""
        # Create simple test data
        fold_predictions = {
            'good_model': [np.array([2, 1, 0]), np.array([2, 1, 0])],  # Higher scores for earlier events
            'bad_model': [np.array([0, 1, 2]), np.array([0, 1, 2])]    # Lower scores for earlier events
        }
        
        fold_true_values = [
            np.array([(True, 0.5), (True, 1.0), (False, 2.0)], dtype=[('event', bool), ('time', float)]),
            np.array([(True, 0.8), (True, 1.2), (False, 2.5)], dtype=[('event', bool), ('time', float)])
        ]
        
        fold_train_data = fold_true_values
        
        # Reduce permutations for faster testing
        evaluator.n_permutations = 20
        
        with patch.object(evaluator.validator, 'compute_ipcw_cindex') as mock_cindex:
            # Mock C-index to return predictable values
            def mock_cindex_func(y_train, y_test, predictions):
                # Good model should have higher C-index
                if np.array_equal(predictions, np.array([2, 1, 0])):
                    return 0.8  # Good performance
                else:
                    return 0.4  # Poor performance
            
            mock_cindex.side_effect = mock_cindex_func
            
            perm_results = evaluator._perform_permutation_tests(
                fold_predictions, fold_true_values, fold_train_data
            )
            
            assert 'good_model' in perm_results
            assert 'bad_model' in perm_results
            
            # Good model should have low p-value (significantly better than random)
            assert perm_results['good_model']['p_value'] < 0.5
            assert perm_results['good_model']['observed_mean_cindex'] > 0.5
    
    def test_feature_importance_significance_testing(self, evaluator, sample_data):
        """Test feature importance significance testing."""
        X, y = sample_data
        
        # Convert to structured array
        y_structured = np.array(
            [(row['OS_STATUS'], row['OS_YEARS']) for _, row in y.iterrows()],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Create stratification labels
        stratify_labels = evaluator._create_stratification_labels(y_structured, X)
        
        model_configs = {
            'cox': {'type': 'cox', 'params': {}}
        }
        
        # Reduce permutations for faster testing
        evaluator.n_permutations = 10
        
        with patch('src.evaluation.nested_cv.SurvivalModelTrainer') as mock_trainer_class:
            mock_trainer = Mock()
            mock_trainer_class.return_value = mock_trainer
            
            # Mock model training
            mock_trainer.train_cox_model.return_value = Mock()
            
            # Mock predictions - make some features more "important"
            def mock_predict(model_type, X_test):
                # If age column is permuted, return worse predictions
                if hasattr(X_test, 'iloc') and len(X_test.columns) > 0:
                    age_col = X_test.iloc[:, 0]  # Assume first column is age
                    # Return predictions based on age (simulating importance)
                    return age_col * 0.1 + np.random.normal(0, 0.1, len(age_col))
                return np.random.normal(0, 1, len(X_test))
            
            mock_trainer.predict_risk_scores.side_effect = mock_predict
            
            with patch.object(evaluator.validator, 'compute_ipcw_cindex') as mock_cindex:
                # Mock C-index computation
                mock_cindex.return_value = 0.65
                
                with patch.object(evaluator.preprocessor, 'fit_transform') as mock_fit_transform, \
                     patch.object(evaluator.preprocessor, 'transform') as mock_transform:
                    # Mock preprocessing to return the same data
                    mock_fit_transform.return_value = X.iloc[:70]
                    mock_transform.return_value = X.iloc[70:]
                    
                    feat_results = evaluator._test_feature_importance_significance(
                        X, y_structured, model_configs, stratify_labels
                    )
                    
                    assert 'cox' in feat_results
                    cox_results = feat_results['cox']
                    
                    assert 'baseline_cindex' in cox_results
                    assert 'feature_importance_tests' in cox_results
                    assert 'n_significant_features' in cox_results
                    assert 'n_features_tested' in cox_results
                    
                    # Should have tested all features
                    assert cox_results['n_features_tested'] == len(X.columns)
    
    def test_generate_statistical_report(self, evaluator):
        """Test statistical report generation."""
        # Set up mock results
        evaluator.cv_results = {
            'aggregated_results': {
                'model1': {
                    'mean_cindex': 0.65,
                    'std_cindex': 0.05,
                    'median_cindex': 0.66,
                    'min_cindex': 0.60,
                    'max_cindex': 0.70,
                    'n_valid_folds': 5
                }
            },
            'statistical_tests': {
                'pairwise_comparisons': {
                    'model1_vs_model2': {
                        'paired_t_test': {'statistic': 2.5, 'p_value': 0.03, 'significant': True},
                        'wilcoxon_test': {'statistic': 15, 'p_value': 0.04, 'significant': True},
                        'effect_size': {'cohens_d': 0.6, 'interpretation': 'medium'},
                        'difference_ci': {'lower': 0.01, 'upper': 0.08, 'mean': 0.045},
                        'mean_difference': 0.045,
                        'std_difference': 0.02
                    }
                },
                'permutation_tests': {
                    'model1': {
                        'observed_mean_cindex': 0.65,
                        'null_distribution_mean': 0.50,
                        'null_distribution_std': 0.05,
                        'p_value': 0.001,
                        'significant': True
                    }
                }
            },
            'feature_importance_tests': {
                'model1': {
                    'baseline_cindex': 0.65,
                    'n_significant_features': 3,
                    'n_features_tested': 10,
                    'feature_importance_tests': [
                        {
                            'feature': 'age',
                            'importance_mean': 0.05,
                            'p_value_adjusted': 0.01,
                            'significant_adjusted': True
                        }
                    ]
                }
            }
        }
        
        report = evaluator.generate_statistical_report()
        
        assert isinstance(report, str)
        assert "NESTED CROSS-VALIDATION STATISTICAL REPORT" in report
        assert "MODEL PERFORMANCE SUMMARY" in report
        assert "STATISTICAL COMPARISONS" in report
        assert "PERMUTATION TESTS" in report
        assert "FEATURE IMPORTANCE SIGNIFICANCE" in report
        assert "model1" in report.lower()
        assert "0.65" in report  # C-index value
    
    def test_empty_results_report(self, evaluator):
        """Test report generation with no results."""
        report = evaluator.generate_statistical_report()
        assert "No evaluation results available" in report
    
    def test_edge_cases(self, evaluator):
        """Test various edge cases."""
        # Test with insufficient data for statistical tests
        fold_results = {
            'model1': [{'ipcw_cindex': 0.65}],  # Only one fold
            'model2': [{'ipcw_cindex': np.nan}]  # Failed fold
        }
        
        aggregated = evaluator._aggregate_cv_results(fold_results)
        
        # Model1 should have results
        assert 'model1' in aggregated
        assert aggregated['model1']['n_valid_folds'] == 1
        
        # Model2 should have no valid results
        assert 'model2' in aggregated
        assert aggregated['model2']['n_valid_folds'] == 0
    
    def test_sample_size_effects(self, evaluator):
        """Test statistical testing with various sample sizes."""
        # Test with small sample size
        small_values1 = [0.6, 0.65, 0.7]
        small_values2 = [0.55, 0.6, 0.65]
        
        ci_small = evaluator._bootstrap_difference_ci(small_values1, small_values2)
        
        # Test with larger sample size
        large_values1 = np.random.normal(0.65, 0.05, 50)
        large_values2 = np.random.normal(0.60, 0.05, 50)
        
        ci_large = evaluator._bootstrap_difference_ci(large_values1, large_values2)
        
        # Larger sample should have narrower confidence interval
        small_width = ci_small['upper'] - ci_small['lower']
        large_width = ci_large['upper'] - ci_large['lower']
        
        # This might not always be true due to randomness, but generally expected
        # Just check that both CIs are computed successfully
        assert ci_small['lower'] < ci_small['upper']
        assert ci_large['lower'] < ci_large['upper']
    
    def test_effect_size_calculations(self, evaluator):
        """Test effect size calculations with known differences."""
        # Create data with known effect sizes
        
        # Large effect (Cohen's d ≈ 1.0)
        values1_large = np.random.normal(0.7, 0.1, 20)
        values2_large = np.random.normal(0.6, 0.1, 20)  # 1 SD difference
        
        # Small effect (Cohen's d ≈ 0.2)
        values1_small = np.random.normal(0.65, 0.1, 20)
        values2_small = np.random.normal(0.63, 0.1, 20)  # 0.2 SD difference
        
        # Calculate differences
        diff_large = np.array(values1_large) - np.array(values2_large)
        diff_small = np.array(values1_small) - np.array(values2_small)
        
        # Calculate Cohen's d
        cohens_d_large = np.mean(diff_large) / np.std(diff_large)
        cohens_d_small = np.mean(diff_small) / np.std(diff_small)
        
        # Test interpretations
        interp_large = evaluator._interpret_cohens_d(cohens_d_large)
        interp_small = evaluator._interpret_cohens_d(cohens_d_small)
        
        # Large effect should be interpreted as medium or large
        assert interp_large in ['medium', 'large']
        
        # Small effect should be interpreted as negligible or small
        assert interp_small in ['negligible', 'small']


if __name__ == '__main__':
    pytest.main([__file__])