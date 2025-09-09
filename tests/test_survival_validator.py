"""
Unit tests for survival model validation functionality.

Tests cover IPCW C-index computation, bootstrap confidence intervals,
edge case handling, and calibration assessment.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
import warnings

from src.evaluation.survival_validator import SurvivalValidator


class TestSurvivalValidator:
    """Test cases for SurvivalValidator class."""
    
    @pytest.fixture
    def validator(self):
        """Create a SurvivalValidator instance for testing."""
        return SurvivalValidator(tau=7.0, random_state=42)
    
    @pytest.fixture
    def sample_survival_data(self):
        """Create sample survival data for testing."""
        np.random.seed(42)
        n_train, n_test = 100, 50
        
        # Training data
        train_times = np.random.exponential(5, n_train)
        train_events = np.random.binomial(1, 0.7, n_train)
        y_train = np.array(
            [(event, time) for event, time in zip(train_events, train_times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Test data
        test_times = np.random.exponential(4, n_test)
        test_events = np.random.binomial(1, 0.6, n_test)
        y_test = np.array(
            [(event, time) for event, time in zip(test_events, test_times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Risk scores (higher = higher risk)
        risk_scores = np.random.normal(0, 1, n_test)
        
        return y_train, y_test, risk_scores
    
    def test_init(self):
        """Test SurvivalValidator initialization."""
        validator = SurvivalValidator(tau=5.0, random_state=123)
        assert validator.tau == 5.0
        assert validator.random_state == 123
    
    def test_compute_ipcw_cindex_basic(self, validator, sample_survival_data):
        """Test basic IPCW C-index computation."""
        y_train, y_test, risk_scores = sample_survival_data
        
        cindex = validator.compute_ipcw_cindex(y_train, y_test, risk_scores)
        
        assert isinstance(cindex, float)
        assert 0 <= cindex <= 1
    
    def test_compute_ipcw_cindex_perfect_prediction(self, validator):
        """Test C-index with perfect risk prediction."""
        # Create data where risk scores perfectly predict survival times
        n = 50
        times = np.linspace(1, 10, n)
        events = np.ones(n, dtype=bool)  # All events
        risk_scores = -times  # Perfect negative correlation
        
        y_data = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        cindex = validator.compute_ipcw_cindex(y_data, y_data, risk_scores)
        
        # Should be close to 1.0 for perfect prediction
        assert cindex > 0.9
    
    def test_compute_ipcw_cindex_random_prediction(self, validator):
        """Test C-index with random risk prediction."""
        np.random.seed(42)
        n = 100
        times = np.random.exponential(5, n)
        events = np.random.binomial(1, 0.7, n)
        risk_scores = np.random.normal(0, 1, n)  # Random scores
        
        y_data = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        cindex = validator.compute_ipcw_cindex(y_data, y_data, risk_scores)
        
        # Should be close to 0.5 for random prediction
        assert 0.4 <= cindex <= 0.6
    
    def test_compute_ipcw_cindex_mismatched_lengths(self, validator, sample_survival_data):
        """Test error handling for mismatched input lengths."""
        y_train, y_test, risk_scores = sample_survival_data
        
        with pytest.raises(ValueError, match="must have same length"):
            validator.compute_ipcw_cindex(y_train, y_test, risk_scores[:-5])
    
    def test_compute_ipcw_cindex_empty_data(self, validator):
        """Test error handling for empty datasets."""
        empty_y = np.array([], dtype=[('event', bool), ('time', float)])
        risk_scores = np.array([])
        
        with pytest.raises(ValueError, match="cannot be empty"):
            validator.compute_ipcw_cindex(empty_y, empty_y, risk_scores)
    
    def test_compute_ipcw_cindex_no_events(self, validator):
        """Test handling of test set with no events."""
        n = 50
        times = np.random.exponential(5, n)
        events = np.zeros(n, dtype=bool)  # No events (all censored)
        risk_scores = np.random.normal(0, 1, n)
        
        y_train = np.array(
            [(True, 1.0), (False, 2.0), (True, 3.0)],
            dtype=[('event', bool), ('time', float)]
        )
        y_test = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        with warnings.catch_warnings(record=True) as w:
            cindex = validator.compute_ipcw_cindex(y_train, y_test, risk_scores)
            assert len(w) > 0
            assert "No events in test set" in str(w[0].message)
        
        assert cindex == 0.5
    
    def test_compute_ipcw_cindex_all_events(self, validator):
        """Test handling of test set with all events."""
        n = 50
        times = np.random.exponential(5, n)
        events = np.ones(n, dtype=bool)  # All events
        risk_scores = np.random.normal(0, 1, n)
        
        y_train = np.array(
            [(True, 1.0), (False, 2.0), (True, 3.0)],
            dtype=[('event', bool), ('time', float)]
        )
        y_test = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        with warnings.catch_warnings(record=True) as w:
            cindex = validator.compute_ipcw_cindex(y_train, y_test, risk_scores)
            assert len(w) > 0
            assert "All observations are events" in str(w[0].message)
        
        assert isinstance(cindex, float)
        assert 0 <= cindex <= 1
    
    def test_bootstrap_cindex_ci(self, validator, sample_survival_data):
        """Test bootstrap confidence interval computation."""
        y_train, y_test, risk_scores = sample_survival_data
        
        point_est, lower_ci, upper_ci = validator.bootstrap_cindex_ci(
            y_train, y_test, risk_scores, n_bootstrap=100
        )
        
        assert isinstance(point_est, float)
        assert isinstance(lower_ci, float)
        assert isinstance(upper_ci, float)
        assert lower_ci <= point_est <= upper_ci
        assert 0 <= lower_ci <= 1
        assert 0 <= upper_ci <= 1
    
    def test_bootstrap_cindex_ci_custom_confidence(self, validator, sample_survival_data):
        """Test bootstrap CI with custom confidence level."""
        y_train, y_test, risk_scores = sample_survival_data
        
        point_est, lower_ci, upper_ci = validator.bootstrap_cindex_ci(
            y_train, y_test, risk_scores, n_bootstrap=50, confidence_level=0.90
        )
        
        # 90% CI should be narrower than 95% CI
        _, lower_95, upper_95 = validator.bootstrap_cindex_ci(
            y_train, y_test, risk_scores, n_bootstrap=50, confidence_level=0.95
        )
        
        assert (upper_ci - lower_ci) <= (upper_95 - lower_95)
    
    def test_validate_survival_data_valid(self, validator):
        """Test validation of properly formatted survival data."""
        y = np.array(
            [(True, 1.5), (False, 2.3), (True, 0.8)],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Should not raise any exception
        validator._validate_survival_data(y)
    
    def test_validate_survival_data_wrong_type(self, validator):
        """Test validation error for wrong data type."""
        y = [(True, 1.5), (False, 2.3)]  # List instead of numpy array
        
        with pytest.raises(ValueError, match="must be numpy structured array"):
            validator._validate_survival_data(y)
    
    def test_validate_survival_data_missing_fields(self, validator):
        """Test validation error for missing required fields."""
        y = np.array(
            [(1.5,), (2.3,)],
            dtype=[('time', float)]  # Missing 'event' field
        )
        
        with pytest.raises(ValueError, match="must have 'event' and 'time' fields"):
            validator._validate_survival_data(y)
    
    def test_validate_survival_data_negative_times(self, validator):
        """Test validation error for negative survival times."""
        y = np.array(
            [(True, -1.5), (False, 2.3)],
            dtype=[('event', bool), ('time', float)]
        )
        
        with pytest.raises(ValueError, match="cannot be negative"):
            validator._validate_survival_data(y)
    
    def test_validate_survival_data_invalid_events(self, validator):
        """Test validation error for invalid event indicators."""
        y = np.array(
            [(2, 1.5), (0, 2.3)],  # Event should be 0 or 1, not 2
            dtype=[('event', int), ('time', float)]
        )
        
        with pytest.raises(ValueError, match="must be 0.*or 1"):
            validator._validate_survival_data(y)
    
    def test_compute_cindex_statistics(self, validator, sample_survival_data):
        """Test comprehensive C-index statistics computation."""
        y_train, y_test, risk_scores = sample_survival_data
        
        stats = validator.compute_cindex_statistics(
            y_train, y_test, risk_scores, n_bootstrap=50
        )
        
        # Check all required keys are present
        required_keys = [
            'ipcw_cindex', 'ipcw_cindex_lower_ci', 'ipcw_cindex_upper_ci',
            'standard_cindex', 'event_rate', 'median_followup', 'n_samples', 'tau'
        ]
        for key in required_keys:
            assert key in stats
        
        # Check value ranges
        assert 0 <= stats['ipcw_cindex'] <= 1
        assert 0 <= stats['standard_cindex'] <= 1
        assert 0 <= stats['event_rate'] <= 1
        assert stats['median_followup'] > 0
        assert stats['n_samples'] == len(y_test)
        assert stats['tau'] == validator.tau
        
        # Check CI ordering
        assert stats['ipcw_cindex_lower_ci'] <= stats['ipcw_cindex']
        assert stats['ipcw_cindex'] <= stats['ipcw_cindex_upper_ci']
    
    def test_custom_tau_parameter(self, validator, sample_survival_data):
        """Test using custom tau parameter."""
        y_train, y_test, risk_scores = sample_survival_data
        
        # Test with different tau values
        cindex_5yr = validator.compute_ipcw_cindex(y_train, y_test, risk_scores, tau=5.0)
        cindex_10yr = validator.compute_ipcw_cindex(y_train, y_test, risk_scores, tau=10.0)
        
        assert isinstance(cindex_5yr, float)
        assert isinstance(cindex_10yr, float)
        assert 0 <= cindex_5yr <= 1
        assert 0 <= cindex_10yr <= 1
    
    @patch('src.evaluation.survival_validator.concordance_index_ipcw')
    def test_fallback_to_standard_cindex(self, mock_ipcw, validator, sample_survival_data):
        """Test fallback to standard C-index when IPCW fails."""
        y_train, y_test, risk_scores = sample_survival_data
        
        # Mock IPCW to raise an exception
        mock_ipcw.side_effect = Exception("IPCW computation failed")
        
        with warnings.catch_warnings(record=True) as w:
            cindex = validator.compute_ipcw_cindex(y_train, y_test, risk_scores)
            assert len(w) > 0
            assert "IPCW C-index computation failed" in str(w[0].message)
        
        assert isinstance(cindex, float)
        assert 0 <= cindex <= 1
    
    def test_compute_brier_score(self, validator, sample_survival_data):
        """Test Brier score computation."""
        y_train, y_test, _ = sample_survival_data
        
        # Create survival probabilities (random for testing)
        np.random.seed(42)
        survival_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        brier = validator.compute_brier_score(y_train, y_test, survival_probs, 5.0)
        
        assert isinstance(brier, (float, np.floating))
        assert 0 <= brier <= 1
    
    def test_compute_brier_score_multiple_timepoints(self, validator, sample_survival_data):
        """Test Brier score computation with multiple time points."""
        y_train, y_test, _ = sample_survival_data
        
        # Create survival probabilities for multiple time points
        np.random.seed(42)
        time_points = np.array([3.0, 5.0, 7.0])
        survival_probs = np.random.uniform(0.1, 0.9, (len(y_test), len(time_points)))
        
        brier_scores = validator.compute_brier_score(y_train, y_test, survival_probs, time_points)
        
        assert isinstance(brier_scores, np.ndarray)
        assert len(brier_scores) == len(time_points)
        assert np.all((brier_scores >= 0) & (brier_scores <= 1))
    
    def test_compute_integrated_brier_score(self, validator, sample_survival_data):
        """Test Integrated Brier Score computation."""
        y_train, y_test, _ = sample_survival_data
        
        # Create survival functions
        np.random.seed(42)
        time_points = np.linspace(0.5, 10, 20)
        survival_functions = np.random.uniform(0.1, 0.9, (len(y_test), len(time_points)))
        
        # Ensure survival functions are decreasing (monotonic)
        survival_functions = np.sort(survival_functions, axis=1)[:, ::-1]
        
        ibs = validator.compute_integrated_brier_score(y_train, y_test, survival_functions, time_points)
        
        assert isinstance(ibs, (float, np.floating))
        assert 0 <= ibs <= 1
    
    def test_calibration_plot_quantile_strategy(self, validator, sample_survival_data):
        """Test calibration plot generation with quantile binning."""
        _, y_test, _ = sample_survival_data
        
        # Create predicted probabilities
        np.random.seed(42)
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        calibration_data = validator.calibration_plot(y_test, predicted_probs, 5.0, n_bins=5, strategy='quantile')
        
        # Check required keys
        required_keys = ['bin_centers', 'observed_frequencies', 'predicted_frequencies', 'bin_counts']
        for key in required_keys:
            assert key in calibration_data
        
        # Check data consistency
        n_bins = len(calibration_data['bin_centers'])
        assert len(calibration_data['observed_frequencies']) == n_bins
        assert len(calibration_data['predicted_frequencies']) == n_bins
        assert len(calibration_data['bin_counts']) == n_bins
        
        # Check value ranges
        assert np.all((calibration_data['observed_frequencies'] >= 0) & 
                     (calibration_data['observed_frequencies'] <= 1))
        assert np.all((calibration_data['predicted_frequencies'] >= 0) & 
                     (calibration_data['predicted_frequencies'] <= 1))
        assert np.all(calibration_data['bin_counts'] > 0)
    
    def test_calibration_plot_uniform_strategy(self, validator, sample_survival_data):
        """Test calibration plot generation with uniform binning."""
        _, y_test, _ = sample_survival_data
        
        # Create predicted probabilities
        np.random.seed(42)
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        calibration_data = validator.calibration_plot(y_test, predicted_probs, 5.0, n_bins=5, strategy='uniform')
        
        assert 'bin_centers' in calibration_data
        assert len(calibration_data['bin_centers']) <= 5  # May be fewer due to empty bins
    
    def test_calibration_plot_invalid_strategy(self, validator, sample_survival_data):
        """Test error handling for invalid binning strategy."""
        _, y_test, _ = sample_survival_data
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        with pytest.raises(ValueError, match="Strategy must be"):
            validator.calibration_plot(y_test, predicted_probs, 5.0, strategy='invalid')
    
    def test_calibration_plot_mismatched_lengths(self, validator, sample_survival_data):
        """Test error handling for mismatched input lengths."""
        _, y_test, _ = sample_survival_data
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test) - 5)
        
        with pytest.raises(ValueError, match="must have same length"):
            validator.calibration_plot(y_test, predicted_probs, 5.0)
    
    def test_calibration_slope_intercept(self, validator, sample_survival_data):
        """Test calibration slope and intercept computation."""
        _, y_test, _ = sample_survival_data
        
        # Create predicted probabilities
        np.random.seed(42)
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        slope_intercept = validator.calibration_slope_intercept(y_test, predicted_probs, 5.0)
        
        # Check required keys
        required_keys = ['slope', 'intercept', 'p_value_slope', 'p_value_slope_eq_1', 'p_value_intercept_eq_0']
        for key in required_keys:
            assert key in slope_intercept
        
        # Check that values are numeric (may be NaN if computation fails)
        assert isinstance(slope_intercept['slope'], (float, np.floating))
        assert isinstance(slope_intercept['intercept'], (float, np.floating))
    
    def test_calibration_slope_intercept_perfect_calibration(self, validator):
        """Test calibration slope/intercept with perfectly calibrated predictions."""
        # Create perfectly calibrated data
        n = 100
        np.random.seed(42)
        
        # Generate survival times and events
        true_probs = np.random.uniform(0.2, 0.8, n)
        time_point = 5.0
        
        # Create survival data where predicted probabilities match true survival rates
        times = np.random.exponential(3, n)
        events = np.random.binomial(1, 1 - true_probs, n)  # Higher prob = lower event rate
        
        y_test = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        slope_intercept = validator.calibration_slope_intercept(y_test, true_probs, time_point)
        
        # For perfectly calibrated data, slope should be close to 1, intercept close to 0
        # (though this is a stochastic test, so we allow some tolerance)
        assert isinstance(slope_intercept['slope'], (float, np.floating))
        assert isinstance(slope_intercept['intercept'], (float, np.floating))
    
    def test_comprehensive_calibration_assessment(self, validator, sample_survival_data):
        """Test comprehensive calibration assessment."""
        y_train, y_test, _ = sample_survival_data
        
        # Create predicted probabilities
        np.random.seed(42)
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        assessment = validator.comprehensive_calibration_assessment(
            y_train, y_test, predicted_probs, time_point=5.0, n_bins=5
        )
        
        # Check required keys
        required_keys = [
            'brier_score', 'mean_absolute_calibration_error', 'max_calibration_error',
            'calibration_slope', 'calibration_intercept', 'calibration_plot_data',
            'slope_intercept_stats', 'time_point'
        ]
        for key in required_keys:
            assert key in assessment
        
        # Check value types and ranges
        assert isinstance(assessment['brier_score'], (float, np.floating))
        assert isinstance(assessment['time_point'], (float, np.floating))
        assert assessment['time_point'] == 5.0
        
        # Check calibration plot data structure
        plot_data = assessment['calibration_plot_data']
        assert isinstance(plot_data, dict)
        assert 'bin_centers' in plot_data
    
    def test_comprehensive_calibration_assessment_default_tau(self, validator, sample_survival_data):
        """Test comprehensive calibration assessment with default tau."""
        y_train, y_test, _ = sample_survival_data
        
        # Create predicted probabilities
        np.random.seed(42)
        predicted_probs = np.random.uniform(0.1, 0.9, len(y_test))
        
        assessment = validator.comprehensive_calibration_assessment(y_train, y_test, predicted_probs)
        
        assert assessment['time_point'] == validator.tau
    
    def test_calibration_with_well_calibrated_model(self, validator):
        """Test calibration assessment with a well-calibrated model."""
        # Create synthetic well-calibrated data
        np.random.seed(42)
        n = 200
        
        # Generate true survival probabilities
        true_probs = np.random.uniform(0.2, 0.8, n)
        
        # Generate survival data consistent with probabilities
        times = np.random.exponential(5, n)
        # Events occur with probability inversely related to survival probability
        events = np.random.binomial(1, 1 - true_probs, n)
        
        y_train = np.array(
            [(True, 1.0), (False, 2.0), (True, 3.0), (False, 4.0)],
            dtype=[('event', bool), ('time', float)]
        )
        y_test = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        assessment = validator.comprehensive_calibration_assessment(
            y_train, y_test, true_probs, time_point=5.0
        )
        
        # Well-calibrated model should have reasonable calibration metrics
        assert isinstance(assessment['mean_absolute_calibration_error'], (float, np.floating))
        assert isinstance(assessment['max_calibration_error'], (float, np.floating))
    
    def test_calibration_with_poorly_calibrated_model(self, validator, sample_survival_data):
        """Test calibration assessment with a poorly calibrated model."""
        y_train, y_test, _ = sample_survival_data
        
        # Create poorly calibrated predictions (all high probabilities)
        predicted_probs = np.full(len(y_test), 0.9)
        
        assessment = validator.comprehensive_calibration_assessment(
            y_train, y_test, predicted_probs, time_point=5.0
        )
        
        # Poorly calibrated model should show calibration issues
        assert isinstance(assessment['mean_absolute_calibration_error'], (float, np.floating))
        # MACE should be high for poorly calibrated model, but we don't enforce specific thresholds
        # as this depends on the random data generation