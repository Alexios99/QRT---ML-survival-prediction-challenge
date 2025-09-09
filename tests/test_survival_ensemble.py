"""
Unit tests for survival ensemble module.

Tests the SurvivalEnsemble class for weighted ensemble combination,
cross-validation-based weight optimization, and stacking meta-learner approaches.
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock
from sklearn.datasets import make_classification
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest

from src.models.survival_ensemble import SurvivalEnsemble


@pytest.fixture
def sample_survival_data():
    """Create sample survival data for testing."""
    np.random.seed(42)
    n_samples = 100
    n_features = 10
    
    # Generate features
    X, _ = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=5,
        n_redundant=2,
        random_state=42
    )
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    
    # Generate survival data
    times = np.random.exponential(2.0, n_samples)
    events = np.random.binomial(1, 0.7, n_samples)
    
    # Create survival DataFrame
    y_df = pd.DataFrame({
        'OS_YEARS': times,
        'OS_STATUS': events
    })
    
    # Create structured array
    y_structured = np.array(
        [(bool(event), time) for event, time in zip(events, times)],
        dtype=[('OS_STATUS', bool), ('OS_YEARS', float)]
    )
    
    return X_df, y_df, y_structured

@pytest.fixture
def mock_models():
    """Create mock models for testing."""
    # Mock Cox model
    cox_model = Mock(spec=CoxPHSurvivalAnalysis)
    cox_model.predict.return_value = np.random.randn(100)
    cox_model.fit.return_value = cox_model
    cox_model.get_params.return_value = {'alpha': 1.0}
    
    # Mock RSF model
    rsf_model = Mock(spec=RandomSurvivalForest)
    rsf_model.predict.return_value = np.random.randn(100)
    rsf_model.fit.return_value = rsf_model
    rsf_model.get_params.return_value = {'n_estimators': 100}
    
    return {'cox': cox_model, 'rsf': rsf_model}


class TestSurvivalEnsemble:
    """Test cases for SurvivalEnsemble class."""
    
    def test_ensemble_initialization(self):
        """Test ensemble initialization."""
        ensemble = SurvivalEnsemble()
        
        assert ensemble.base_models == {}
        assert ensemble.model_weights == {}
        assert ensemble.meta_learner is None
        assert ensemble.ensemble_type is None
        assert not ensemble.fitted
        assert ensemble.random_state == 42
    
    def test_add_model(self, mock_models):
        """Test adding models to ensemble."""
        ensemble = SurvivalEnsemble()
        
        # Add first model
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        assert len(ensemble.base_models) == 1
        assert 'cox' in ensemble.base_models
        assert ensemble.base_models['cox']['weight'] == 1.0
        
        # Add second model
        ensemble.add_model('rsf', mock_models['rsf'], fitted=False)
        assert len(ensemble.base_models) == 2
        assert 'rsf' in ensemble.base_models
        # Weights should be redistributed equally
        assert ensemble.base_models['cox']['weight'] == 0.5
        assert ensemble.base_models['rsf']['weight'] == 0.5
    
    def test_prepare_survival_data(self, sample_survival_data):
        """Test survival data preparation."""
        X_df, y_df, y_structured = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Test with DataFrame
        X_array, y_prep = ensemble._prepare_survival_data(X_df, y_df)
        assert isinstance(X_array, np.ndarray)
        assert X_array.shape == (100, 10)
        assert y_prep.dtype.names == ('OS_STATUS', 'OS_YEARS')
        
        # Test with structured array
        X_array2, y_prep2 = ensemble._prepare_survival_data(X_df, y_structured)
        np.testing.assert_array_equal(y_prep, y_prep2)
        
        # Test with invalid format
        with pytest.raises(ValueError):
            ensemble._prepare_survival_data(X_df, np.array([1, 2, 3]))
    
    def test_create_stratification_labels(self, sample_survival_data):
        """Test stratification label creation."""
        _, _, y_structured = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        labels = ensemble._create_stratification_labels(y_structured)
        
        assert len(labels) == len(y_structured)
        assert isinstance(labels, np.ndarray)
        # Should have different values for different strata
        assert len(np.unique(labels)) > 1
    
    def test_get_model_predictions(self, mock_models):
        """Test getting predictions from individual models."""
        ensemble = SurvivalEnsemble()
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        
        X = np.random.randn(50, 10)
        # Mock the predict method to return correct size
        mock_models['cox'].predict.return_value = np.random.randn(50)
        
        predictions = ensemble._get_model_predictions('cox', X)
        
        assert len(predictions) == 50
        mock_models['cox'].predict.assert_called_once_with(X)
    
    def test_get_model_predictions_failure(self, mock_models):
        """Test handling of prediction failures."""
        ensemble = SurvivalEnsemble()
        
        # Create model that raises exception
        failing_model = Mock()
        failing_model.predict.side_effect = Exception("Prediction failed")
        ensemble.add_model('failing', failing_model, fitted=True)
        
        X = np.random.randn(50, 10)
        predictions = ensemble._get_model_predictions('failing', X)
        
        # Should return zeros on failure
        np.testing.assert_array_equal(predictions, np.zeros(50))
    
    @patch('src.models.survival_ensemble.concordance_index_ipcw')
    def test_optimize_weights_objective(self, mock_c_index, sample_survival_data):
        """Test weight optimization objective function."""
        _, _, y_structured = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Mock C-index calculation
        mock_c_index.return_value = (0.7, None)
        
        # Create mock CV predictions
        cv_predictions = {
            'model1': np.random.randn(100),
            'model2': np.random.randn(100)
        }
        model_names = ['model1', 'model2']
        
        # Add models to ensemble
        for name in model_names:
            mock_model = Mock()
            ensemble.add_model(name, mock_model, fitted=True)
        
        # Test weight optimization
        ensemble._optimize_weights_objective(cv_predictions, y_structured, model_names)
        
        # Check that weights were updated
        weights = ensemble.get_model_weights()
        assert len(weights) == 2
        assert abs(sum(weights.values()) - 1.0) < 1e-6  # Weights should sum to 1
    
    def test_fit_weighted_ensemble(self, mock_models, sample_survival_data):
        """Test fitting weighted ensemble."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Add models
        ensemble.add_model('cox', mock_models['cox'], fitted=False)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=False)
        
        # Fit ensemble without weight optimization
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='weighted', optimize_weights=False)
        
        assert ensemble.fitted
        assert ensemble.ensemble_type == 'weighted'
        # Models should be fitted
        mock_models['cox'].fit.assert_called_once()
        mock_models['rsf'].fit.assert_called_once()
    
    def test_fit_weighted_ensemble_with_optimization(self, mock_models, sample_survival_data):
        """Test fitting weighted ensemble with weight optimization."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Add models that are already fitted to avoid CV complexity in test
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=True)
        
        # Mock the weight optimization method to avoid complex CV mocking
        with patch.object(ensemble, '_optimize_weights_cv') as mock_optimize:
            # Fit ensemble with weight optimization
            ensemble.fit_ensemble(X_df, y_df, ensemble_type='weighted', optimize_weights=True)
            
            # Verify optimization was called
            mock_optimize.assert_called_once()
        
        assert ensemble.fitted
        assert ensemble.ensemble_type == 'weighted'
    
    @patch('src.models.survival_ensemble.CoxPHSurvivalAnalysis')
    @patch('src.models.survival_ensemble.StandardScaler')
    @patch('src.models.survival_ensemble.StratifiedKFold')
    def test_fit_stacking_ensemble(self, mock_cv, mock_scaler, mock_cox, 
                                 mock_models, sample_survival_data):
        """Test fitting stacking ensemble."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Mock cross-validation
        mock_cv_instance = Mock()
        mock_cv_instance.split.return_value = [
            (np.arange(50), np.arange(50, 100)),
            (np.arange(50, 100), np.arange(50))
        ]
        mock_cv.return_value = mock_cv_instance
        
        # Mock scaler
        mock_scaler_instance = Mock()
        mock_scaler_instance.fit_transform.return_value = np.random.randn(100, 2)
        mock_scaler.return_value = mock_scaler_instance
        
        # Mock Cox meta-learner
        mock_cox_instance = Mock()
        mock_cox.return_value = mock_cox_instance
        
        # Add models
        ensemble.add_model('cox', mock_models['cox'], fitted=False)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=False)
        
        # Fit stacking ensemble
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='stacking')
        
        assert ensemble.fitted
        assert ensemble.ensemble_type == 'stacking'
        assert ensemble.meta_learner is not None
    
    def test_predict_weighted_ensemble(self, mock_models, sample_survival_data):
        """Test predictions from weighted ensemble."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Add models
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=True)
        
        # Set up ensemble
        ensemble.fitted = True
        ensemble.ensemble_type = 'weighted'
        
        # Make predictions
        predictions = ensemble.predict_risk_scores(X_df)
        
        assert len(predictions) == 100
        assert isinstance(predictions, np.ndarray)
    
    def test_predict_stacking_ensemble(self, mock_models, sample_survival_data):
        """Test predictions from stacking ensemble."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Add models
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=True)
        
        # Set up stacking ensemble
        ensemble.fitted = True
        ensemble.ensemble_type = 'stacking'
        
        # Mock meta-learner
        mock_meta_learner = Mock()
        mock_meta_learner.predict.return_value = np.random.randn(100)
        ensemble.meta_learner = mock_meta_learner
        
        # Mock scaler
        mock_scaler = Mock()
        mock_scaler.transform.return_value = np.random.randn(100, 2)
        ensemble.meta_scaler = mock_scaler
        
        # Make predictions
        predictions = ensemble.predict_risk_scores(X_df)
        
        assert len(predictions) == 100
        assert isinstance(predictions, np.ndarray)
    
    def test_predict_unfitted_ensemble(self, sample_survival_data):
        """Test prediction error for unfitted ensemble."""
        X_df, _, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        with pytest.raises(ValueError, match="Ensemble must be fitted"):
            ensemble.predict_risk_scores(X_df)
    
    def test_get_model_weights(self, mock_models):
        """Test getting model weights."""
        ensemble = SurvivalEnsemble()
        
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=True)
        
        weights = ensemble.get_model_weights()
        
        assert len(weights) == 2
        assert 'cox' in weights
        assert 'rsf' in weights
        assert abs(sum(weights.values()) - 1.0) < 1e-6
    
    def test_get_ensemble_summary(self, mock_models):
        """Test getting ensemble summary."""
        ensemble = SurvivalEnsemble()
        
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.fitted = True
        ensemble.ensemble_type = 'weighted'
        
        summary = ensemble.get_ensemble_summary()
        
        assert summary['ensemble_type'] == 'weighted'
        assert summary['n_models'] == 1
        assert summary['fitted'] is True
        assert 'model_weights' in summary
        assert 'cv_scores' in summary
    
    def test_invalid_ensemble_type(self, sample_survival_data):
        """Test error handling for invalid ensemble type."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        mock_model = Mock()
        ensemble.add_model('test', mock_model, fitted=True)
        
        with pytest.raises(ValueError, match="Unknown ensemble type"):
            ensemble.fit_ensemble(X_df, y_df, ensemble_type='invalid')
    
    def test_no_models_error(self, sample_survival_data):
        """Test error when no models are added."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        with pytest.raises(ValueError, match="No base models added"):
            ensemble.fit_ensemble(X_df, y_df)


class TestSurvivalEnsembleIntegration:
    """Integration tests for SurvivalEnsemble with real models."""
    
    @pytest.fixture
    def real_survival_data(self):
        """Create realistic survival data for integration testing."""
        np.random.seed(42)
        n_samples = 200
        n_features = 15
        
        # Generate correlated features
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features) + 0.3 * np.ones((n_features, n_features)),
            size=n_samples
        )
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Generate survival times with feature dependence
        linear_predictor = X[:, :5].sum(axis=1)
        hazard_ratios = np.exp(0.5 * linear_predictor)
        times = np.random.exponential(2.0 / hazard_ratios)
        
        # Generate censoring
        censoring_times = np.random.exponential(3.0, n_samples)
        observed_times = np.minimum(times, censoring_times)
        events = (times <= censoring_times).astype(int)
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events
        })
        
        return X_df, y_df
    
    def test_real_weighted_ensemble(self, real_survival_data):
        """Test weighted ensemble with real Cox and RSF models."""
        X_df, y_df = real_survival_data
        
        # Create real models
        cox_model = CoxPHSurvivalAnalysis(alpha=0.1)
        rsf_model = RandomSurvivalForest(n_estimators=50, random_state=42)
        
        # Create ensemble
        ensemble = SurvivalEnsemble()
        ensemble.add_model('cox', cox_model, fitted=False)
        ensemble.add_model('rsf', rsf_model, fitted=False)
        
        # Fit ensemble
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='weighted', optimize_weights=False)
        
        # Make predictions
        predictions = ensemble.predict_risk_scores(X_df)
        
        assert len(predictions) == len(X_df)
        assert not np.any(np.isnan(predictions))
        assert ensemble.fitted
        
        # Check model weights
        weights = ensemble.get_model_weights()
        assert len(weights) == 2
        assert abs(sum(weights.values()) - 1.0) < 1e-6
    
    def test_real_stacking_ensemble(self, real_survival_data):
        """Test stacking ensemble with real models."""
        X_df, y_df = real_survival_data
        
        # Create real models
        cox_model = CoxPHSurvivalAnalysis(alpha=0.1)
        rsf_model = RandomSurvivalForest(n_estimators=30, random_state=42)
        
        # Create ensemble
        ensemble = SurvivalEnsemble()
        ensemble.add_model('cox', cox_model, fitted=False)
        ensemble.add_model('rsf', rsf_model, fitted=False)
        
        # Fit stacking ensemble
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='stacking')
        
        # Make predictions
        predictions = ensemble.predict_risk_scores(X_df)
        
        assert len(predictions) == len(X_df)
        assert not np.any(np.isnan(predictions))
        assert ensemble.fitted
        assert ensemble.meta_learner is not None
    
    def test_ensemble_summary_real(self, real_survival_data):
        """Test ensemble summary with real models."""
        X_df, y_df = real_survival_data
        
        # Create ensemble with real models
        cox_model = CoxPHSurvivalAnalysis(alpha=0.1)
        ensemble = SurvivalEnsemble()
        ensemble.add_model('cox', cox_model, fitted=False)
        
        # Fit ensemble
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='weighted')
        
        # Get summary
        summary = ensemble.get_ensemble_summary()
        
        assert summary['ensemble_type'] == 'weighted'
        assert summary['n_models'] == 1
        assert summary['fitted'] is True
        assert 'cox' in summary['model_weights']


class TestSurvivalEnsembleUncertainty:
    """Test cases for uncertainty quantification in SurvivalEnsemble."""
    
    @pytest.fixture
    def fitted_ensemble(self, mock_models, sample_survival_data):
        """Create a fitted ensemble for uncertainty testing."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # Add models with different prediction patterns
        mock_models['cox'].predict.return_value = np.random.randn(100)
        mock_models['rsf'].predict.return_value = np.random.randn(100) + 0.5  # Slightly different
        
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('rsf', mock_models['rsf'], fitted=True)
        
        ensemble.fitted = True
        ensemble.ensemble_type = 'weighted'
        
        return ensemble, X_df
    
    def test_predict_with_uncertainty(self, fitted_ensemble):
        """Test prediction with uncertainty intervals."""
        ensemble, X_df = fitted_ensemble
        
        predictions, lower_bounds, upper_bounds = ensemble.predict_with_uncertainty(
            X_df, n_bootstrap=10, confidence_level=0.95
        )
        
        assert len(predictions) == 100
        assert len(lower_bounds) == 100
        assert len(upper_bounds) == 100
        
        # Lower bounds should be less than upper bounds
        assert np.all(lower_bounds <= upper_bounds)
        
        # Predictions should generally be between bounds
        within_bounds = np.sum((predictions >= lower_bounds) & (predictions <= upper_bounds))
        assert within_bounds >= 80  # Allow some flexibility due to randomness
    
    def test_get_prediction_uncertainty(self, fitted_ensemble):
        """Test uncertainty calculation based on model disagreement."""
        ensemble, X_df = fitted_ensemble
        
        uncertainty = ensemble.get_prediction_uncertainty(X_df)
        
        assert len(uncertainty) == 100
        assert np.all(uncertainty >= 0)  # Uncertainty should be non-negative
        assert isinstance(uncertainty, np.ndarray)
    
    def test_detect_prediction_outliers(self, fitted_ensemble):
        """Test outlier detection based on uncertainty."""
        ensemble, X_df = fitted_ensemble
        
        outliers = ensemble.detect_prediction_outliers(X_df, uncertainty_threshold=1.0)
        
        assert len(outliers) == 100
        assert isinstance(outliers, np.ndarray)
        assert outliers.dtype == bool
        
        # Should detect some outliers but not all
        n_outliers = np.sum(outliers)
        assert 0 <= n_outliers <= 50  # Reasonable range
    
    def test_get_confidence_measures(self, fitted_ensemble):
        """Test various confidence measures."""
        ensemble, X_df = fitted_ensemble
        
        confidence_measures = ensemble.get_confidence_measures(X_df)
        
        expected_keys = ['model_agreement', 'weighted_variance', 'prediction_stability', 'ensemble_confidence']
        for key in expected_keys:
            assert key in confidence_measures
            assert len(confidence_measures[key]) == 100
            assert np.all(confidence_measures[key] >= 0)  # Should be non-negative
    
    def test_uncertainty_with_single_model(self, mock_models, sample_survival_data):
        """Test uncertainty quantification with single model."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        mock_models['cox'].predict.return_value = np.random.randn(100)
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.fitted = True
        ensemble.ensemble_type = 'weighted'
        
        # Should handle single model gracefully
        uncertainty = ensemble.get_prediction_uncertainty(X_df)
        assert len(uncertainty) == 100
        assert np.all(uncertainty == 0)  # No disagreement with single model
    
    def test_uncertainty_unfitted_ensemble(self, sample_survival_data):
        """Test uncertainty methods with unfitted ensemble."""
        X_df, _, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        with pytest.raises(ValueError, match="Ensemble must be fitted"):
            ensemble.predict_with_uncertainty(X_df)
        
        with pytest.raises(ValueError, match="Ensemble must be fitted"):
            ensemble.get_prediction_uncertainty(X_df)
        
        with pytest.raises(ValueError, match="Ensemble must be fitted"):
            ensemble.get_confidence_measures(X_df)
    
    def test_uncertainty_with_failed_predictions(self, mock_models, sample_survival_data):
        """Test uncertainty handling when some model predictions fail."""
        X_df, y_df, _ = sample_survival_data
        ensemble = SurvivalEnsemble()
        
        # One working model, one failing model
        mock_models['cox'].predict.return_value = np.random.randn(100)
        failing_model = Mock()
        failing_model.predict.side_effect = Exception("Prediction failed")
        
        ensemble.add_model('cox', mock_models['cox'], fitted=True)
        ensemble.add_model('failing', failing_model, fitted=True)
        ensemble.fitted = True
        ensemble.ensemble_type = 'weighted'
        
        # Should handle failures gracefully
        uncertainty = ensemble.get_prediction_uncertainty(X_df)
        assert len(uncertainty) == 100
        
        confidence_measures = ensemble.get_confidence_measures(X_df)
        assert 'model_agreement' in confidence_measures


class TestSurvivalEnsembleUncertaintyIntegration:
    """Integration tests for uncertainty quantification with real models."""
    
    def test_real_uncertainty_quantification(self):
        """Test uncertainty quantification with real models."""
        np.random.seed(42)
        n_samples = 150
        n_features = 10
        
        # Generate realistic survival data
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features) + 0.2 * np.ones((n_features, n_features)),
            size=n_samples
        )
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Generate survival times
        linear_predictor = X[:, :3].sum(axis=1)
        hazard_ratios = np.exp(0.3 * linear_predictor)
        times = np.random.exponential(2.0 / hazard_ratios)
        
        # Generate censoring
        censoring_times = np.random.exponential(3.0, n_samples)
        observed_times = np.minimum(times, censoring_times)
        events = (times <= censoring_times).astype(int)
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events
        })
        
        # Create ensemble with real models
        cox_model = CoxPHSurvivalAnalysis(alpha=0.1)
        rsf_model = RandomSurvivalForest(n_estimators=30, random_state=42)
        
        ensemble = SurvivalEnsemble()
        ensemble.add_model('cox', cox_model, fitted=False)
        ensemble.add_model('rsf', rsf_model, fitted=False)
        
        # Fit ensemble
        ensemble.fit_ensemble(X_df, y_df, ensemble_type='weighted')
        
        # Test uncertainty quantification
        predictions, lower_bounds, upper_bounds = ensemble.predict_with_uncertainty(
            X_df, n_bootstrap=20, confidence_level=0.90
        )
        
        assert len(predictions) == n_samples
        assert np.all(lower_bounds <= upper_bounds)
        
        # Test other uncertainty measures
        uncertainty = ensemble.get_prediction_uncertainty(X_df)
        assert len(uncertainty) == n_samples
        assert np.all(uncertainty >= 0)
        
        outliers = ensemble.detect_prediction_outliers(X_df)
        assert len(outliers) == n_samples
        
        confidence_measures = ensemble.get_confidence_measures(X_df)
        assert len(confidence_measures) == 4
        
        # All measures should have correct length
        for measure in confidence_measures.values():
            assert len(measure) == n_samples