"""
Tests for the model reporting module.

This module tests the ModelReporter class functionality including
performance evaluation, calibration assessment, and visualization generation.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import json

from src.reporting.model_reporter import ModelReporter


class TestModelReporter:
    """Test model reporting functionality."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_survival_data(self):
        """Create mock survival data."""
        n_samples = 100
        
        # Create structured survival array
        times = np.random.exponential(2.0, n_samples)
        events = np.random.binomial(1, 0.6, n_samples).astype(bool)
        
        y_test = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('OS_STATUS', bool), ('OS_YEARS', float)]
        )
        
        X_test = np.random.randn(n_samples, 20)
        
        return X_test, y_test
    
    @pytest.fixture
    def mock_models(self):
        """Create mock models for testing."""
        # Cox model mock
        cox_model = Mock()
        cox_model.predict_risk_scores.return_value = np.random.rand(100)
        cox_model.coef_ = np.random.randn(20)
        
        # RSF model mock
        rsf_model = Mock()
        rsf_model.predict_risk_scores.return_value = np.random.rand(100)
        rsf_model.feature_importances_ = np.random.rand(20)
        
        # Ensemble model mock
        ensemble_model = Mock()
        ensemble_model.predict_risk_scores.return_value = np.random.rand(100)
        ensemble_model.models_ = [cox_model, rsf_model]
        
        # Mock model without feature importance
        simple_model = Mock()
        simple_model.predict_risk_scores.return_value = np.random.rand(100)
        
        return {
            'cox': cox_model,
            'rsf': rsf_model,
            'ensemble': ensemble_model,
            'simple': simple_model
        }
    
    def test_reporter_initialization(self, temp_dir):
        """Test reporter initialization."""
        reporter = ModelReporter(output_dir=str(temp_dir))
        
        assert reporter.output_dir == temp_dir
        assert reporter.tau == 7.0
        assert reporter.validator is not None
        assert temp_dir.exists()
    
    @patch('src.reporting.model_reporter.SurvivalValidator')
    def test_performance_evaluation(self, mock_validator_class, temp_dir, mock_models, mock_survival_data):
        """Test model performance evaluation."""
        # Setup mock validator
        mock_validator = Mock()
        mock_validator_class.return_value = mock_validator
        mock_validator.compute_ipcw_cindex.return_value = 0.65
        
        X_test, y_test = mock_survival_data
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        results = reporter._evaluate_model_performance(mock_models, X_test, y_test)
        
        # Check results structure
        assert 'cox' in results
        assert 'rsf' in results
        assert 'ensemble' in results
        
        # Check performance metrics
        for model_name in results:
            assert 'c_index' in results[model_name]
            assert 'risk_score_stats' in results[model_name]
            assert results[model_name]['c_index'] == 0.65
    
    @patch('src.reporting.model_reporter.SurvivalValidator')
    def test_calibration_assessment(self, mock_validator_class, temp_dir, mock_models, mock_survival_data):
        """Test model calibration assessment."""
        # Setup mock validator
        mock_validator = Mock()
        mock_validator_class.return_value = mock_validator
        mock_calibration_result = {
            'predicted_probs': np.linspace(0, 1, 10),
            'observed_probs': np.linspace(0, 1, 10) + np.random.normal(0, 0.1, 10),
            'calibration_slope': 0.95,
            'calibration_intercept': 0.02
        }
        mock_validator.calibration_plot.return_value = mock_calibration_result
        
        X_test, y_test = mock_survival_data
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        results = reporter._assess_calibration(mock_models, X_test, y_test)
        
        # Check results structure
        assert 'cox' in results
        assert 'rsf' in results
        assert 'ensemble' in results
        
        # Check calibration data
        for model_name in results:
            assert 'predicted_probs' in results[model_name]
            assert 'observed_probs' in results[model_name]
    
    def test_feature_importance_analysis(self, temp_dir, mock_models):
        """Test feature importance analysis."""
        feature_names = [f'feature_{i}' for i in range(20)]
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        results = reporter._analyze_feature_importance(mock_models, feature_names)
        
        # Check results structure
        assert 'cox' in results
        assert 'rsf' in results
        assert 'ensemble' in results
        assert 'simple' in results
        
        # Check feature importance data for RSF (has feature_importances_)
        assert 'top_10_features' in results['rsf']
        assert 'all_features' in results['rsf']
        assert 'importance_stats' in results['rsf']
        
        # Check Cox model (uses coef_)
        assert 'top_10_features' in results['cox']
        
        # Check ensemble model (averages importance)
        assert 'top_10_features' in results['ensemble']
        
        # Check simple model (no importance available)
        assert 'message' in results['simple']
    
    def test_survival_curve_analysis(self, temp_dir, mock_models, mock_survival_data):
        """Test survival curve analysis."""
        X_test, y_test = mock_survival_data
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        results = reporter._analyze_survival_curves(mock_models, X_test, y_test)
        
        # Check overall survival statistics
        assert 'overall_survival' in results
        overall = results['overall_survival']
        assert 'median_followup' in overall
        assert 'event_rate' in overall
        assert 'n_events' in overall
        assert 'n_censored' in overall
        
        # Check model-specific results
        for model_name in ['cox', 'rsf', 'ensemble', 'simple']:
            assert model_name in results
            assert 'risk_stratification' in results[model_name]
            assert 'risk_score_range' in results[model_name]
    
    def test_cv_results_summary(self, temp_dir):
        """Test cross-validation results summarization."""
        cv_results = {
            'cox': {
                'cv_scores': [0.62, 0.65, 0.68, 0.63, 0.66],
                'confidence_interval': (0.60, 0.70)
            },
            'rsf': {
                'cv_scores': [0.68, 0.71, 0.69, 0.67, 0.70]
            }
        }
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        summary = reporter._summarize_cv_results(cv_results)
        
        # Check summary structure
        assert 'cox' in summary
        assert 'rsf' in summary
        
        # Check Cox results
        cox_summary = summary['cox']
        assert 'mean_cv_score' in cox_summary
        assert 'std_cv_score' in cox_summary
        assert 'confidence_interval' in cox_summary
        assert cox_summary['n_folds'] == 5
        
        # Check RSF results
        rsf_summary = summary['rsf']
        assert 'mean_cv_score' in rsf_summary
        assert rsf_summary['n_folds'] == 5
    
    @patch('matplotlib.pyplot.savefig')
    @patch('matplotlib.pyplot.close')
    def test_visualization_creation(self, mock_close, mock_savefig, temp_dir, mock_models, mock_survival_data):
        """Test visualization creation."""
        X_test, y_test = mock_survival_data
        feature_names = [f'feature_{i}' for i in range(20)]
        cv_results = {
            'cox': {'cv_scores': [0.62, 0.65, 0.68]},
            'rsf': {'cv_scores': [0.68, 0.71, 0.69]}
        }
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        
        # Mock validator methods
        with patch.object(reporter.validator, 'compute_ipcw_cindex', return_value=0.65), \
             patch.object(reporter.validator, 'calibration_plot', return_value={'predicted_probs': np.linspace(0, 1, 10), 'observed_probs': np.linspace(0, 1, 10)}):
            
            reporter._create_all_visualizations(mock_models, X_test, y_test, feature_names, cv_results)
        
        # Check that savefig was called for each plot type
        expected_plots = [
            'performance_comparison.png',
            'calibration_curves.png', 
            'survival_curves_by_risk.png',
            'feature_importance.png',
            'cv_results.png',
            'risk_score_distributions.png'
        ]
        
        assert mock_savefig.call_count == len(expected_plots)
    
    @patch('src.reporting.model_reporter.SurvivalValidator')
    def test_comprehensive_report_generation(self, mock_validator_class, temp_dir, mock_models, mock_survival_data):
        """Test comprehensive report generation."""
        # Setup mock validator
        mock_validator = Mock()
        mock_validator_class.return_value = mock_validator
        mock_validator.compute_ipcw_cindex.return_value = 0.65
        mock_validator.calibration_plot.return_value = {
            'predicted_probs': np.linspace(0, 1, 10),
            'observed_probs': np.linspace(0, 1, 10)
        }
        
        X_test, y_test = mock_survival_data
        feature_names = [f'feature_{i}' for i in range(20)]
        cv_results = {
            'cox': {'cv_scores': [0.62, 0.65, 0.68]},
            'rsf': {'cv_scores': [0.68, 0.71, 0.69]}
        }
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        
        with patch('matplotlib.pyplot.savefig'), \
             patch('matplotlib.pyplot.close'):
            
            results = reporter.generate_comprehensive_report(
                models=mock_models,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
                cv_results=cv_results
            )
        
        # Check report structure
        assert 'generation_time' in results
        assert 'evaluation_horizon' in results
        assert 'performance' in results
        assert 'calibration' in results
        assert 'feature_importance' in results
        assert 'survival_analysis' in results
        assert 'cross_validation' in results
        
        # Check files were created
        report_file = temp_dir / "comprehensive_model_report.json"
        summary_file = temp_dir / "model_validation_summary.txt"
        
        assert report_file.exists()
        assert summary_file.exists()
        
        # Check report content
        with open(report_file, 'r') as f:
            saved_results = json.load(f)
        
        assert saved_results['evaluation_horizon'] == 7.0
        assert 'cox' in saved_results['performance']
    
    def test_text_summary_generation(self, temp_dir):
        """Test text summary generation."""
        mock_results = {
            'generation_time': '2024-01-01T12:00:00',
            'evaluation_horizon': 7.0,
            'n_test_samples': 100,
            'n_features': 20,
            'performance': {
                'cox': {'c_index': 0.65, 'brier_score': 0.15},
                'rsf': {'c_index': 0.68, 'brier_score': 0.14}
            },
            'cross_validation': {
                'cox': {'mean_cv_score': 0.64, 'std_cv_score': 0.02},
                'rsf': {'mean_cv_score': 0.67, 'std_cv_score': 0.03}
            },
            'feature_importance': {
                'rsf': {
                    'top_10_features': [
                        {'feature': 'feature_1', 'importance': 0.15},
                        {'feature': 'feature_2', 'importance': 0.12}
                    ]
                }
            },
            'survival_analysis': {
                'overall_survival': {
                    'event_rate': 0.6,
                    'median_followup': 3.5,
                    'n_events': 60,
                    'n_censored': 40
                }
            }
        }
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        summary_path = temp_dir / "test_summary.txt"
        
        reporter._generate_text_summary(mock_results, summary_path)
        
        # Check file was created
        assert summary_path.exists()
        
        # Check content
        with open(summary_path, 'r') as f:
            content = f.read()
        
        assert "MODEL VALIDATION SUMMARY" in content
        assert "C-index = 0.6500" in content
        assert "Event Rate: 60.0%" in content
        assert "feature_1: 0.1500" in content
    
    def test_error_handling(self, temp_dir, mock_survival_data):
        """Test error handling in reporter methods."""
        X_test, y_test = mock_survival_data
        
        # Create models that will raise errors
        error_models = {
            'error_model': Mock()
        }
        error_models['error_model'].predict_risk_scores.side_effect = Exception("Prediction error")
        
        reporter = ModelReporter(output_dir=str(temp_dir))
        
        # Test performance evaluation with errors
        results = reporter._evaluate_model_performance(error_models, X_test, y_test)
        assert 'error_model' in results
        assert 'error' in results['error_model']
        
        # Test calibration assessment with errors
        results = reporter._assess_calibration(error_models, X_test, y_test)
        assert 'error_model' in results
        assert 'error' in results['error_model']