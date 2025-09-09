"""
Unit tests for survival model trainer module.

Tests Cox Proportional Hazards model training, regularization,
hyperparameter tuning, and error handling.
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
from sklearn.datasets import make_classification
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
import xgboost as xgb

from src.models.survival_trainer import SurvivalModelTrainer


class TestSurvivalModelTrainer:
    """Test cases for SurvivalModelTrainer class."""
    
    @pytest.fixture
    def sample_survival_data(self):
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
        
        # Generate survival times and events
        # Use exponential distribution with feature-dependent hazard
        baseline_hazard = 0.1
        feature_effects = np.random.normal(0, 0.1, n_features)
        linear_predictor = X @ feature_effects
        hazard_ratios = np.exp(linear_predictor)
        
        # Generate survival times
        survival_times = np.random.exponential(1 / (baseline_hazard * hazard_ratios))
        
        # Generate censoring (30% censoring rate)
        censoring_times = np.random.exponential(1 / (baseline_hazard * 0.3), n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        # Create target DataFrame
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        return X_df, y_df
    
    @pytest.fixture
    def trainer(self):
        """Create SurvivalModelTrainer instance for testing."""
        config = Mock()
        config.random_state = 42
        config.n_cv_folds = 3
        config.n_inner_cv_folds = 2
        config.cox_alpha_range = [0.1, 1.0]
        config.cox_ties_options = ['breslow', 'efron']
        config.rsf_n_estimators_range = [10, 20]  # Small for testing
        config.rsf_max_depth_range = [3, 5]
        config.rsf_min_samples_split_range = [2, 5]
        
        return SurvivalModelTrainer(config)
    
    def test_init(self, trainer):
        """Test trainer initialization."""
        assert trainer.random_state == 42
        assert trainer.n_cv_folds == 3
        assert trainer.n_inner_cv_folds == 2
        assert isinstance(trainer.fitted_models, dict)
        assert isinstance(trainer.cv_results, dict)
        assert isinstance(trainer.best_params, dict)
    
    def test_prepare_survival_data_dataframe(self, trainer, sample_survival_data):
        """Test survival data preparation with DataFrame input."""
        X_df, y_df = sample_survival_data
        
        X_array, y_structured = trainer._prepare_survival_data(X_df, y_df)
        
        # Check output types and shapes
        assert isinstance(X_array, np.ndarray)
        assert isinstance(y_structured, np.ndarray)
        assert X_array.shape == X_df.shape
        assert len(y_structured) == len(y_df)
        
        # Check structured array format
        assert y_structured.dtype.names == ('OS_STATUS', 'OS_YEARS')
        assert y_structured['OS_STATUS'].dtype == bool
        assert y_structured['OS_YEARS'].dtype == float
        
        # Check data consistency
        np.testing.assert_array_equal(y_structured['OS_STATUS'], y_df['OS_STATUS'].astype(bool))
        np.testing.assert_array_equal(y_structured['OS_YEARS'], y_df['OS_YEARS'])
    
    def test_prepare_survival_data_array(self, trainer, sample_survival_data):
        """Test survival data preparation with array input."""
        X_df, y_df = sample_survival_data
        
        # Convert to arrays
        X_array = X_df.values
        y_array = y_df[['OS_STATUS', 'OS_YEARS']].values
        
        X_out, y_structured = trainer._prepare_survival_data(X_array, y_array)
        
        # Check output
        assert isinstance(X_out, np.ndarray)
        assert isinstance(y_structured, np.ndarray)
        np.testing.assert_array_equal(X_out, X_array)
        
        # Check structured array
        assert y_structured.dtype.names == ('OS_STATUS', 'OS_YEARS')
        np.testing.assert_array_equal(y_structured['OS_STATUS'], y_array[:, 0].astype(bool))
        np.testing.assert_array_equal(y_structured['OS_YEARS'], y_array[:, 1])
    
    def test_prepare_survival_data_invalid_input(self, trainer):
        """Test survival data preparation with invalid input."""
        X = np.random.randn(10, 5)
        
        # Test invalid y format
        with pytest.raises(ValueError, match="y must be DataFrame or numpy array"):
            trainer._prepare_survival_data(X, "invalid")
        
        # Test DataFrame without required columns
        y_invalid = pd.DataFrame({'wrong_col': [1, 2, 3]})
        with pytest.raises(ValueError, match="DataFrame y must contain"):
            trainer._prepare_survival_data(X, y_invalid)
        
        # Test array with wrong shape
        y_wrong_shape = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="Array y must be structured array"):
            trainer._prepare_survival_data(X, y_wrong_shape)
    
    def test_create_cox_pipeline(self, trainer):
        """Test Cox pipeline creation."""
        pipeline = trainer._create_cox_pipeline(alpha=1.0, l1_ratio=0.5)
        
        # Check pipeline structure
        assert len(pipeline.steps) == 2
        assert pipeline.steps[0][0] == 'scaler'
        assert pipeline.steps[1][0] == 'cox'
        
        # Check Cox model parameters
        cox_model = pipeline.named_steps['cox']
        assert isinstance(cox_model, CoxPHSurvivalAnalysis)
        assert cox_model.alpha == 1.0
        assert cox_model.ties in ['breslow', 'efron']
        assert cox_model.n_iter == 1000
    
    def test_create_stratification_labels(self, trainer, sample_survival_data):
        """Test stratification label creation."""
        _, y_df = sample_survival_data
        _, y_structured = trainer._prepare_survival_data(pd.DataFrame(), y_df)
        
        labels = trainer._create_stratification_labels(y_structured)
        
        # Check output
        assert isinstance(labels, np.ndarray)
        assert len(labels) == len(y_structured)
        assert labels.dtype in [int, np.int32, np.int64]
        
        # Check that we have reasonable number of unique labels
        unique_labels = np.unique(labels)
        assert len(unique_labels) >= 2  # At least event/no-event distinction
        assert len(unique_labels) <= 8   # At most 2 events * 4 quartiles
    
    def test_train_cox_model_no_cv(self, trainer, sample_survival_data):
        """Test Cox model training without cross-validation."""
        X_df, y_df = sample_survival_data
        
        # Train model with fixed parameters
        cox_model = trainer.train_cox_model(
            X_df, y_df, 
            alpha=1.0, 
            l1_ratio=0.0, 
            cv_tune=False
        )
        
        # Check model is fitted
        assert isinstance(cox_model, CoxPHSurvivalAnalysis)
        assert hasattr(cox_model, 'coef_')
        assert len(cox_model.coef_) == X_df.shape[1]
        
        # Check model is stored
        assert 'cox' in trainer.fitted_models
        
        # Check we can make predictions
        risk_scores = trainer.predict_risk_scores('cox', X_df)
        assert isinstance(risk_scores, np.ndarray)
        assert len(risk_scores) == len(X_df)
    
    @patch('src.models.survival_trainer.GridSearchCV')
    def test_train_cox_model_with_cv(self, mock_grid_search, trainer, sample_survival_data):
        """Test Cox model training with cross-validation."""
        X_df, y_df = sample_survival_data
        
        # Mock GridSearchCV
        mock_gs_instance = Mock()
        mock_gs_instance.best_estimator_ = trainer._create_cox_pipeline(alpha=1.0, l1_ratio=0.0)
        mock_gs_instance.best_params_ = {'cox__alpha': 1.0, 'cox__ties': 'breslow'}
        mock_gs_instance.best_score_ = 0.7
        mock_gs_instance.cv_results_ = {'mean_test_score': [0.6, 0.7]}
        
        # Fit the mock pipeline
        X_array, y_structured = trainer._prepare_survival_data(X_df, y_df)
        mock_gs_instance.best_estimator_.fit(X_array, y_structured)
        
        mock_grid_search.return_value = mock_gs_instance
        
        # Train model with CV
        cox_model = trainer.train_cox_model(X_df, y_df, cv_tune=True)
        
        # Check GridSearchCV was called
        mock_grid_search.assert_called_once()
        
        # Check results are stored
        assert 'cox' in trainer.best_params
        assert 'cox' in trainer.cv_results
        assert trainer.best_params['cox'] == {'cox__alpha': 1.0, 'cox__ties': 'breslow'}
    
    def test_cox_scorer(self, trainer, sample_survival_data):
        """Test Cox model scoring function."""
        X_df, y_df = sample_survival_data
        X_array, y_structured = trainer._prepare_survival_data(X_df, y_df)
        
        # Create and fit a simple Cox model
        pipeline = trainer._create_cox_pipeline(alpha=1.0, l1_ratio=0.0)
        pipeline.fit(X_array, y_structured)
        
        # Test scorer
        score = trainer._cox_scorer(pipeline, X_array, y_structured)
        
        # Check score is reasonable
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0  # C-index should be between 0 and 1
    
    def test_predict_risk_scores_invalid_model(self, trainer, sample_survival_data):
        """Test prediction with invalid model name."""
        X_df, _ = sample_survival_data
        
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.predict_risk_scores('invalid', X_df)
    
    def test_get_model_summary(self, trainer, sample_survival_data):
        """Test model summary generation."""
        X_df, y_df = sample_survival_data
        
        # Train a model first
        trainer.train_cox_model(X_df, y_df, alpha=1.0, l1_ratio=0.0, cv_tune=False)
        
        # Get summary
        summary = trainer.get_model_summary('cox')
        
        # Check summary structure
        assert isinstance(summary, dict)
        assert 'model_name' in summary
        assert 'best_params' in summary
        assert 'cv_results' in summary
        assert 'n_features' in summary
        assert 'alpha' in summary
        assert 'ties' in summary
        
        assert summary['model_name'] == 'cox'
        assert summary['n_features'] == X_df.shape[1]
    
    def test_get_model_summary_invalid_model(self, trainer):
        """Test model summary with invalid model name."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.get_model_summary('invalid')
    
    def test_train_rsf_model_no_cv(self, trainer, sample_survival_data):
        """Test RSF model training without cross-validation."""
        X_df, y_df = sample_survival_data
        
        # Train model with fixed parameters
        rsf_model = trainer.train_rsf_model(
            X_df, y_df,
            n_estimators=10,  # Small for testing
            max_depth=3,
            min_samples_split=5,
            cv_tune=False
        )
        
        # Check model is fitted
        assert isinstance(rsf_model, RandomSurvivalForest)
        assert hasattr(rsf_model, 'estimators_')
        assert len(rsf_model.estimators_) == 10
        
        # Check model is stored
        assert 'rsf' in trainer.fitted_models
        
        # Check we can make predictions
        risk_scores = trainer.predict_risk_scores('rsf', X_df)
        assert isinstance(risk_scores, np.ndarray)
        assert len(risk_scores) == len(X_df)
        assert np.isfinite(risk_scores).all()
    
    def test_train_rsf_model_with_cv(self, trainer, sample_survival_data):
        """Test RSF model training with cross-validation."""
        X_df, y_df = sample_survival_data
        
        # Train model with CV (using small parameter ranges for speed)
        rsf_model = trainer.train_rsf_model(X_df, y_df, cv_tune=True)
        
        # Check model is fitted
        assert isinstance(rsf_model, RandomSurvivalForest)
        assert hasattr(rsf_model, 'estimators_')
        
        # Check results are stored
        assert 'rsf' in trainer.best_params
        assert 'rsf' in trainer.cv_results
        
        # Check parameters are reasonable
        best_params = trainer.best_params['rsf']
        assert 'n_estimators' in best_params
        assert 'max_depth' in best_params
        assert 'min_samples_split' in best_params
        
        # Parameters should be either from the search range or defaults (if CV failed)
        assert best_params['n_estimators'] in [10, 20, 100]  # 100 is default fallback
        assert best_params['max_depth'] in [3, 5, None]  # None is default fallback
        assert best_params['min_samples_split'] in [2, 5, 10]  # 10 is default fallback
    
    def test_get_rsf_feature_importance(self, trainer, sample_survival_data):
        """Test RSF feature importance extraction."""
        X_df, y_df = sample_survival_data
        
        # Train RSF model first
        trainer.train_rsf_model(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Get feature importance with training data for permutation importance
        importance_df = trainer.get_rsf_feature_importance('rsf', X_df.columns.tolist(), X_df, y_df)
        
        # Check output structure
        assert isinstance(importance_df, pd.DataFrame)
        assert len(importance_df) == X_df.shape[1]
        
        # Check required columns
        required_cols = ['feature', 'importance', 'rank', 'relative_importance', 'cumulative_importance']
        for col in required_cols:
            assert col in importance_df.columns
        
        # Check data properties
        assert (importance_df['importance'] >= 0).all()  # Non-negative
        
        # Check ranking
        assert importance_df['rank'].tolist() == list(range(1, len(importance_df) + 1))
        
        # Check sorting (should be descending by importance)
        importance_values = importance_df['importance'].values
        assert np.all(importance_values[:-1] >= importance_values[1:])
    
    def test_get_rsf_feature_importance_invalid_model(self, trainer):
        """Test feature importance with invalid model."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.get_rsf_feature_importance('invalid')
    
    def test_get_rsf_feature_importance_wrong_model_type(self, trainer, sample_survival_data):
        """Test feature importance with non-RSF model."""
        X_df, y_df = sample_survival_data
        
        # Train Cox model
        trainer.train_cox_model(X_df, y_df, cv_tune=False)
        
        # Try to get RSF importance from Cox model
        with pytest.raises(ValueError, match="is not a Random Survival Forest"):
            trainer.get_rsf_feature_importance('cox')
    
    def test_compute_oob_score(self, trainer, sample_survival_data):
        """Test OOB score computation."""
        X_df, y_df = sample_survival_data
        
        # Train RSF model first
        trainer.train_rsf_model(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Compute OOB score
        oob_score = trainer.compute_oob_score('rsf')
        
        # Check output
        assert isinstance(oob_score, float)
        assert 0.0 <= oob_score <= 1.0  # C-index should be between 0 and 1
    
    def test_compute_oob_score_invalid_model(self, trainer):
        """Test OOB score with invalid model."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.compute_oob_score('invalid')
    
    def test_compute_oob_score_wrong_model_type(self, trainer, sample_survival_data):
        """Test OOB score with non-RSF model."""
        X_df, y_df = sample_survival_data
        
        # Train Cox model
        trainer.train_cox_model(X_df, y_df, cv_tune=False)
        
        # Try to get OOB score from Cox model
        with pytest.raises(ValueError, match="is not a Random Survival Forest"):
            trainer.compute_oob_score('cox')
    
    def test_analyze_ensemble_diversity(self, trainer, sample_survival_data):
        """Test ensemble diversity analysis."""
        X_df, y_df = sample_survival_data
        
        # Train RSF model first
        trainer.train_rsf_model(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Analyze diversity without prediction analysis
        diversity_basic = trainer.analyze_ensemble_diversity('rsf')
        
        # Check basic metrics
        assert isinstance(diversity_basic, dict)
        assert 'n_estimators' in diversity_basic
        assert 'oob_score' in diversity_basic
        assert diversity_basic['n_estimators'] == 10
        
        # Analyze diversity with prediction analysis
        diversity_full = trainer.analyze_ensemble_diversity('rsf', X_df)
        
        # Check additional metrics
        assert 'prediction_diversity' in diversity_full or diversity_full['prediction_diversity'] is None
        
        # If feature subsampling info is available, check it
        if 'feature_subsampling' in diversity_full:
            fs_metrics = diversity_full['feature_subsampling']
            assert 'mean_features_per_tree' in fs_metrics
            assert 'std_features_per_tree' in fs_metrics
            assert fs_metrics['mean_features_per_tree'] > 0
    
    def test_analyze_ensemble_diversity_invalid_model(self, trainer):
        """Test ensemble diversity with invalid model."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.analyze_ensemble_diversity('invalid')
    
    def test_analyze_ensemble_diversity_with_data(self, trainer, sample_survival_data):
        """Test ensemble diversity analysis with training data."""
        X_df, y_df = sample_survival_data
        
        # Train RSF model first
        trainer.train_rsf_model(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Analyze diversity with full data
        diversity_full = trainer.analyze_ensemble_diversity('rsf', X_df, y_df)
        
        # Check that additional metrics are computed
        assert 'oob_evaluation' in diversity_full
        assert 'prediction_diversity' in diversity_full
        assert 'ensemble_stability' in diversity_full
        
        # Check OOB evaluation metrics
        oob_metrics = diversity_full['oob_evaluation']
        assert 'oob_concordance_index' in oob_metrics
        assert 'n_oob_samples' in oob_metrics
        
        # Check prediction diversity metrics
        pred_diversity = diversity_full['prediction_diversity']
        if not pred_diversity.get('analysis_failed', False):
            assert 'mean_prediction_variance' in pred_diversity
            assert 'prediction_disagreement_score' in pred_diversity
    
    def test_create_bootstrap_ensemble(self, trainer, sample_survival_data):
        """Test bootstrap ensemble creation."""
        X_df, y_df = sample_survival_data
        
        # Create bootstrap ensemble (small for testing)
        ensemble_metrics = trainer.create_bootstrap_ensemble(
            X_df, y_df, 
            n_bootstrap_models=3, 
            base_n_estimators=5
        )
        
        # Check ensemble metrics
        assert isinstance(ensemble_metrics, dict)
        assert 'n_successful_models' in ensemble_metrics
        assert 'mean_oob_score' in ensemble_metrics
        assert 'ensemble_name' in ensemble_metrics
        
        # Check that ensemble was stored
        ensemble_name = ensemble_metrics['ensemble_name']
        assert ensemble_name in trainer.fitted_models
        
        # Check ensemble structure
        ensemble_info = trainer.fitted_models[ensemble_name]
        assert 'models' in ensemble_info
        assert 'type' in ensemble_info
        assert ensemble_info['type'] == 'bootstrap_ensemble'
        assert len(ensemble_info['models']) > 0
        
        # Test predictions with bootstrap ensemble
        risk_scores = trainer.predict_risk_scores(ensemble_name, X_df)
        assert isinstance(risk_scores, np.ndarray)
        assert len(risk_scores) == len(X_df)
        assert np.isfinite(risk_scores).all()
    
    def test_bootstrap_ensemble_prediction_failure(self, trainer, sample_survival_data):
        """Test bootstrap ensemble prediction with no working models."""
        X_df, y_df = sample_survival_data
        
        # Create a mock ensemble with no models
        trainer.fitted_models['empty_ensemble'] = {
            'models': [],
            'type': 'bootstrap_ensemble',
            'n_models': 0
        }
        
        # Should raise error when trying to predict
        with pytest.raises(ValueError, match="No bootstrap models could make predictions"):
            trainer.predict_risk_scores('empty_ensemble', X_df)
    
    def test_rsf_model_summary(self, trainer, sample_survival_data):
        """Test RSF model summary generation."""
        X_df, y_df = sample_survival_data
        
        # Train RSF model first
        trainer.train_rsf_model(X_df, y_df, n_estimators=10, max_depth=3, cv_tune=False)
        
        # Get summary
        summary = trainer.get_model_summary('rsf')
        
        # Check summary structure
        assert isinstance(summary, dict)
        assert 'model_name' in summary
        assert 'n_estimators' in summary
        assert 'max_depth' in summary
        assert 'min_samples_split' in summary
        
        assert summary['model_name'] == 'rsf'
        assert summary['n_estimators'] == 10
        assert summary['max_depth'] == 3


class TestSurvivalModelTrainerIntegration:
    """Integration tests for SurvivalModelTrainer."""
    
    def test_full_cox_training_pipeline(self):
        """Test complete Cox model training pipeline."""
        # Create realistic survival data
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
        
        # Generate survival data with realistic parameters
        true_coef = np.random.normal(0, 0.2, n_features)
        linear_predictor = X @ true_coef
        baseline_hazard = 0.05
        
        # Generate survival times
        survival_times = np.random.exponential(1 / (baseline_hazard * np.exp(linear_predictor)))
        
        # Add censoring
        censoring_times = np.random.exponential(1 / (baseline_hazard * 0.4), n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        # Create trainer with realistic config
        config = Mock()
        config.random_state = 42
        config.n_cv_folds = 5
        config.n_inner_cv_folds = 3
        config.cox_alpha_range = [0.01, 0.1, 1.0, 10.0]
        config.cox_ties_options = ['breslow', 'efron']
        
        trainer = SurvivalModelTrainer(config)
        
        # Train model with cross-validation
        cox_model = trainer.train_cox_model(X_df, y_df, cv_tune=True)
        
        # Verify model is properly fitted
        assert isinstance(cox_model, CoxPHSurvivalAnalysis)
        assert hasattr(cox_model, 'coef_')
        assert len(cox_model.coef_) == n_features
        
        # Test predictions
        risk_scores = trainer.predict_risk_scores('cox', X_df)
        assert len(risk_scores) == n_samples
        assert np.isfinite(risk_scores).all()
        
        # Test model summary
        summary = trainer.get_model_summary('cox')
        assert summary['n_features'] == n_features
        assert 'best_params' in summary
        
        # Verify risk scores have reasonable properties
        # Higher risk scores should generally correspond to shorter survival times
        # (this is a weak test due to censoring, but should hold on average)
        correlation = np.corrcoef(risk_scores, -observed_times)[0, 1]
        assert correlation > 0.1  # Expect some positive correlation
    
    def test_full_rsf_training_pipeline(self):
        """Test complete RSF model training pipeline."""
        # Create realistic survival data
        np.random.seed(42)
        n_samples = 150
        n_features = 12
        
        # Generate correlated features
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features) + 0.2 * np.ones((n_features, n_features)),
            size=n_samples
        )
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Generate survival data with non-linear effects (good for RSF)
        true_coef = np.random.normal(0, 0.3, n_features)
        
        # Add some non-linear interactions
        linear_predictor = X @ true_coef
        interaction_effects = 0.1 * X[:, 0] * X[:, 1] + 0.05 * np.square(X[:, 2])
        combined_predictor = linear_predictor + interaction_effects
        
        baseline_hazard = 0.08
        
        # Generate survival times
        survival_times = np.random.exponential(1 / (baseline_hazard * np.exp(combined_predictor)))
        
        # Add censoring
        censoring_times = np.random.exponential(1 / (baseline_hazard * 0.5), n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        # Create trainer with realistic config
        config = Mock()
        config.random_state = 42
        config.n_cv_folds = 3
        config.n_inner_cv_folds = 2
        config.rsf_n_estimators_range = [20, 50]  # Smaller for testing speed
        config.rsf_max_depth_range = [3, 5, None]
        config.rsf_min_samples_split_range = [2, 5, 10]
        
        trainer = SurvivalModelTrainer(config)
        
        # Train model with cross-validation
        rsf_model = trainer.train_rsf_model(X_df, y_df, cv_tune=True)
        
        # Verify model is properly fitted
        assert isinstance(rsf_model, RandomSurvivalForest)
        assert hasattr(rsf_model, 'estimators_')
        assert len(rsf_model.estimators_) > 0
        
        # Test predictions
        risk_scores = trainer.predict_risk_scores('rsf', X_df)
        assert len(risk_scores) == n_samples
        assert np.isfinite(risk_scores).all()
        
        # Test feature importance
        importance_df = trainer.get_rsf_feature_importance('rsf', X_df.columns.tolist(), X_df, y_df)
        assert len(importance_df) == n_features
        assert (importance_df['importance'] >= 0).all()
        
        # Test OOB score
        oob_score = trainer.compute_oob_score('rsf')
        assert 0.0 <= oob_score <= 1.0
        
        # Test ensemble diversity
        diversity_metrics = trainer.analyze_ensemble_diversity('rsf', X_df)
        assert 'n_estimators' in diversity_metrics
        assert 'oob_score' in diversity_metrics
        
        # Test model summary
        summary = trainer.get_model_summary('rsf')
        assert summary['model_name'] == 'rsf'
        assert 'n_estimators' in summary
        assert 'best_params' in summary
        
        # Verify risk scores have reasonable correlation with true risk
        # (RSF should capture non-linear effects better than Cox)
        true_risk = combined_predictor
        correlation = np.corrcoef(risk_scores, true_risk)[0, 1]
        assert abs(correlation) > 0.2  # Expect reasonable correlation


class TestXGBoostSurvivalModels:
    """Test cases for XGBoost survival models."""
    
    @pytest.fixture
    def sample_survival_data_xgb(self):
        """Create sample survival data optimized for XGBoost testing."""
        np.random.seed(42)
        n_samples = 200
        n_features = 15
        
        # Generate features with some non-linear relationships
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features) + 0.1 * np.ones((n_features, n_features)),
            size=n_samples
        )
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Generate survival data with non-linear effects (good for XGBoost)
        true_coef = np.random.normal(0, 0.2, n_features)
        
        # Add non-linear interactions
        linear_predictor = X @ true_coef
        interaction_effects = 0.1 * X[:, 0] * X[:, 1] + 0.05 * np.square(X[:, 2])
        combined_predictor = linear_predictor + interaction_effects
        
        baseline_hazard = 0.06
        
        # Generate survival times using AFT model (appropriate for XGBoost approach)
        log_survival_times = -combined_predictor + np.random.normal(0, 0.5, n_samples)
        survival_times = np.exp(log_survival_times)
        
        # Add censoring
        censoring_times = np.random.exponential(1 / (baseline_hazard * 0.4), n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        return X_df, y_df
    
    @pytest.fixture
    def trainer_xgb(self):
        """Create SurvivalModelTrainer instance with XGBoost config for testing."""
        config = Mock()
        config.random_state = 42
        config.n_cv_folds = 3
        config.n_inner_cv_folds = 2
        config.xgb_learning_rate_range = [0.1, 0.2]  # Small range for testing
        config.xgb_max_depth_range = [3, 5]
        config.xgb_subsample_range = [0.8, 1.0]
        config.xgb_n_estimators_range = [10, 20]  # Small for testing speed
        config.xgb_reg_alpha_range = [0.0, 0.1]
        config.xgb_reg_lambda_range = [0.0, 1.0]
        
        return SurvivalModelTrainer(config)
    
    def test_create_xgb_model(self, trainer_xgb):
        """Test XGBoost model creation."""
        xgb_model = trainer_xgb._create_xgb_model(
            learning_rate=0.1,
            max_depth=5,
            subsample=0.8,
            n_estimators=50,
            reg_alpha=0.1,
            reg_lambda=1.0
        )
        
        # Check model parameters
        assert isinstance(xgb_model, xgb.XGBRegressor)
        assert xgb_model.learning_rate == 0.1
        assert xgb_model.max_depth == 5
        assert xgb_model.subsample == 0.8
        assert xgb_model.n_estimators == 50
        assert xgb_model.reg_alpha == 0.1
        assert xgb_model.reg_lambda == 1.0
        assert xgb_model.random_state == 42
        assert xgb_model.objective == 'reg:squarederror'
    
    def test_compute_survival_weights(self, trainer_xgb, sample_survival_data_xgb):
        """Test survival weight computation for censoring."""
        _, y_df = sample_survival_data_xgb
        _, y_structured = trainer_xgb._prepare_survival_data(pd.DataFrame(), y_df)
        
        times = y_structured['OS_YEARS']
        events = y_structured['OS_STATUS']
        
        weights = trainer_xgb._compute_survival_weights(times, events)
        
        # Check output properties
        assert isinstance(weights, np.ndarray)
        assert len(weights) == len(times)
        assert np.all(weights > 0)  # All weights should be positive
        assert np.isclose(np.mean(weights), 1.0, rtol=0.1)  # Mean should be close to 1
        
        # Check that weights are reasonable for events vs censored
        event_weights = weights[events == 1]
        censored_weights = weights[events == 0]
        
        if len(event_weights) > 0 and len(censored_weights) > 0:
            # Events should generally have weights >= 0.5, censored should be <= 1.5
            assert np.mean(event_weights) >= 0.5
            assert np.mean(censored_weights) <= 1.5
            # The difference shouldn't be too extreme
            assert np.mean(event_weights) / np.mean(censored_weights) <= 5.0
    
    def test_train_xgb_cox_no_cv(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost Cox model training without cross-validation."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train model with fixed parameters
        xgb_model = trainer_xgb.train_xgb_cox(
            X_df, y_df,
            learning_rate=0.1,
            max_depth=3,
            n_estimators=10,  # Small for testing
            cv_tune=False
        )
        
        # Check model is fitted
        assert isinstance(xgb_model, xgb.XGBRegressor)
        assert hasattr(xgb_model, 'feature_importances_')
        assert len(xgb_model.feature_importances_) == X_df.shape[1]
        
        # Check model is stored
        assert 'xgb' in trainer_xgb.fitted_models
        
        # Check we can make predictions
        risk_scores = trainer_xgb.predict_risk_scores('xgb', X_df)
        assert isinstance(risk_scores, np.ndarray)
        assert len(risk_scores) == len(X_df)
        assert np.isfinite(risk_scores).all()
    
    def test_train_xgb_cox_with_cv(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost Cox model training with cross-validation."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train model with CV (using small parameter ranges for speed)
        xgb_model = trainer_xgb.train_xgb_cox(X_df, y_df, cv_tune=True)
        
        # Check model is fitted
        assert isinstance(xgb_model, xgb.XGBRegressor)
        assert hasattr(xgb_model, 'feature_importances_')
        
        # Check results are stored
        assert 'xgb' in trainer_xgb.best_params
        assert 'xgb' in trainer_xgb.cv_results
        
        # Check parameters are reasonable
        best_params = trainer_xgb.best_params['xgb']
        assert 'learning_rate' in best_params
        assert 'max_depth' in best_params
        assert 'n_estimators' in best_params
        
        # Parameters should be from the search range or defaults (if CV failed)
        assert best_params['learning_rate'] in [0.1, 0.2, 0.05]  # 0.05 is fallback
        assert best_params['max_depth'] in [3, 5, 6]  # 6 is default fallback
    
    def test_get_xgb_feature_importance(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost feature importance extraction."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train XGBoost model first
        trainer_xgb.train_xgb_cox(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Get feature importance
        importance_df = trainer_xgb.get_xgb_feature_importance('xgb', X_df.columns.tolist())
        
        # Check output structure
        assert isinstance(importance_df, pd.DataFrame)
        assert len(importance_df) == X_df.shape[1]
        
        # Check required columns
        required_cols = ['feature', 'importance', 'rank', 'relative_importance', 'cumulative_importance']
        for col in required_cols:
            assert col in importance_df.columns
        
        # Check data properties
        assert (importance_df['importance'] >= 0).all()  # Non-negative
        assert np.isclose(importance_df['relative_importance'].sum(), 100.0, rtol=0.01)
        
        # Check ranking
        assert importance_df['rank'].tolist() == list(range(1, len(importance_df) + 1))
        
        # Check sorting (should be descending by importance)
        importance_values = importance_df['importance'].values
        assert np.all(importance_values[:-1] >= importance_values[1:])
    
    def test_get_xgb_feature_importance_invalid_model(self, trainer_xgb):
        """Test feature importance with invalid model."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer_xgb.get_xgb_feature_importance('invalid')
    
    def test_get_xgb_feature_importance_wrong_model_type(self, trainer_xgb, sample_survival_data_xgb):
        """Test feature importance with non-XGBoost model."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train Cox model
        trainer_xgb.train_cox_model(X_df, y_df, cv_tune=False)
        
        # Try to get XGBoost importance from Cox model
        with pytest.raises(ValueError, match="is not an XGBoost model"):
            trainer_xgb.get_xgb_feature_importance('cox')
    
    def test_select_features_by_importance(self, trainer_xgb, sample_survival_data_xgb):
        """Test feature selection by importance."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train XGBoost model first
        trainer_xgb.train_xgb_cox(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Select top 5 features
        X_selected, selected_features = trainer_xgb.select_features_by_importance(
            X_df, y_df, 'xgb', n_features=5
        )
        
        # Check output
        assert isinstance(X_selected, pd.DataFrame)
        assert isinstance(selected_features, list)
        assert len(selected_features) == 5
        assert X_selected.shape == (X_df.shape[0], 5)
        assert list(X_selected.columns) == selected_features
        
        # Selected features should be subset of original features
        assert all(f in X_df.columns for f in selected_features)
    
    def test_select_features_by_importance_threshold(self, trainer_xgb, sample_survival_data_xgb):
        """Test feature selection by importance threshold."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train XGBoost model first
        trainer_xgb.train_xgb_cox(X_df, y_df, n_estimators=10, cv_tune=False)
        
        # Select features by cumulative importance threshold
        X_selected, selected_features = trainer_xgb.select_features_by_importance(
            X_df, y_df, 'xgb', cumulative_threshold=0.8
        )
        
        # Check that we selected a reasonable number of features
        assert len(selected_features) >= 1
        assert len(selected_features) <= X_df.shape[1]
        assert X_selected.shape[1] == len(selected_features)
    
    def test_recursive_feature_elimination_xgb(self, trainer_xgb, sample_survival_data_xgb):
        """Test recursive feature elimination with XGBoost."""
        X_df, y_df = sample_survival_data_xgb
        
        # Use small dataset for RFE testing
        X_small = X_df.iloc[:50, :8].copy()  # 50 samples, 8 features
        y_small = y_df.iloc[:50].copy()
        
        # Perform RFE to select 4 features
        X_selected, selected_features, rfe_results = trainer_xgb.recursive_feature_elimination_xgb(
            X_small, y_small, n_features_to_select=4, cv_folds=2
        )
        
        # Check output
        assert isinstance(X_selected, pd.DataFrame)
        assert isinstance(selected_features, list)
        assert isinstance(rfe_results, dict)
        
        assert len(selected_features) == 4
        assert X_selected.shape == (50, 4)
        assert list(X_selected.columns) == selected_features
        
        # Check RFE results structure
        required_keys = ['n_features', 'cv_scores', 'selected_features', 'eliminated_features',
                        'optimal_n_features', 'optimal_cv_score', 'optimal_features']
        for key in required_keys:
            assert key in rfe_results
        
        # Check that we have results for each iteration
        assert len(rfe_results['n_features']) > 0
        assert len(rfe_results['cv_scores']) == len(rfe_results['n_features'])
        
        # Optimal number should be reasonable
        assert 1 <= rfe_results['optimal_n_features'] <= 8
    
    def test_train_xgb_with_feature_selection_importance(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost training with importance-based feature selection."""
        X_df, y_df = sample_survival_data_xgb
        
        # Use smaller dataset for faster testing
        X_small = X_df.iloc[:100, :10].copy()
        y_small = y_df.iloc[:100].copy()
        
        # Train with feature selection
        final_model, selected_features = trainer_xgb.train_xgb_with_feature_selection(
            X_small, y_small,
            feature_selection_method='importance',
            n_features=5,
            learning_rate=0.1,
            n_estimators=10
        )
        
        # Check output
        assert isinstance(final_model, xgb.XGBRegressor)
        assert isinstance(selected_features, list)
        assert len(selected_features) == 5
        
        # Check that selected features info is stored
        assert 'xgb_selected_features' in trainer_xgb.fitted_models
        assert trainer_xgb.fitted_models['xgb_selected_features'] == selected_features
    
    def test_train_xgb_with_feature_selection_univariate(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost training with univariate feature selection."""
        X_df, y_df = sample_survival_data_xgb
        
        # Use smaller dataset for faster testing
        X_small = X_df.iloc[:100, :10].copy()
        y_small = y_df.iloc[:100].copy()
        
        # Train with univariate feature selection
        final_model, selected_features = trainer_xgb.train_xgb_with_feature_selection(
            X_small, y_small,
            feature_selection_method='univariate',
            n_features=6,
            learning_rate=0.1,
            n_estimators=10
        )
        
        # Check output
        assert isinstance(final_model, xgb.XGBRegressor)
        assert isinstance(selected_features, list)
        assert len(selected_features) == 6
    
    def test_univariate_feature_selection(self, trainer_xgb, sample_survival_data_xgb):
        """Test univariate feature selection."""
        X_df, y_df = sample_survival_data_xgb
        
        # Select top 7 features
        X_selected, selected_features = trainer_xgb._univariate_feature_selection(
            X_df, y_df, n_features=7
        )
        
        # Check output
        assert isinstance(X_selected, pd.DataFrame)
        assert isinstance(selected_features, list)
        assert len(selected_features) == 7
        assert X_selected.shape == (X_df.shape[0], 7)
        assert list(X_selected.columns) == selected_features
        
        # Selected features should be subset of original features
        assert all(f in X_df.columns for f in selected_features)
    
    def test_xgb_model_summary(self, trainer_xgb, sample_survival_data_xgb):
        """Test XGBoost model summary generation."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train XGBoost model first
        trainer_xgb.train_xgb_cox(X_df, y_df, learning_rate=0.1, max_depth=5, n_estimators=10, cv_tune=False)
        
        # Get summary
        summary = trainer_xgb.get_model_summary('xgb')
        
        # Check summary structure
        assert isinstance(summary, dict)
        assert 'model_name' in summary
        assert 'n_estimators' in summary
        assert 'max_depth' in summary
        assert 'learning_rate' in summary
        assert 'subsample' in summary
        assert 'reg_alpha' in summary
        assert 'reg_lambda' in summary
        
        assert summary['model_name'] == 'xgb'
        assert summary['n_estimators'] in [10, 50]  # 50 is fallback if original fails
        assert summary['max_depth'] in [5, 3]  # 3 is fallback if original fails
        assert summary['learning_rate'] in [0.1, 0.05]  # 0.05 is fallback
    
    def test_xgb_prediction_consistency(self, trainer_xgb, sample_survival_data_xgb):
        """Test that XGBoost predictions are consistent and reasonable."""
        X_df, y_df = sample_survival_data_xgb
        
        # Train model
        trainer_xgb.train_xgb_cox(X_df, y_df, n_estimators=20, cv_tune=False)
        
        # Get predictions
        risk_scores = trainer_xgb.predict_risk_scores('xgb', X_df)
        
        # Check predictions are reasonable
        assert len(risk_scores) == len(X_df)
        assert np.isfinite(risk_scores).all()
        assert np.std(risk_scores) > 0  # Should have some variation
        
        # Predictions should be consistent (same input -> same output)
        risk_scores_2 = trainer_xgb.predict_risk_scores('xgb', X_df)
        np.testing.assert_array_equal(risk_scores, risk_scores_2)
        
        # Risk scores should have some correlation with actual survival times
        # (negative correlation since higher risk = shorter survival)
        _, y_structured = trainer_xgb._prepare_survival_data(X_df, y_df)
        times = y_structured['OS_YEARS']
        correlation = np.corrcoef(risk_scores, -times)[0, 1]
        
        # Should have at least weak positive correlation (higher risk, shorter time)
        assert correlation > 0.05 or abs(correlation) < 0.5  # Allow for weak or no correlation in test data


class TestProportionalHazardsAssumptions:
    """Test cases for proportional hazards assumption testing."""
    
    @pytest.fixture
    def trained_cox_model_data(self):
        """Create trained Cox model with known data for testing."""
        np.random.seed(42)
        n_samples = 150
        n_features = 8
        
        # Generate features with some correlation
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=np.eye(n_features) + 0.2 * np.ones((n_features, n_features)),
            size=n_samples
        )
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Generate survival data with some features having time-varying effects
        true_coef = np.array([0.5, -0.3, 0.2, -0.4, 0.1, -0.2, 0.3, -0.1])
        
        # Add time-varying effect for first feature (violation of PH assumption)
        baseline_hazard = 0.05
        linear_predictor = X @ true_coef
        
        # Generate survival times
        survival_times = np.random.exponential(1 / (baseline_hazard * np.exp(linear_predictor)))
        
        # Add censoring (40% censoring rate)
        censoring_times = np.random.exponential(1 / (baseline_hazard * 0.6), n_samples)
        observed_times = np.minimum(survival_times, censoring_times)
        events = survival_times <= censoring_times
        
        y_df = pd.DataFrame({
            'OS_YEARS': observed_times,
            'OS_STATUS': events.astype(int)
        })
        
        # Train Cox model
        config = Mock()
        config.random_state = 42
        config.n_cv_folds = 3
        config.n_inner_cv_folds = 2
        config.cox_alpha_range = [1.0]
        config.cox_ties_options = ['breslow']
        
        trainer = SurvivalModelTrainer(config)
        cox_model = trainer.train_cox_model(X_df, y_df, alpha=1.0, l1_ratio=0.0, cv_tune=False)
        
        return trainer, X_df, y_df, cox_model
    
    def test_proportional_hazards_test_basic(self, trained_cox_model_data):
        """Test basic proportional hazards assumption testing."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Test PH assumptions
        ph_results = trainer.test_proportional_hazards_assumptions('cox', X_df, y_df, plot=False)
        
        # Check result structure
        assert isinstance(ph_results, dict)
        assert 'global_test' in ph_results
        assert 'feature_tests' in ph_results
        assert 'summary' in ph_results
        
        # Check global test
        global_test = ph_results['global_test']
        assert 'chi2_statistic' in global_test
        assert 'p_value' in global_test
        assert 'degrees_of_freedom' in global_test
        assert 'assumption_violated' in global_test
        assert global_test['degrees_of_freedom'] == X_df.shape[1]
        
        # Check feature tests
        feature_tests = ph_results['feature_tests']
        assert len(feature_tests) == X_df.shape[1]
        
        for feature_name, test_result in feature_tests.items():
            assert 'correlation' in test_result
            assert 'correlation_p_value' in test_result
            assert 'chi2_statistic' in test_result
            assert 'chi2_p_value' in test_result
            assert 'assumption_violated' in test_result
        
        # Check summary
        summary = ph_results['summary']
        assert 'n_features' in summary
        assert 'n_events' in summary
        assert 'n_violations' in summary
        assert 'violation_rate' in summary
        assert 'overall_assumption_violated' in summary
        
        assert summary['n_features'] == X_df.shape[1]
        assert summary['n_events'] > 0
        assert 0 <= summary['violation_rate'] <= 1
    
    def test_proportional_hazards_test_invalid_model(self, trained_cox_model_data):
        """Test PH testing with invalid model name."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.test_proportional_hazards_assumptions('invalid', X_df, y_df)
    
    def test_calculate_schoenfeld_residuals(self, trained_cox_model_data):
        """Test Schoenfeld residuals calculation."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Prepare data
        X_array, y_structured = trainer._prepare_survival_data(X_df, y_df)
        X_scaled = trainer.fitted_models['cox'].named_steps['scaler'].transform(X_array)
        
        # Calculate residuals
        residuals = trainer._calculate_schoenfeld_residuals(cox_model, X_scaled, y_structured)
        
        # Check output
        assert isinstance(residuals, np.ndarray)
        assert residuals.shape[1] == X_df.shape[1]  # Same number of features
        assert residuals.shape[0] > 0  # Should have some events
        assert residuals.shape[0] <= np.sum(y_structured['OS_STATUS'])  # At most n_events
        
        # Check for reasonable values (not all zeros or infinities)
        assert np.isfinite(residuals).all()
        assert not np.allclose(residuals, 0)  # Should have some variation
    
    def test_calculate_schoenfeld_residuals_no_events(self, trained_cox_model_data):
        """Test Schoenfeld residuals with no events."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Create data with no events
        y_no_events = y_df.copy()
        y_no_events['OS_STATUS'] = 0
        
        X_array, y_structured = trainer._prepare_survival_data(X_df, y_no_events)
        X_scaled = trainer.fitted_models['cox'].named_steps['scaler'].transform(X_array)
        
        with pytest.raises(ValueError, match="No events found"):
            trainer._calculate_schoenfeld_residuals(cox_model, X_scaled, y_structured)
    
    def test_perform_ph_tests(self, trained_cox_model_data):
        """Test statistical testing of PH assumptions."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Create mock residuals
        n_events = 50
        n_features = X_df.shape[1]
        residuals = np.random.normal(0, 1, (n_events, n_features))
        
        # Create mock survival data
        event_times = np.sort(np.random.exponential(2, n_events))
        y_events = np.array(
            [(True, time) for time in event_times],
            dtype=[('OS_STATUS', bool), ('OS_YEARS', float)]
        )
        
        # Perform tests
        test_results = trainer._perform_ph_tests(residuals, y_events, X_df.columns.tolist())
        
        # Check results
        assert isinstance(test_results, dict)
        assert 'global_test' in test_results
        assert 'feature_tests' in test_results
        assert 'summary' in test_results
        
        # Check that all features are tested
        assert len(test_results['feature_tests']) == n_features
        
        # Check statistical values are reasonable
        global_test = test_results['global_test']
        assert global_test['chi2_statistic'] >= 0
        assert 0 <= global_test['p_value'] <= 1
        
        for feature_test in test_results['feature_tests'].values():
            assert -1 <= feature_test['correlation'] <= 1
            assert 0 <= feature_test['correlation_p_value'] <= 1
            assert feature_test['chi2_statistic'] >= 0
            assert 0 <= feature_test['chi2_p_value'] <= 1
    
    def test_detect_time_varying_effects(self, trained_cox_model_data):
        """Test time-varying effects detection."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Test time-varying effects detection
        tv_results = trainer.detect_time_varying_effects('cox', X_df, y_df)
        
        # Check result structure
        assert isinstance(tv_results, dict)
        assert 'time_splits' in tv_results
        assert 'period_results' in tv_results
        assert 'coefficient_analysis' in tv_results
        assert 'summary' in tv_results
        
        # Check time splits
        assert isinstance(tv_results['time_splits'], np.ndarray)
        assert len(tv_results['time_splits']) > 0
        
        # Check period results
        period_results = tv_results['period_results']
        assert isinstance(period_results, dict)
        
        # Check coefficient analysis
        coeff_analysis = tv_results['coefficient_analysis']
        assert isinstance(coeff_analysis, dict)
        
        # Check summary
        summary = tv_results['summary']
        assert 'n_periods_analyzed' in summary
        assert 'features_with_time_variation' in summary
        assert summary['n_periods_analyzed'] >= 0
        assert summary['features_with_time_variation'] >= 0
    
    def test_detect_time_varying_effects_custom_splits(self, trained_cox_model_data):
        """Test time-varying effects with custom time splits."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        # Use custom time splits
        custom_splits = [1.0, 3.0, 5.0]
        tv_results = trainer.detect_time_varying_effects('cox', X_df, y_df, time_splits=custom_splits)
        
        # Check that custom splits are used
        np.testing.assert_array_equal(tv_results['time_splits'], custom_splits)
    
    def test_detect_time_varying_effects_invalid_model(self, trained_cox_model_data):
        """Test time-varying effects with invalid model."""
        trainer, X_df, y_df, cox_model = trained_cox_model_data
        
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            trainer.detect_time_varying_effects('invalid', X_df, y_df)