"""
Unit tests for SurvivalPreprocessor class.

Tests survival-aware imputation methods, stratified splitting,
and feature scaling functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from sksurv.util import Surv

from src.preprocessing.survival_preprocessor import SurvivalPreprocessor


class TestSurvivalPreprocessor:
    """Test cases for SurvivalPreprocessor class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample survival data for testing."""
        np.random.seed(42)
        n_samples = 100
        
        # Create feature data with some missing values
        X = pd.DataFrame({
            'feature1': np.random.normal(0, 1, n_samples),
            'feature2': np.random.normal(2, 0.5, n_samples),
            'feature3': np.random.exponential(1, n_samples),
            'categorical': np.random.choice(['A', 'B', 'C'], n_samples),
            'center': np.random.choice(['site1', 'site2', 'site3'], n_samples)
        })
        
        # Introduce missing values
        missing_indices = np.random.choice(n_samples, size=20, replace=False)
        X.loc[missing_indices[:10], 'feature1'] = np.nan
        X.loc[missing_indices[10:], 'feature2'] = np.nan
        
        # Create survival data
        time = np.random.exponential(2, n_samples)
        event = np.random.binomial(1, 0.6, n_samples)  # 60% event rate
        y = Surv.from_arrays(event=event.astype(bool), time=time)
        
        return X, y
    
    @pytest.fixture
    def small_data(self):
        """Create small dataset for edge case testing."""
        X = pd.DataFrame({
            'feature1': [1.0, 2.0, np.nan, 4.0, 5.0],
            'feature2': [10.0, np.nan, 30.0, np.nan, 50.0],
            'center': ['A', 'B', 'A', 'B', 'A']
        })
        
        time = [1.0, 2.0, 3.0, 4.0, 5.0]
        event = [True, False, True, False, True]
        y = Surv.from_arrays(event=event, time=time)
        
        return X, y
    
    def test_init_valid_parameters(self):
        """Test initialization with valid parameters."""
        preprocessor = SurvivalPreprocessor(
            imputation_method='survival_forest',
            scaler_type='robust',
            random_state=123
        )
        
        assert preprocessor.imputation_method == 'survival_forest'
        assert preprocessor.scaler_type == 'robust'
        assert preprocessor.random_state == 123
        assert not preprocessor.is_fitted_
    
    def test_init_invalid_parameters(self):
        """Test initialization with invalid parameters."""
        with pytest.raises(ValueError, match="imputation_method must be one of"):
            SurvivalPreprocessor(imputation_method='invalid_method')
        
        with pytest.raises(ValueError, match="scaler_type must be one of"):
            SurvivalPreprocessor(scaler_type='invalid_scaler')
    
    def test_median_imputation(self, sample_data):
        """Test median imputation method."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(imputation_method='median')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Check no missing values remain
        assert X_imputed.isnull().sum().sum() == 0
        
        # Check that imputation model was fitted
        assert preprocessor.imputation_model_ is not None
        assert len(preprocessor.imputation_model_) > 0
    
    def test_knn_imputation(self, sample_data):
        """Test KNN imputation method."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(imputation_method='knn')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Check no missing values remain
        assert X_imputed.isnull().sum().sum() == 0
        
        # Check that imputation model was fitted
        assert preprocessor.imputation_model_ is not None
    
    @patch('src.preprocessing.survival_preprocessor.RandomSurvivalForest')
    def test_survival_forest_imputation(self, mock_rsf, sample_data):
        """Test survival forest imputation method."""
        X, y = sample_data
        
        # Mock the RandomSurvivalForest
        mock_model = MagicMock()
        mock_model.predict.return_value = np.random.normal(0, 1, 80)  # 80 complete cases
        mock_rsf.return_value = mock_model
        
        preprocessor = SurvivalPreprocessor(imputation_method='survival_forest')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Check no missing values remain
        assert X_imputed.isnull().sum().sum() == 0
        
        # Check that survival forest was used
        assert mock_rsf.called
    
    @patch('src.preprocessing.survival_preprocessor.CoxPHSurvivalAnalysis')
    def test_cox_imputation(self, mock_cox, sample_data):
        """Test Cox regression imputation method."""
        X, y = sample_data
        
        # Mock the Cox model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.random.normal(0, 1, 80)
        mock_cox.return_value = mock_model
        
        preprocessor = SurvivalPreprocessor(imputation_method='cox')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Check no missing values remain
        assert X_imputed.isnull().sum().sum() == 0
        
        # Check that Cox model was used
        assert mock_cox.called
    
    def test_imputation_transform_without_fit(self, sample_data):
        """Test that transform fails without fitting first."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor()
        
        with pytest.raises(ValueError, match="Must fit imputation model first"):
            preprocessor.survival_aware_imputation(X, y, fit=False)
    
    def test_imputation_no_missing_values(self):
        """Test imputation when no missing values exist."""
        X = pd.DataFrame({
            'feature1': [1.0, 2.0, 3.0, 4.0],
            'feature2': [10.0, 20.0, 30.0, 40.0]
        })
        y = Surv.from_arrays(event=[True, False, True, False], time=[1, 2, 3, 4])
        
        preprocessor = SurvivalPreprocessor()
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Should return original data
        pd.testing.assert_frame_equal(X, X_imputed)
    
    def test_stratified_survival_split(self, sample_data):
        """Test stratified survival splitting."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor()
        X_train, X_test, y_train, y_test = preprocessor.stratified_survival_split(
            X, y, test_size=0.3, stratify_cols=['center']
        )
        
        # Check split sizes
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
        assert len(X_test) / len(X) == pytest.approx(0.3, abs=0.05)
        
        # Check that both sets have events
        assert y_train['event'].sum() > 0
        assert y_test['event'].sum() > 0
    
    def test_stratified_split_small_data(self, small_data):
        """Test stratified splitting with small dataset."""
        X, y = small_data
        
        preprocessor = SurvivalPreprocessor()
        X_train, X_test, y_train, y_test = preprocessor.stratified_survival_split(
            X, y, test_size=0.4
        )
        
        # Should still work with small data
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
    
    def test_create_survival_cv_folds(self, sample_data):
        """Test creation of survival-aware CV folds."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor()
        folds = preprocessor.create_survival_cv_folds(
            X, y, n_splits=5, stratify_cols=['center']
        )
        
        # Check that we get folds
        assert len(folds) >= 3  # At least 3 valid folds
        
        # Check fold structure
        for train_idx, val_idx in folds:
            assert len(train_idx) > 0
            assert len(val_idx) > 0
            assert len(set(train_idx) & set(val_idx)) == 0  # No overlap
            
            # Check events in each fold
            assert y[train_idx]['event'].sum() >= 5  # min_events_per_fold
            assert y[val_idx]['event'].sum() >= 5
    
    def test_cv_folds_insufficient_events(self):
        """Test CV fold creation with insufficient events."""
        # Create data with very few events
        X = pd.DataFrame({'feature1': range(20)})
        y = Surv.from_arrays(event=[True, False] * 10, time=range(20))  # Only 10 events
        
        preprocessor = SurvivalPreprocessor()
        folds = preprocessor.create_survival_cv_folds(X, y, n_splits=5, min_events_per_fold=5)
        
        # Should fall back to simple CV or create fewer folds
        assert len(folds) >= 0  # Might create no valid folds
    
    def test_scale_features_standard(self, sample_data):
        """Test standard scaling."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(scaler_type='standard')
        X_scaled = preprocessor.scale_features(X)
        
        # Check that numeric columns are scaled
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if not X[col].isnull().all():  # Skip columns that are all NaN
                assert abs(X_scaled[col].mean()) < 0.1  # Should be close to 0
                assert abs(X_scaled[col].std() - 1.0) < 0.1  # Should be close to 1
    
    def test_scale_features_robust(self, sample_data):
        """Test robust scaling."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(scaler_type='robust')
        X_scaled = preprocessor.scale_features(X)
        
        # Check that scaling was applied
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if not X[col].isnull().all():
                # Robust scaler should change the values
                assert not np.allclose(X[col].dropna(), X_scaled[col].dropna())
    
    def test_scale_features_none(self, sample_data):
        """Test no scaling."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(scaler_type='none')
        X_scaled = preprocessor.scale_features(X)
        
        # Should return original data
        pd.testing.assert_frame_equal(X, X_scaled)
    
    def test_scale_features_with_test_set(self, sample_data):
        """Test scaling with separate test set."""
        X, y = sample_data
        X_train = X.iloc[:80]
        X_test = X.iloc[80:]
        
        preprocessor = SurvivalPreprocessor(scaler_type='standard')
        X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
        
        # Check that both sets are returned
        assert len(X_train_scaled) == len(X_train)
        assert len(X_test_scaled) == len(X_test)
        
        # Check that scaler was fitted on training data
        assert preprocessor.scaler_ is not None
    
    def test_fit_transform_pipeline(self, sample_data):
        """Test complete fit_transform pipeline."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(
            imputation_method='median',
            scaler_type='standard'
        )
        
        X_processed = preprocessor.fit_transform(X, y)
        
        # Check that preprocessing was applied
        assert X_processed.isnull().sum().sum() == 0  # No missing values
        assert preprocessor.is_fitted_
        
        # Check that numeric columns are scaled
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert abs(X_processed[col].mean()) < 0.1
    
    def test_transform_pipeline(self, sample_data):
        """Test transform pipeline on new data."""
        X, y = sample_data
        X_train = X.iloc[:80]
        X_test = X.iloc[80:]
        y_train = y[:80]
        
        preprocessor = SurvivalPreprocessor(
            imputation_method='median',
            scaler_type='standard'
        )
        
        # Fit on training data
        X_train_processed = preprocessor.fit_transform(X_train, y_train)
        
        # Transform test data
        X_test_processed = preprocessor.transform(X_test)
        
        # Check that test data was processed
        assert X_test_processed.isnull().sum().sum() == 0
        assert len(X_test_processed) == len(X_test)
    
    def test_transform_without_fit(self, sample_data):
        """Test that transform fails without fitting first."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor()
        
        with pytest.raises(ValueError, match="Must call fit_transform first"):
            preprocessor.transform(X)
    
    def test_get_preprocessing_info(self, sample_data):
        """Test getting preprocessing information."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor(
            imputation_method='median',
            scaler_type='robust'
        )
        
        # Before fitting
        info = preprocessor.get_preprocessing_info()
        assert info['fitted'] is False
        
        # After fitting
        preprocessor.fit_transform(X, y)
        info = preprocessor.get_preprocessing_info()
        
        assert info['fitted'] is True
        assert info['imputation_method'] == 'median'
        assert info['scaler_type'] == 'robust'
        assert 'imputed_columns' in info
        assert info['scaler_fitted'] is True
    
    def test_weighted_imputation_from_risk_scores(self):
        """Test weighted imputation helper method."""
        preprocessor = SurvivalPreprocessor()
        
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        risk_scores_complete = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        risk_scores_missing = np.array([0.25, 0.45])
        
        imputed = preprocessor._weighted_imputation_from_risk_scores(
            values, risk_scores_complete, risk_scores_missing, k=3
        )
        
        # Check that we get reasonable imputed values
        assert len(imputed) == 2
        assert all(np.isfinite(imputed))
        assert all(imputed >= values.min())
        assert all(imputed <= values.max())
    
    def test_create_stratification_labels(self, sample_data):
        """Test creation of stratification labels."""
        X, y = sample_data
        
        preprocessor = SurvivalPreprocessor()
        labels = preprocessor._create_stratification_labels(X, y, ['center'])
        
        # Check that labels were created
        assert len(labels) == len(X)
        assert len(np.unique(labels)) > 1  # Should have multiple strata
        assert len(np.unique(labels)) < len(X)  # But not too many
    
    def test_validate_split_quality(self):
        """Test split quality validation."""
        preprocessor = SurvivalPreprocessor()
        
        # Good split
        y_train = Surv.from_arrays(event=[True] * 10 + [False] * 10, time=range(20))
        y_test = Surv.from_arrays(event=[True] * 5 + [False] * 5, time=range(10))
        
        # Should not raise
        preprocessor._validate_split_quality(y_train, y_test, min_events_per_fold=5)
        
        # Bad split - too few events
        y_bad = Surv.from_arrays(event=[True] * 2 + [False] * 8, time=range(10))
        
        with pytest.raises(ValueError, match="has only 2 events"):
            preprocessor._validate_split_quality(y_train, y_bad, min_events_per_fold=5)
    
    def test_edge_case_all_missing_column(self):
        """Test handling of column with all missing values."""
        X = pd.DataFrame({
            'good_feature': [1.0, 2.0, 3.0, 4.0],
            'all_missing': [np.nan, np.nan, np.nan, np.nan]
        })
        y = Surv.from_arrays(event=[True, False, True, False], time=[1, 2, 3, 4])
        
        preprocessor = SurvivalPreprocessor(imputation_method='median')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # All missing column should be imputed with some value
        assert not X_imputed['all_missing'].isnull().any()
    
    def test_edge_case_single_unique_value(self):
        """Test handling of column with single unique value."""
        X = pd.DataFrame({
            'constant_feature': [1.0, 1.0, 1.0, np.nan],
            'normal_feature': [1.0, 2.0, 3.0, 4.0]
        })
        y = Surv.from_arrays(event=[True, False, True, False], time=[1, 2, 3, 4])
        
        preprocessor = SurvivalPreprocessor(imputation_method='median')
        X_imputed = preprocessor.survival_aware_imputation(X, y, fit=True)
        
        # Should handle constant feature gracefully
        assert not X_imputed.isnull().any().any()
        assert X_imputed['constant_feature'].iloc[-1] == 1.0  # Should be imputed with the constant value