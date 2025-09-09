"""
Unit tests for prediction pipeline module.

Tests the end-to-end prediction workflow, preprocessing consistency,
and risk score scaling functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil
from pathlib import Path

from src.prediction.prediction_pipeline import PredictionPipeline
from src.models.survival_ensemble import SurvivalEnsemble


class TestPredictionPipeline:
    """Test cases for PredictionPipeline class."""
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration."""
        config = Mock()
        config.model = Mock()
        config.model.random_state = 42
        config.preprocessing = Mock()
        config.preprocessing.imputation_method = 'survival_forest'
        config.preprocessing.scaler_type = 'robust'
        config.prediction = Mock()
        config.prediction.risk_scaling_method = 'minmax'
        config.prediction.risk_score_range = (0, 100)
        return config
    
    @pytest.fixture
    def sample_clinical_data(self):
        """Create sample clinical data."""
        return pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'CENTER': ['A', 'B', 'A', 'C', 'B'],
            'BM_BLAST': [45.0, 67.0, 23.0, 89.0, 34.0],
            'WBC': [12.5, 45.2, 8.1, 78.9, 15.3],
            'ANC': [2.1, 8.5, 1.2, 15.6, 3.4],
            'MONOCYTES': [0.8, 2.1, 0.5, 4.2, 1.1],
            'HB': [9.2, 7.8, 11.5, 6.9, 10.1],
            'PLT': [45, 23, 156, 12, 89],
            'CYTOGENETICS': ['46,XY', '47,XY,+8', '46,XX', 'complex', '46,XY,del(5q)']
        })
    
    @pytest.fixture
    def sample_molecular_data(self):
        """Create sample molecular data."""
        return pd.DataFrame({
            'ID': ['P001', 'P001', 'P002', 'P003', 'P004', 'P005'],
            'CHR': ['1', '2', '3', '4', '5', '6'],
            'START': [1000, 2000, 3000, 4000, 5000, 6000],
            'END': [1001, 2001, 3001, 4001, 5001, 6001],
            'REF': ['A', 'T', 'G', 'C', 'A', 'T'],
            'ALT': ['T', 'A', 'C', 'G', 'T', 'A'],
            'GENE': ['FLT3', 'NPM1', 'DNMT3A', 'IDH1', 'TP53', 'CEBPA'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W288fs', 'p.R882H', 'p.R132H', 'p.R273H', 'p.K313dup'],
            'EFFECT': ['missense', 'frameshift', 'missense', 'missense', 'missense', 'inframe_insertion'],
            'VAF': [0.45, 0.52, 0.38, 0.41, 0.67, 0.29],
            'DEPTH': [150, 200, 180, 160, 140, 170]
        })
    
    @pytest.fixture
    def sample_target_data(self):
        """Create sample target data."""
        return pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'OS_YEARS': [2.5, 0.8, 4.2, 1.1, 3.7],
            'OS_STATUS': [1, 1, 0, 1, 0]
        })
    
    @pytest.fixture
    def mock_ensemble_model(self):
        """Create mock ensemble model."""
        model = Mock(spec=SurvivalEnsemble)
        model.predict_risk_scores.return_value = np.array([0.2, 0.8, 0.1, 0.9, 0.4])
        model.get_prediction_uncertainty.return_value = np.array([0.1, 0.2, 0.05, 0.3, 0.15])
        model.detect_prediction_outliers.return_value = np.array([False, False, False, True, False])
        model.get_ensemble_summary.return_value = {'ensemble_type': 'weighted', 'n_models': 3}
        return model
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_pipeline_initialization(self, sample_config):
        """Test pipeline initialization."""
        pipeline = PredictionPipeline(config=sample_config)
        
        assert pipeline.config == sample_config
        assert pipeline.random_state == 42
        assert not pipeline.is_fitted
        assert pipeline.feature_columns is None
        assert pipeline.risk_scaling_method == 'minmax'
        assert pipeline.risk_score_range == (0, 100)
    
    def test_pipeline_initialization_default_config(self):
        """Test pipeline initialization with default config."""
        with patch('src.prediction.prediction_pipeline.get_config') as mock_get_config:
            mock_config = Mock()
            mock_config.model.random_state = 123
            mock_config.prediction.risk_scaling_method = 'standard'
            mock_config.prediction.risk_score_range = (0, 1)
            mock_get_config.return_value = mock_config
            
            pipeline = PredictionPipeline()
            
            assert pipeline.random_state == 123
            assert pipeline.risk_scaling_method == 'standard'
            assert pipeline.risk_score_range == (0, 1)
    
    @patch('src.prediction.prediction_pipeline.ClinicalFeatureEngineer')
    @patch('src.prediction.prediction_pipeline.MolecularFeatureEngineer')
    @patch('src.prediction.prediction_pipeline.SurvivalPreprocessor')
    def test_fit_pipeline(self, mock_preprocessor_class, mock_molecular_class, mock_clinical_class,
                         sample_config, mock_ensemble_model, temp_dir):
        """Test pipeline fitting process."""
        # Setup mocks
        mock_clinical = Mock()
        mock_clinical.get_clinical_columns.return_value = ['BM_BLAST', 'WBC', 'ANC', 'MONOCYTES', 'HB', 'PLT', 'CYTOGENETICS']
        mock_clinical.engineer_blood_counts.return_value = pd.DataFrame({'ID': ['P001'], 'feature1': [1.0]})
        mock_clinical.parse_cytogenetics.return_value = pd.DataFrame({'ID': ['P001'], 'feature1': [1.0], 'cyto_risk': ['intermediate']})
        mock_clinical.create_risk_groups.return_value = pd.DataFrame({'ID': ['P001'], 'feature1': [1.0], 'cyto_risk': ['intermediate']})
        mock_clinical_class.return_value = mock_clinical
        
        mock_molecular = Mock()
        mock_molecular.aggregate_mutations_by_gene.return_value = pd.DataFrame({'ID': ['P001'], 'mutation_count': [2]})
        mock_molecular.create_pathway_features.return_value = pd.DataFrame({'ID': ['P001'], 'mutation_count': [2], 'pathway_score': [0.5]})
        mock_molecular.engineer_vaf_features.return_value = pd.DataFrame({'ID': ['P001'], 'mutation_count': [2], 'pathway_score': [0.5], 'vaf_mean': [0.4]})
        mock_molecular_class.return_value = mock_molecular
        
        mock_preprocessor = Mock()
        mock_preprocessor.survival_aware_imputation.return_value = pd.DataFrame({'feature1': [1.0], 'mutation_count': [2], 'pathway_score': [0.5], 'vaf_mean': [0.4]})
        mock_preprocessor.scale_features.return_value = (pd.DataFrame({'feature1': [0.0], 'mutation_count': [0.5], 'pathway_score': [0.0], 'vaf_mean': [-0.5]}), None)
        mock_preprocessor_class.return_value = mock_preprocessor
        
        # Create test files
        clinical_path = Path(temp_dir) / 'clinical.csv'
        molecular_path = Path(temp_dir) / 'molecular.csv'
        target_path = Path(temp_dir) / 'target.csv'
        
        pd.DataFrame({'ID': ['P001'], 'BM_BLAST': [45.0], 'WBC': [12.5], 'ANC': [2.1], 'MONOCYTES': [0.8], 'HB': [9.2], 'PLT': [45], 'CYTOGENETICS': ['46,XY'], 'CENTER': ['A']}).to_csv(clinical_path, index=False)
        pd.DataFrame({'ID': ['P001'], 'CHR': ['1'], 'START': [1000], 'END': [1001], 'REF': ['A'], 'ALT': ['T'], 'GENE': ['FLT3'], 'PROTEIN_CHANGE': ['p.D835Y'], 'EFFECT': ['missense'], 'VAF': [0.45], 'DEPTH': [150]}).to_csv(molecular_path, index=False)
        pd.DataFrame({'ID': ['P001'], 'OS_YEARS': [2.5], 'OS_STATUS': [1]}).to_csv(target_path, index=False)
        
        # Test fitting
        pipeline = PredictionPipeline(config=sample_config)
        
        with patch.object(pipeline.data_loader, 'load_clinical_data') as mock_load_clinical, \
             patch.object(pipeline.data_loader, 'load_molecular_data') as mock_load_molecular, \
             patch.object(pipeline.data_loader, 'load_target_data') as mock_load_target, \
             patch.object(pipeline.data_loader, 'merge_datasets') as mock_merge:
            
            mock_load_clinical.return_value = pd.DataFrame({'ID': ['P001'], 'BM_BLAST': [45.0]})
            mock_load_molecular.return_value = pd.DataFrame({'ID': ['P001'], 'GENE': ['FLT3']})
            mock_load_target.return_value = pd.DataFrame({'ID': ['P001'], 'OS_YEARS': [2.5], 'OS_STATUS': [1]})
            mock_merge.return_value = (pd.DataFrame({'ID': ['P001'], 'BM_BLAST': [45.0]}), np.array([(True, 2.5)], dtype=[('event', bool), ('time', float)]))
            
            pipeline.fit_pipeline(str(clinical_path), str(molecular_path), str(target_path), mock_ensemble_model)
            
            assert pipeline.is_fitted
            assert pipeline.feature_columns is not None
            assert pipeline.ensemble_model == mock_ensemble_model
            assert pipeline.risk_scaler is not None
    
    def test_predict_test_set_not_fitted(self, sample_config):
        """Test prediction fails when pipeline not fitted."""
        pipeline = PredictionPipeline(config=sample_config)
        
        with pytest.raises(ValueError, match="Pipeline must be fitted"):
            pipeline.predict_test_set('clinical.csv', 'molecular.csv')
    
    @patch('src.prediction.prediction_pipeline.ClinicalFeatureEngineer')
    @patch('src.prediction.prediction_pipeline.MolecularFeatureEngineer')
    @patch('src.prediction.prediction_pipeline.SurvivalPreprocessor')
    def test_predict_test_set(self, mock_preprocessor_class, mock_molecular_class, mock_clinical_class,
                             sample_config, mock_ensemble_model, temp_dir):
        """Test test set prediction."""
        # Setup pipeline as fitted
        pipeline = PredictionPipeline(config=sample_config)
        pipeline.is_fitted = True
        pipeline.feature_columns = ['feature1', 'mutation_count', 'pathway_score', 'vaf_mean']
        pipeline.ensemble_model = mock_ensemble_model
        pipeline.risk_scaler = Mock()
        pipeline.risk_scaler.transform.return_value = np.array([[25.0], [75.0]])
        
        # Setup mocks
        mock_clinical = Mock()
        mock_clinical.get_clinical_columns.return_value = ['BM_BLAST']
        mock_clinical.engineer_blood_counts.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'feature1': [1.0, 2.0]})
        mock_clinical.parse_cytogenetics.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'feature1': [1.0, 2.0]})
        mock_clinical.create_risk_groups.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'feature1': [1.0, 2.0]})
        pipeline.clinical_engineer = mock_clinical
        
        mock_molecular = Mock()
        mock_molecular.aggregate_mutations_by_gene.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'mutation_count': [2, 3]})
        mock_molecular.create_pathway_features.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'mutation_count': [2, 3], 'pathway_score': [0.5, 0.7]})
        mock_molecular.engineer_vaf_features.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'mutation_count': [2, 3], 'pathway_score': [0.5, 0.7], 'vaf_mean': [0.4, 0.6]})
        pipeline.molecular_engineer = mock_molecular
        
        mock_preprocessor = Mock()
        mock_preprocessor.survival_aware_imputation.return_value = pd.DataFrame({'feature1': [1.0, 2.0], 'mutation_count': [2, 3], 'pathway_score': [0.5, 0.7], 'vaf_mean': [0.4, 0.6]})
        mock_preprocessor.scale_features.return_value = (pd.DataFrame({'feature1': [0.0, 1.0], 'mutation_count': [0.5, 1.0], 'pathway_score': [0.0, 0.5], 'vaf_mean': [-0.5, 0.5]}), None)
        pipeline.preprocessor = mock_preprocessor
        
        # Mock data loading
        with patch.object(pipeline.data_loader, 'load_clinical_data') as mock_load_clinical, \
             patch.object(pipeline.data_loader, 'load_molecular_data') as mock_load_molecular:
            
            mock_load_clinical.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'BM_BLAST': [45.0, 67.0]})
            mock_load_molecular.return_value = pd.DataFrame({'ID': ['P001', 'P002'], 'GENE': ['FLT3', 'NPM1']})
            
            predictions_df, stats = pipeline.predict_test_set('clinical.csv', 'molecular.csv')
            
            assert isinstance(predictions_df, pd.DataFrame)
            assert 'ID' in predictions_df.columns
            assert 'risk_score' in predictions_df.columns
            assert len(predictions_df) == 2
            assert isinstance(stats, dict)
            assert 'n_predictions' in stats
    
    def test_prepare_survival_array(self, sample_config):
        """Test survival array preparation."""
        pipeline = PredictionPipeline(config=sample_config)
        
        # Test with regular array
        survival_data = np.array([[2.5, 1], [0.8, 1], [4.2, 0]])
        result = pipeline._prepare_survival_array(survival_data)
        
        assert result.dtype.names == ('event', 'time')
        assert len(result) == 3
        assert result[0]['event'] == True
        assert result[0]['time'] == 2.5
    
    def test_validate_test_data(self, sample_config, sample_clinical_data, sample_molecular_data):
        """Test test data validation."""
        pipeline = PredictionPipeline(config=sample_config)
        
        # Should pass validation
        pipeline._validate_test_data(sample_clinical_data, sample_molecular_data)
        
        # Test missing columns
        incomplete_clinical = sample_clinical_data.drop(columns=['BM_BLAST'])
        with pytest.raises(ValueError, match="Missing required clinical columns"):
            pipeline._validate_test_data(incomplete_clinical, sample_molecular_data)
        
        # Test no common IDs
        different_molecular = sample_molecular_data.copy()
        different_molecular['ID'] = ['P999', 'P998', 'P997', 'P996', 'P995', 'P994']
        with pytest.raises(ValueError, match="No common patient IDs"):
            pipeline._validate_test_data(sample_clinical_data, different_molecular)
    
    def test_fit_risk_scaling_methods(self, sample_config):
        """Test different risk scaling methods."""
        pipeline = PredictionPipeline(config=sample_config)
        training_scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        
        # Test minmax scaling
        pipeline.risk_scaling_method = 'minmax'
        pipeline._fit_risk_scaling(training_scores)
        assert pipeline.risk_scaler is not None
        
        # Test standard scaling
        pipeline.risk_scaling_method = 'standard'
        pipeline._fit_risk_scaling(training_scores)
        assert pipeline.risk_scaler is not None
        
        # Test robust scaling
        pipeline.risk_scaling_method = 'robust'
        pipeline._fit_risk_scaling(training_scores)
        assert pipeline.risk_scaler is not None
        
        # Test percentile scaling
        pipeline.risk_scaling_method = 'percentile'
        pipeline._fit_risk_scaling(training_scores)
        assert pipeline.risk_scaler is not None
        assert 'percentiles' in pipeline.risk_scaler
        
        # Test invalid method
        pipeline.risk_scaling_method = 'invalid'
        with pytest.raises(ValueError, match="Unknown risk scaling method"):
            pipeline._fit_risk_scaling(training_scores)
    
    def test_scale_risk_scores(self, sample_config):
        """Test risk score scaling."""
        pipeline = PredictionPipeline(config=sample_config)
        raw_scores = np.array([0.2, 0.8, 0.1, 0.9, 0.4])
        
        # Test minmax scaling
        pipeline.risk_scaling_method = 'minmax'
        pipeline.risk_scaler = Mock()
        pipeline.risk_scaler.transform.return_value = np.array([[20], [80], [10], [90], [40]])
        
        scaled_scores = pipeline._scale_risk_scores(raw_scores)
        
        assert len(scaled_scores) == len(raw_scores)
        assert all(isinstance(score, (int, float)) for score in scaled_scores)
    
    def test_generate_prediction_stats(self, sample_config, mock_ensemble_model):
        """Test prediction statistics generation."""
        pipeline = PredictionPipeline(config=sample_config)
        pipeline.ensemble_model = mock_ensemble_model
        
        raw_scores = np.array([0.2, 0.8, 0.1, 0.9, 0.4])
        scaled_scores = np.array([20, 80, 10, 90, 40])
        X_processed = pd.DataFrame({'feature1': [1, 2, 3, 4, 5]})
        
        stats = pipeline._generate_prediction_stats(raw_scores, scaled_scores, X_processed)
        
        assert 'n_predictions' in stats
        assert 'raw_risk_scores' in stats
        assert 'scaled_risk_scores' in stats
        assert 'scaling_method' in stats
        assert stats['n_predictions'] == 5
        assert 'mean' in stats['raw_risk_scores']
        assert 'std' in stats['raw_risk_scores']
    
    def test_save_and_load_pipeline(self, sample_config, mock_ensemble_model, temp_dir):
        """Test pipeline saving and loading."""
        pipeline = PredictionPipeline(config=sample_config)
        
        # Setup fitted pipeline
        pipeline.is_fitted = True
        pipeline.feature_columns = ['feature1', 'feature2']
        pipeline.preprocessing_stats = {'n_features': 2}
        pipeline.clinical_engineer = Mock()
        pipeline.molecular_engineer = Mock()
        pipeline.preprocessor = Mock()
        pipeline.ensemble_model = mock_ensemble_model
        pipeline.risk_scaler = Mock()
        
        save_path = Path(temp_dir) / 'pipeline'
        
        # Test saving
        pipeline.save_pipeline(str(save_path))
        assert save_path.exists()
        assert (save_path / 'pipeline_metadata.pkl').exists()
        
        # Test loading
        new_pipeline = PredictionPipeline(config=sample_config)
        new_pipeline.load_pipeline(str(save_path))
        
        assert new_pipeline.is_fitted
        assert new_pipeline.feature_columns == ['feature1', 'feature2']
        assert new_pipeline.preprocessing_stats == {'n_features': 2}
    
    def test_save_pipeline_not_fitted(self, sample_config):
        """Test saving fails when pipeline not fitted."""
        pipeline = PredictionPipeline(config=sample_config)
        
        with pytest.raises(ValueError, match="Pipeline must be fitted"):
            pipeline.save_pipeline('/tmp/pipeline')
    
    def test_load_pipeline_not_found(self, sample_config):
        """Test loading fails when path doesn't exist."""
        pipeline = PredictionPipeline(config=sample_config)
        
        with pytest.raises(FileNotFoundError, match="Pipeline path not found"):
            pipeline.load_pipeline('/nonexistent/path')
    
    def test_get_pipeline_summary(self, sample_config, mock_ensemble_model):
        """Test pipeline summary generation."""
        pipeline = PredictionPipeline(config=sample_config)
        
        # Test unfitted pipeline
        summary = pipeline.get_pipeline_summary()
        assert summary == {'fitted': False}
        
        # Test fitted pipeline
        pipeline.is_fitted = True
        pipeline.feature_columns = ['feature1', 'feature2']
        pipeline.preprocessing_stats = {'n_features': 2}
        pipeline.ensemble_model = mock_ensemble_model
        
        summary = pipeline.get_pipeline_summary()
        
        assert summary['fitted'] == True
        assert summary['n_features'] == 2
        assert 'feature_columns' in summary
        assert 'ensemble_summary' in summary