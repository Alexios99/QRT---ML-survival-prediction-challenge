"""
Integration tests for the complete AML survival prediction pipeline.

This module tests the end-to-end pipeline execution including data loading,
feature engineering, model training, evaluation, and prediction generation.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import json
import yaml

from src.pipeline.orchestrator import PipelineOrchestrator
from config.config import ExperimentConfig, DataConfig, ModelConfig, EvaluationConfig


class TestPipelineIntegration:
    """Test complete pipeline integration."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_config(self, temp_dir):
        """Create mock configuration for testing."""
        return ExperimentConfig(
            experiment_name="test_experiment",
            output_dir=str(temp_dir),
            random_seed=42,
            log_level="INFO",
            data=DataConfig(
                clinical_train_path="test_clinical_train.csv",
                molecular_train_path="test_molecular_train.csv",
                target_train_path="test_target_train.csv",
                clinical_test_path="test_clinical_test.csv",
                molecular_test_path="test_molecular_test.csv"
            ),
            model=ModelConfig(
                n_cv_folds=3,
                n_inner_cv_folds=2,
                random_state=42
            ),
            evaluation=EvaluationConfig(
                evaluation_time=7.0,
                n_bootstrap=100
            )
        )
    
    @pytest.fixture
    def mock_data(self):
        """Create mock training and test data."""
        # Clinical data
        clinical_train = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'CENTER': ['A', 'B', 'A', 'B', 'A'],
            'BM_BLAST': [20.5, 45.2, 67.8, 12.3, 89.1],
            'WBC': [15.2, 45.6, 78.9, 8.7, 120.3],
            'ANC': [8.5, 12.3, 25.6, 4.2, 45.7],
            'MONOCYTES': [2.1, 5.4, 8.9, 1.2, 12.3],
            'HB': [9.8, 7.2, 6.5, 11.2, 5.8],
            'PLT': [45, 23, 12, 78, 8],
            'CYTOGENETICS': ['46,XY', '47,XY,+8', '46,XX', '46,XY', '45,X,-7']
        })
        
        clinical_test = pd.DataFrame({
            'ID': ['T001', 'T002'],
            'CENTER': ['A', 'B'],
            'BM_BLAST': [35.2, 55.8],
            'WBC': [25.6, 85.3],
            'ANC': [12.5, 35.7],
            'MONOCYTES': [3.2, 8.9],
            'HB': [8.5, 6.2],
            'PLT': [35, 15],
            'CYTOGENETICS': ['46,XY', '47,XX,+8']
        })
        
        # Molecular data
        molecular_train = pd.DataFrame({
            'ID': ['P001', 'P001', 'P002', 'P003', 'P004'],
            'CHR': ['1', '2', '3', '4', '5'],
            'START': [1000, 2000, 3000, 4000, 5000],
            'END': [1001, 2001, 3001, 4001, 5001],
            'REF': ['A', 'T', 'G', 'C', 'A'],
            'ALT': ['T', 'G', 'C', 'A', 'T'],
            'GENE': ['FLT3', 'NPM1', 'DNMT3A', 'IDH1', 'CEBPA'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W288fs', 'p.R882H', 'p.R132H', 'p.K313dup'],
            'EFFECT': ['missense', 'frameshift', 'missense', 'missense', 'inframe_insertion'],
            'VAF': [0.45, 0.52, 0.38, 0.41, 0.48],
            'DEPTH': [150, 200, 180, 160, 170]
        })
        
        molecular_test = pd.DataFrame({
            'ID': ['T001', 'T002'],
            'CHR': ['1', '2'],
            'START': [1000, 3000],
            'END': [1001, 3001],
            'REF': ['A', 'G'],
            'ALT': ['T', 'C'],
            'GENE': ['FLT3', 'DNMT3A'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.R882H'],
            'EFFECT': ['missense', 'missense'],
            'VAF': [0.42, 0.35],
            'DEPTH': [145, 175]
        })
        
        # Target data
        target_train = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'OS_YEARS': [2.5, 0.8, 5.2, 1.2, 0.3],
            'OS_STATUS': [1, 1, 0, 1, 1]
        })
        
        return {
            'clinical_train': clinical_train,
            'molecular_train': molecular_train,
            'target_train': target_train,
            'clinical_test': clinical_test,
            'molecular_test': molecular_test
        }
    
    def test_pipeline_initialization(self, mock_config, temp_dir):
        """Test pipeline orchestrator initialization."""
        orchestrator = PipelineOrchestrator(mock_config)
        
        # Check directories are created
        assert orchestrator.experiment_dir.exists()
        assert orchestrator.models_dir.exists()
        assert orchestrator.results_dir.exists()
        assert orchestrator.logs_dir.exists()
        
        # Check initial state
        assert not orchestrator.pipeline_state['data_loaded']
        assert not orchestrator.pipeline_state['models_trained']
        
        # Check components are initialized
        assert orchestrator.data_loader is not None
        assert orchestrator.clinical_engineer is not None
        assert orchestrator.molecular_engineer is not None
    
    @patch('src.pipeline.orchestrator.SurvivalDataLoader')
    def test_data_loading_step(self, mock_loader_class, mock_config, mock_data):
        """Test data loading and validation step."""
        # Setup mock loader
        mock_loader = Mock()
        mock_loader_class.return_value = mock_loader
        
        mock_loader.load_clinical_data.side_effect = [
            mock_data['clinical_train'], mock_data['clinical_test']
        ]
        mock_loader.load_molecular_data.side_effect = [
            mock_data['molecular_train'], mock_data['molecular_test']
        ]
        mock_loader.load_target_data.return_value = mock_data['target_train']
        
        # Mock merge_datasets to return appropriate data
        mock_loader.merge_datasets.side_effect = [
            (mock_data['clinical_train'], mock_data['target_train']),
            (mock_data['clinical_test'], None)
        ]
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator._load_and_validate_data()
        
        # Check data loading calls
        assert mock_loader.load_clinical_data.call_count == 2
        assert mock_loader.load_molecular_data.call_count == 2
        assert mock_loader.load_target_data.call_count == 1
        assert mock_loader.merge_datasets.call_count == 2
        
        # Check state update
        assert orchestrator.pipeline_state['data_loaded']
    
    @patch('src.pipeline.orchestrator.ClinicalFeatureEngineer')
    @patch('src.pipeline.orchestrator.MolecularFeatureEngineer')
    def test_feature_engineering_step(self, mock_mol_eng_class, mock_clin_eng_class, 
                                    mock_config, mock_data):
        """Test feature engineering step."""
        # Setup mocks
        mock_clin_eng = Mock()
        mock_mol_eng = Mock()
        mock_clin_eng_class.return_value = mock_clin_eng
        mock_mol_eng_class.return_value = mock_mol_eng
        
        # Mock feature engineering outputs
        clinical_features = pd.DataFrame({'clinical_feat_1': [1, 2, 3, 4, 5]})
        molecular_features = pd.DataFrame({'molecular_feat_1': [0.1, 0.2, 0.3, 0.4, 0.5]})
        
        mock_clin_eng.fit_transform.return_value = clinical_features
        mock_clin_eng.transform.return_value = clinical_features.iloc[:2]
        mock_mol_eng.fit_transform.return_value = molecular_features
        mock_mol_eng.transform.return_value = molecular_features.iloc[:2]
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator.X_train_raw = mock_data['clinical_train']
        orchestrator.X_test_raw = mock_data['clinical_test']
        
        orchestrator._engineer_features()
        
        # Check feature engineering calls
        mock_clin_eng.fit_transform.assert_called_once()
        mock_clin_eng.transform.assert_called_once()
        mock_mol_eng.fit_transform.assert_called_once()
        mock_mol_eng.transform.assert_called_once()
        
        # Check state update
        assert orchestrator.pipeline_state['features_engineered']
        assert orchestrator.X_train is not None
        assert orchestrator.X_test is not None
    
    @patch('src.pipeline.orchestrator.SurvivalPreprocessor')
    def test_preprocessing_step(self, mock_preprocessor_class, mock_config, mock_data):
        """Test data preprocessing step."""
        # Setup mock preprocessor
        mock_preprocessor = Mock()
        mock_preprocessor_class.return_value = mock_preprocessor
        
        processed_train = np.random.randn(5, 10)
        processed_test = np.random.randn(2, 10)
        
        mock_preprocessor.fit_transform.return_value = processed_train
        mock_preprocessor.transform.return_value = processed_test
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator.X_train = pd.DataFrame(np.random.randn(5, 5))
        orchestrator.X_test = pd.DataFrame(np.random.randn(2, 5))
        orchestrator.y_train = mock_data['target_train']
        
        orchestrator._preprocess_data()
        
        # Check preprocessing calls
        mock_preprocessor.fit_transform.assert_called_once()
        mock_preprocessor.transform.assert_called_once()
        
        # Check state update
        assert orchestrator.pipeline_state['data_preprocessed']
        assert orchestrator.X_train_processed is not None
        assert orchestrator.X_test_processed is not None
    
    @patch('src.pipeline.orchestrator.SurvivalModelTrainer')
    @patch('src.pipeline.orchestrator.SurvivalEnsemble')
    def test_model_training_step(self, mock_ensemble_class, mock_trainer_class, 
                               mock_config, mock_data):
        """Test model training step."""
        # Setup mocks
        mock_trainer = Mock()
        mock_ensemble = Mock()
        mock_trainer_class.return_value = mock_trainer
        mock_ensemble_class.return_value = mock_ensemble
        
        # Mock model training outputs
        mock_cox = Mock()
        mock_rsf = Mock()
        mock_xgb = Mock()
        
        mock_trainer.train_cox_model.return_value = mock_cox
        mock_trainer.train_rsf_model.return_value = mock_rsf
        mock_trainer.train_xgb_cox.return_value = mock_xgb
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator.X_train_processed = np.random.randn(5, 10)
        orchestrator.y_train = mock_data['target_train']
        
        with patch.object(orchestrator, '_save_models'):
            orchestrator._train_models()
        
        # Check model training calls
        mock_trainer.train_cox_model.assert_called_once()
        mock_trainer.train_rsf_model.assert_called_once()
        mock_trainer.train_xgb_cox.assert_called_once()
        mock_ensemble.fit_ensemble.assert_called_once()
        
        # Check state update
        assert orchestrator.pipeline_state['models_trained']
        assert 'cox' in orchestrator.trained_models
        assert 'rsf' in orchestrator.trained_models
        assert 'xgb' in orchestrator.trained_models
        assert 'ensemble' in orchestrator.trained_models
    
    @patch('src.pipeline.orchestrator.NestedCVEvaluator')
    def test_model_evaluation_step(self, mock_evaluator_class, mock_config, mock_data):
        """Test model evaluation step."""
        # Setup mock evaluator
        mock_evaluator = Mock()
        mock_evaluator_class.return_value = mock_evaluator
        
        # Mock evaluation results
        mock_results = {
            'cv_scores': [0.65, 0.68, 0.62],
            'mean_score': 0.65,
            'std_score': 0.03
        }
        mock_evaluator.run_nested_cv.return_value = mock_results
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator.X_train_processed = np.random.randn(5, 10)
        orchestrator.y_train = mock_data['target_train']
        
        with patch.object(orchestrator, '_save_evaluation_results'):
            orchestrator._evaluate_models()
        
        # Check evaluation calls
        assert mock_evaluator.run_nested_cv.call_count == 4  # cox, rsf, xgb, ensemble
        
        # Check state update
        assert orchestrator.pipeline_state['evaluation_completed']
        assert len(orchestrator.evaluation_results) == 4
    
    @patch('src.pipeline.orchestrator.SubmissionGenerator')
    def test_prediction_generation_step(self, mock_submission_class, mock_config, mock_data):
        """Test prediction generation step."""
        # Setup mocks
        mock_submission = Mock()
        mock_submission_class.return_value = mock_submission
        
        mock_ensemble = Mock()
        mock_ensemble.predict_risk_scores.return_value = np.array([0.3, 0.7])
        
        mock_summary = {'mean_risk': 0.5, 'std_risk': 0.2}
        mock_submission.generate_prediction_summary.return_value = mock_summary
        
        orchestrator = PipelineOrchestrator(mock_config)
        orchestrator.ensemble = mock_ensemble
        orchestrator.X_test_processed = np.random.randn(2, 10)
        orchestrator.test_ids = pd.Series(['T001', 'T002'])
        
        orchestrator._generate_predictions()
        
        # Check prediction calls
        mock_ensemble.predict_risk_scores.assert_called_once()
        mock_submission.generate_submission.assert_called_once()
        mock_submission.generate_prediction_summary.assert_called_once()
        
        # Check state update
        assert orchestrator.pipeline_state['predictions_generated']
    
    def test_complete_pipeline_mock_run(self, mock_config, temp_dir):
        """Test complete pipeline execution with mocked components."""
        orchestrator = PipelineOrchestrator(mock_config)
        
        # Mock all pipeline steps
        with patch.object(orchestrator, '_load_and_validate_data') as mock_load, \
             patch.object(orchestrator, '_engineer_features') as mock_features, \
             patch.object(orchestrator, '_preprocess_data') as mock_preprocess, \
             patch.object(orchestrator, '_train_models') as mock_train, \
             patch.object(orchestrator, '_evaluate_models') as mock_evaluate, \
             patch.object(orchestrator, '_generate_predictions') as mock_predict:
            
            # Set up state changes
            def set_data_loaded():
                orchestrator.pipeline_state['data_loaded'] = True
            def set_features_engineered():
                orchestrator.pipeline_state['features_engineered'] = True
            def set_data_preprocessed():
                orchestrator.pipeline_state['data_preprocessed'] = True
            def set_models_trained():
                orchestrator.pipeline_state['models_trained'] = True
            def set_evaluation_completed():
                orchestrator.pipeline_state['evaluation_completed'] = True
            def set_predictions_generated():
                orchestrator.pipeline_state['predictions_generated'] = True
            
            mock_load.side_effect = set_data_loaded
            mock_features.side_effect = set_features_engineered
            mock_preprocess.side_effect = set_data_preprocessed
            mock_train.side_effect = set_models_trained
            mock_evaluate.side_effect = set_evaluation_completed
            mock_predict.side_effect = set_predictions_generated
            
            # Run pipeline
            results = orchestrator.run_complete_pipeline()
            
            # Check all steps were called
            mock_load.assert_called_once()
            mock_features.assert_called_once()
            mock_preprocess.assert_called_once()
            mock_train.assert_called_once()
            mock_evaluate.assert_called_once()
            mock_predict.assert_called_once()
            
            # Check results structure
            assert 'data_loading' in results
            assert 'feature_engineering' in results
            assert 'preprocessing' in results
            assert 'model_training' in results
            assert 'evaluation' in results
            assert 'prediction_generation' in results
            assert 'pipeline_summary' in results
            
            # Check results file was created
            results_file = orchestrator.results_dir / "pipeline_results.json"
            assert results_file.exists()
    
    def test_pipeline_status_tracking(self, mock_config):
        """Test pipeline status tracking functionality."""
        orchestrator = PipelineOrchestrator(mock_config)
        
        # Initial status
        status = orchestrator.get_pipeline_status()
        assert not any(status['pipeline_state'].values())
        
        # Update some states
        orchestrator.pipeline_state['data_loaded'] = True
        orchestrator.pipeline_state['features_engineered'] = True
        orchestrator.trained_models['cox'] = Mock()
        
        status = orchestrator.get_pipeline_status()
        assert status['pipeline_state']['data_loaded']
        assert status['pipeline_state']['features_engineered']
        assert not status['pipeline_state']['models_trained']
        assert 'cox' in status['trained_models']
    
    def test_pipeline_error_handling(self, mock_config):
        """Test pipeline error handling and recovery."""
        orchestrator = PipelineOrchestrator(mock_config)
        
        # Mock a step that raises an exception
        with patch.object(orchestrator, '_load_and_validate_data') as mock_load:
            mock_load.side_effect = Exception("Data loading failed")
            
            with pytest.raises(Exception, match="Data loading failed"):
                orchestrator.run_complete_pipeline()
            
            # Check error file was created
            error_file = orchestrator.results_dir / "pipeline_error.json"
            assert error_file.exists()
            
            # Check error content
            with open(error_file, 'r') as f:
                error_data = json.load(f)
            
            assert 'error' in error_data
            assert 'Data loading failed' in error_data['error']['message']
    
    def test_model_save_load_functionality(self, mock_config, temp_dir):
        """Test model saving and loading functionality."""
        orchestrator = PipelineOrchestrator(mock_config)
        
        # Add mock models
        mock_cox = Mock()
        mock_rsf = Mock()
        orchestrator.trained_models = {'cox': mock_cox, 'rsf': mock_rsf}
        
        # Test saving
        with patch('joblib.dump') as mock_dump:
            orchestrator._save_models()
            assert mock_dump.call_count == 2
        
        # Test loading
        with patch('joblib.load') as mock_load:
            mock_load.return_value = Mock()
            
            # Create mock model files
            for model_name in ['cox', 'rsf']:
                model_file = orchestrator.models_dir / f"{model_name}_model.pkl"
                model_file.touch()
            
            orchestrator.load_models()
            assert mock_load.call_count == 2