"""
End-to-end pipeline orchestrator for AML survival prediction.

This module provides the PipelineOrchestrator class that integrates all components
into a complete training and prediction workflow with configuration management,
logging, and progress tracking for reproducible experiments.
"""

import os
import sys
import time
import pickle
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import numpy as np
import pandas as pd
from datetime import datetime
import yaml
import json

# Import pipeline components
from src.data.loader import SurvivalDataLoader
from src.preprocessing.clinical_features import ClinicalFeatureEngineer
from src.preprocessing.molecular_features import MolecularFeatureEngineer
from src.preprocessing.survival_preprocessor import SurvivalPreprocessor
from src.models.survival_trainer import SurvivalModelTrainer
from src.models.survival_ensemble import SurvivalEnsemble
from src.evaluation.nested_cv import NestedCVEvaluator
from src.evaluation.survival_validator import SurvivalValidator
from src.prediction.prediction_pipeline import PredictionPipeline
from src.prediction.submission_generator import SubmissionGenerator
from src.reporting.model_reporter import ModelReporter
from config.config import ExperimentConfig, ConfigManager

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Orchestrates the complete AML survival prediction pipeline.
    
    Integrates data loading, feature engineering, model training, evaluation,
    and prediction generation with comprehensive logging and progress tracking.
    """
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize the pipeline orchestrator.
        
        Args:
            config: Experiment configuration object
        """
        self.config = config
        self.experiment_dir = Path(config.output_dir) / config.experiment_name
        self.models_dir = self.experiment_dir / "models"
        self.results_dir = self.experiment_dir / "results"
        self.logs_dir = self.experiment_dir / "logs"
        
        # Create directories
        for dir_path in [self.experiment_dir, self.models_dir, self.results_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.data_loader = SurvivalDataLoader()
        self.clinical_engineer = ClinicalFeatureEngineer()
        self.molecular_engineer = MolecularFeatureEngineer()
        self.preprocessor = SurvivalPreprocessor(random_state=config.random_seed)
        self.trainer = SurvivalModelTrainer(config.model)
        self.ensemble = SurvivalEnsemble()
        self.evaluator = NestedCVEvaluator(
            outer_cv_folds=config.model.n_cv_folds,
            inner_cv_folds=config.model.n_inner_cv_folds,
            random_state=config.random_seed,
            tau=config.evaluation.evaluation_time
        )
        self.validator = SurvivalValidator(tau=config.evaluation.evaluation_time)
        self.reporter = ModelReporter(
            output_dir=str(self.results_dir),
            tau=config.evaluation.evaluation_time
        )
        
        # Pipeline state
        self.pipeline_state = {
            'data_loaded': False,
            'features_engineered': False,
            'data_preprocessed': False,
            'models_trained': False,
            'evaluation_completed': False,
            'predictions_generated': False
        }
        
        # Store processed data and models
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.test_ids = None
        self.trained_models = {}
        self.evaluation_results = {}
        
    def run_complete_pipeline(self, 
                            train_models: bool = True,
                            evaluate_models: bool = True,
                            generate_predictions: bool = True) -> Dict[str, Any]:
        """
        Run the complete pipeline from data loading to prediction generation.
        
        Args:
            train_models: Whether to train models
            evaluate_models: Whether to run evaluation
            generate_predictions: Whether to generate test predictions
            
        Returns:
            Dictionary containing pipeline results and metrics
        """
        logger.info("=" * 80)
        logger.info("STARTING COMPLETE AML SURVIVAL PREDICTION PIPELINE")
        logger.info("=" * 80)
        
        start_time = time.time()
        results = {}
        
        try:
            # Step 1: Load and validate data
            logger.info("Step 1/6: Loading and validating data...")
            self._load_and_validate_data()
            results['data_loading'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            
            # Step 2: Engineer features
            logger.info("Step 2/6: Engineering clinical and molecular features...")
            self._engineer_features()
            results['feature_engineering'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            
            # Step 3: Preprocess data
            logger.info("Step 3/6: Preprocessing survival data...")
            self._preprocess_data()
            results['preprocessing'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            
            # Step 4: Train models
            models_available = len(self.trained_models) > 0
            if train_models and not models_available:
                logger.info("Step 4/6: Training survival models...")
                self._train_models()
                results['model_training'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            elif models_available:
                logger.info("Step 4/6: Using loaded models...")
                # Set up ensemble from loaded models
                if 'ensemble' in self.trained_models:
                    self.ensemble = self.trained_models['ensemble']
                results['model_training'] = {'status': 'loaded', 'timestamp': datetime.now().isoformat()}
            else:
                logger.info("Step 4/6: Skipping model training...")
                results['model_training'] = {'status': 'skipped', 'timestamp': datetime.now().isoformat()}
            
            # Step 5: Evaluate models
            if evaluate_models and (train_models or models_available):
                logger.info("Step 5/6: Evaluating models with nested cross-validation...")
                self._evaluate_models()
                results['evaluation'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            else:
                logger.info("Step 5/6: Skipping model evaluation...")
                results['evaluation'] = {'status': 'skipped', 'timestamp': datetime.now().isoformat()}
            
            # Step 6: Generate predictions
            if generate_predictions and (train_models or models_available):
                logger.info("Step 6/7: Generating test set predictions...")
                self._generate_predictions()
                results['prediction_generation'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            else:
                logger.info("Step 6/7: Skipping prediction generation...")
                results['prediction_generation'] = {'status': 'skipped', 'timestamp': datetime.now().isoformat()}
            
            # Step 7: Generate comprehensive report
            if train_models or models_available:
                logger.info("Step 7/7: Generating comprehensive validation report...")
                self._generate_comprehensive_report()
                results['comprehensive_report'] = {'status': 'completed', 'timestamp': datetime.now().isoformat()}
            else:
                logger.info("Step 7/7: Skipping comprehensive report generation...")
                results['comprehensive_report'] = {'status': 'skipped', 'timestamp': datetime.now().isoformat()}
            
            # Save pipeline results
            total_time = time.time() - start_time
            results['pipeline_summary'] = {
                'total_runtime_seconds': total_time,
                'total_runtime_formatted': self._format_time(total_time),
                'experiment_name': self.config.experiment_name,
                'random_seed': self.config.random_seed,
                'completion_timestamp': datetime.now().isoformat()
            }
            
            # Save results to file
            results_path = self.results_dir / "pipeline_results.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info("=" * 80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info(f"Total runtime: {self._format_time(total_time)}")
            logger.info(f"Results saved to: {results_path}")
            logger.info("=" * 80)
            
            return results
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {str(e)}")
            results['error'] = {
                'message': str(e),
                'timestamp': datetime.now().isoformat(),
                'pipeline_state': self.pipeline_state
            }
            
            # Save error results
            error_path = self.results_dir / "pipeline_error.json"
            with open(error_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            raise
    
    def _load_and_validate_data(self) -> None:
        """Load and validate training and test data."""
        logger.info("Loading clinical training data...")
        clinical_train = self.data_loader.load_clinical_data(self.config.data.clinical_train_path)
        
        logger.info("Loading molecular training data...")
        molecular_train = self.data_loader.load_molecular_data(self.config.data.molecular_train_path)
        
        logger.info("Loading survival target data...")
        target_train = self.data_loader.load_target_data(self.config.data.target_train_path)
        
        logger.info("Loading test data...")
        clinical_test = self.data_loader.load_clinical_data(self.config.data.clinical_test_path)
        molecular_test = self.data_loader.load_molecular_data(self.config.data.molecular_test_path)
        
        logger.info("Merging training datasets...")
        self.X_train_raw, self.y_train = self.data_loader.merge_datasets(
            clinical_train, molecular_train, target_train
        )
        
        logger.info("Merging test datasets...")
        self.X_test_raw, _ = self.data_loader.merge_datasets(
            clinical_test, molecular_test, None
        )
        
        # Store test IDs for submission
        self.test_ids = self.X_test_raw['ID'].copy()
        
        logger.info(f"Training data shape: {self.X_train_raw.shape}")
        logger.info(f"Test data shape: {self.X_test_raw.shape}")
        
        # Handle survival data logging (y_train is a numpy array with [OS_YEARS, OS_STATUS])
        if self.y_train is not None:
            n_events = int(self.y_train[:, 1].sum())  # OS_STATUS is in column 1
            n_total = len(self.y_train)
            logger.info(f"Survival events: {n_events}/{n_total}")
        
        self.pipeline_state['data_loaded'] = True
    
    def _engineer_features(self) -> None:
        """Engineer clinical and molecular features."""
        # Note: Feature engineering should happen on raw data before merging
        # The current merged data already has aggregated molecular features
        # So we'll work with what we have and enhance it
        
        logger.info("Engineering clinical features...")
        clinical_features_train = self.clinical_engineer.fit_transform(self.X_train_raw)
        clinical_features_test = self.clinical_engineer.transform(self.X_test_raw)
        
        logger.info("Molecular features already aggregated during data loading")
        logger.info("Using existing molecular aggregation features from merged data")
        
        # Extract molecular features from merged data (columns after clinical columns)
        clinical_cols = ['ID', 'CENTER', 'BM_BLAST', 'WBC', 'ANC', 'MONOCYTES', 'HB', 'PLT', 'CYTOGENETICS']
        molecular_cols = [col for col in self.X_train_raw.columns if col not in clinical_cols]
        
        molecular_features_train = self.X_train_raw[['ID'] + molecular_cols].copy()
        molecular_features_test = self.X_test_raw[['ID'] + molecular_cols].copy()
        
        logger.info(f"Using {len(molecular_cols)} pre-aggregated molecular features")
        
        # Combine features
        self.X_train = clinical_features_train.merge(molecular_features_train, on='ID', how='inner')
        self.X_test = clinical_features_test.merge(molecular_features_test, on='ID', how='left')
        
        logger.info(f"Engineered training features shape: {self.X_train.shape}")
        logger.info(f"Engineered test features shape: {self.X_test.shape}")
        
        self.pipeline_state['features_engineered'] = True
    
    def _preprocess_data(self) -> None:
        """Preprocess survival data with imputation and scaling."""
        logger.info("Applying survival-aware preprocessing...")
        
        # Convert survival data to structured array
        # y_train is numpy array with shape (n_samples, 2): [OS_YEARS, OS_STATUS]
        y_structured = np.array(
            [(bool(status), time) for time, status in self.y_train],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Prepare data for preprocessing - exclude ID and categorical columns
        X_train_numeric = self.X_train.select_dtypes(include=[np.number]).copy()
        X_test_numeric = self.X_test.select_dtypes(include=[np.number]).copy()
        
        logger.info(f"Selected {X_train_numeric.shape[1]} numeric features for preprocessing")
        logger.info(f"Excluded columns: {set(self.X_train.columns) - set(X_train_numeric.columns)}")
        
        # Fit preprocessing on training data
        self.X_train_processed = self.preprocessor.fit_transform(X_train_numeric, y_structured)
        self.X_test_processed = self.preprocessor.transform(X_test_numeric)
        
        logger.info(f"Processed training data shape: {self.X_train_processed.shape}")
        logger.info(f"Processed test data shape: {self.X_test_processed.shape}")
        
        self.pipeline_state['data_preprocessed'] = True
    
    def _train_models(self) -> None:
        """Train individual survival models and ensemble."""
        logger.info("Training Cox Proportional Hazards model...")
        
        # Convert to structured array for sksurv
        # y_train is numpy array with shape (n_samples, 2): [OS_YEARS, OS_STATUS]
        y_structured = np.array(
            [(bool(status), time) for time, status in self.y_train],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Train individual models
        cox_model = self.trainer.train_cox_model(self.X_train_processed, y_structured)
        self.trained_models['cox'] = cox_model
        
        logger.info("Training Random Survival Forest...")
        rsf_model = self.trainer.train_rsf_model(self.X_train_processed, y_structured)
        self.trained_models['rsf'] = rsf_model
        
        logger.info("Training XGBoost Cox model...")
        xgb_model = self.trainer.train_xgb_cox(self.X_train_processed, y_structured)
        self.trained_models['xgb'] = xgb_model
        
        logger.info("Training ensemble model...")
        # Add models to ensemble
        self.ensemble.add_model('cox', cox_model, fitted=True)
        self.ensemble.add_model('rsf', rsf_model, fitted=True)
        self.ensemble.add_model('xgb', xgb_model, fitted=True)
        
        # Fit ensemble
        self.ensemble.fit_ensemble(self.X_train_processed, y_structured)
        self.trained_models['ensemble'] = self.ensemble
        
        # Save models
        self._save_models()
        
        self.pipeline_state['models_trained'] = True
    
    def _evaluate_models(self) -> None:
        """Evaluate models using nested cross-validation."""
        logger.info("Running nested cross-validation evaluation...")
        
        # Convert to structured array
        # y_train is numpy array with shape (n_samples, 2): [OS_YEARS, OS_STATUS]
        y_structured = np.array(
            [(bool(status), time) for time, status in self.y_train],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Run nested CV for each model type
        model_configs = {
            'cox': {'model_type': 'cox'},
            'rsf': {'model_type': 'rsf'},
            'xgb': {'model_type': 'xgb'},
            'ensemble': {'model_type': 'ensemble'}
        }
        
        # Run nested CV evaluation with all models at once
        logger.info("Running nested cross-validation evaluation...")
        results = self.evaluator.nested_cv_evaluation(
            self.X_train_processed, 
            y_structured,
            models=model_configs
        )
        self.evaluation_results = results
        
        # Save evaluation results
        self._save_evaluation_results()
        
        self.pipeline_state['evaluation_completed'] = True
    
    def _generate_predictions(self) -> None:
        """Generate test set predictions and submission file."""
        logger.info("Generating test set predictions...")
        
        # Check for NaN values in test data and handle them
        logger.info(f"Test data shape before NaN check: {self.X_test_processed.shape}")
        nan_mask = pd.isna(self.X_test_processed).any(axis=1)
        if nan_mask.any():
            n_nan_rows = nan_mask.sum()
            logger.warning(f"Found {n_nan_rows} rows with NaN values in test data")
            
            # Fill NaN values with median from training data
            for col in self.X_test_processed.columns:
                if pd.isna(self.X_test_processed[col]).any():
                    # Use training data median for imputation
                    train_median = self.X_train_processed[col].median()
                    n_nan_col = pd.isna(self.X_test_processed[col]).sum()
                    logger.warning(f"Filling {n_nan_col} NaN values in column '{col}' with median: {train_median:.4f}")
                    # Use recommended pandas approach to avoid FutureWarning
                    self.X_test_processed.loc[:, col] = self.X_test_processed[col].fillna(train_median)
        
        # Verify no NaN values remain
        remaining_nans = pd.isna(self.X_test_processed).sum().sum()
        if remaining_nans > 0:
            logger.error(f"Still have {remaining_nans} NaN values after imputation")
            raise ValueError(f"Cannot proceed with {remaining_nans} NaN values in test data")
        
        logger.info("Test data NaN handling completed successfully")
        
        # Use ensemble model for final predictions
        risk_scores = self.ensemble.predict_risk_scores(self.X_test_processed)
        
        # Create predictions DataFrame with correct format
        predictions_df = pd.DataFrame({
            'ID': self.test_ids,
            'risk_score': risk_scores
        })
        
        # Generate submission file
        submission_generator = SubmissionGenerator()
        submission_path = self.results_dir / "submission.csv"
        
        # Use correct parameter names
        submission_results = submission_generator.generate_submission(
            predictions_df=predictions_df,
            output_path=str(submission_path),
            metadata={
                'experiment_name': self.config.experiment_name,
                'model_type': 'ensemble',
                'n_models': len(self.trained_models) if hasattr(self, 'trained_models') else 'unknown'
            }
        )
        
        # Save submission results
        results_path = self.results_dir / "submission_results.json"
        with open(results_path, 'w') as f:
            json.dump(submission_results, f, indent=2, default=str)
        
        logger.info(f"Submission file saved to: {submission_path}")
        logger.info(f"Submission results saved to: {results_path}")
        logger.info(f"Generated predictions for {len(predictions_df)} patients")
        
        self.pipeline_state['predictions_generated'] = True
    
    def _generate_comprehensive_report(self) -> None:
        """Generate comprehensive model validation report with visualizations."""
        logger.info("Generating comprehensive validation report...")
        
        # Convert to structured array
        # y_train is numpy array with shape (n_samples, 2): [OS_YEARS, OS_STATUS]
        y_structured = np.array(
            [(bool(status), time) for time, status in self.y_train],
            dtype=[('event', bool), ('time', float)]
        )
        
        # Get feature names if available
        feature_names = None
        if hasattr(self.X_train_processed, 'columns'):
            feature_names = list(self.X_train_processed.columns)
        elif hasattr(self.X_train, 'columns'):
            feature_names = list(self.X_train.columns)
        else:
            # Generate generic feature names
            n_features = self.X_train_processed.shape[1]
            feature_names = [f'feature_{i}' for i in range(n_features)]
        
        # Generate comprehensive report
        report_results = self.reporter.generate_comprehensive_report(
            models=self.trained_models,
            X_test=self.X_test_processed,
            y_test=y_structured,
            X_train=self.X_train_processed,
            y_train=y_structured,
            feature_names=feature_names,
            cv_results=self.evaluation_results
        )
        
        # Save final submission validation
        if hasattr(self, 'test_ids') and self.test_ids is not None:
            self._validate_final_submission()
        
        logger.info("Comprehensive validation report completed")
    
    def _validate_final_submission(self) -> None:
        """Validate final submission file and generate summary statistics."""
        logger.info("Validating final submission file...")
        
        submission_path = self.results_dir / "submission.csv"
        
        if submission_path.exists():
            try:
                # Load and validate submission
                submission_df = pd.read_csv(submission_path)
                
                # Validation checks
                validation_results = {
                    'file_exists': True,
                    'required_columns': ['ID', 'risk_score'],
                    'validation_checks': {}
                }
                
                # Check required columns
                missing_cols = [col for col in validation_results['required_columns'] 
                              if col not in submission_df.columns]
                validation_results['validation_checks']['missing_columns'] = missing_cols
                
                # Check for missing values
                missing_values = submission_df.isnull().sum().to_dict()
                validation_results['validation_checks']['missing_values'] = missing_values
                
                # Check ID completeness
                expected_ids = set(self.test_ids)
                actual_ids = set(submission_df['ID'])
                missing_ids = expected_ids - actual_ids
                extra_ids = actual_ids - expected_ids
                
                validation_results['validation_checks']['missing_ids'] = list(missing_ids)
                validation_results['validation_checks']['extra_ids'] = list(extra_ids)
                
                # Risk score statistics
                if 'risk_score' in submission_df.columns:
                    risk_scores = submission_df['risk_score']
                    validation_results['risk_score_stats'] = {
                        'count': len(risk_scores),
                        'mean': float(risk_scores.mean()),
                        'std': float(risk_scores.std()),
                        'min': float(risk_scores.min()),
                        'max': float(risk_scores.max()),
                        'median': float(risk_scores.median()),
                        'has_nan': bool(risk_scores.isnull().any()),
                        'has_inf': bool(np.isinf(risk_scores).any())
                    }
                
                # Overall validation status
                validation_results['is_valid'] = (
                    len(missing_cols) == 0 and
                    len(missing_ids) == 0 and
                    not submission_df.isnull().any().any() and
                    not np.isinf(submission_df['risk_score']).any()
                )
                
                # Save validation results
                validation_path = self.results_dir / "submission_validation.json"
                with open(validation_path, 'w') as f:
                    json.dump(validation_results, f, indent=2, default=str)
                
                # Log validation summary
                if validation_results['is_valid']:
                    logger.info("✓ Submission file validation PASSED")
                else:
                    logger.warning("✗ Submission file validation FAILED")
                    if missing_cols:
                        logger.warning(f"Missing columns: {missing_cols}")
                    if missing_ids:
                        logger.warning(f"Missing patient IDs: {len(missing_ids)}")
                
                logger.info(f"Submission validation results saved to: {validation_path}")
                
            except Exception as e:
                logger.error(f"Error validating submission file: {e}")
        else:
            logger.warning("Submission file not found for validation")
    
    def _save_models(self) -> None:
        """Save trained models to disk."""
        for model_name, model in self.trained_models.items():
            model_path = self.models_dir / f"{model_name}_model.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} model to: {model_path}")
    
    def _save_evaluation_results(self) -> None:
        """Save evaluation results to disk."""
        results_path = self.results_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to: {results_path}")
    
    def _format_time(self, seconds: float) -> str:
        """Format time in seconds to human-readable format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"
    
    def load_models(self) -> None:
        """Load previously trained models from disk."""
        for model_name in ['cox', 'rsf', 'xgb', 'ensemble']:
            model_path = self.models_dir / f"{model_name}_model.pkl"
            if model_path.exists():
                self.trained_models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded {model_name} model from: {model_path}")
            else:
                logger.warning(f"Model file not found: {model_path}")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status and progress."""
        return {
            'pipeline_state': self.pipeline_state,
            'experiment_name': self.config.experiment_name,
            'output_directory': str(self.experiment_dir),
            'trained_models': list(self.trained_models.keys()),
            'evaluation_completed': bool(self.evaluation_results)
        }