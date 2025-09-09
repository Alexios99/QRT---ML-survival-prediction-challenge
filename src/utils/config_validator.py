"""
Configuration validation utilities for AML survival prediction pipeline.

This module provides utilities for validating experiment configurations,
checking data paths, and ensuring reproducible experiment settings.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging
import yaml
import pandas as pd

from config.config import ExperimentConfig

logger = logging.getLogger(__name__)


class ConfigValidator:
    """
    Validates experiment configurations and data availability.
    
    Ensures that all required files exist, configuration parameters are valid,
    and experiment settings are consistent for reproducible results.
    """
    
    def __init__(self):
        """Initialize the configuration validator."""
        self.validation_errors = []
        self.validation_warnings = []
    
    def validate_config(self, config: ExperimentConfig) -> Tuple[bool, List[str], List[str]]:
        """
        Validate complete experiment configuration.
        
        Args:
            config: Experiment configuration to validate
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        self.validation_errors = []
        self.validation_warnings = []
        
        # Validate basic configuration
        self._validate_basic_config(config)
        
        # Validate data configuration
        self._validate_data_config(config.data)
        
        # Validate model configuration
        self._validate_model_config(config.model)
        
        # Validate evaluation configuration
        self._validate_evaluation_config(config.evaluation)
        
        # Check for consistency issues
        self._validate_consistency(config)
        
        is_valid = len(self.validation_errors) == 0
        
        return is_valid, self.validation_errors.copy(), self.validation_warnings.copy()
    
    def _validate_basic_config(self, config: ExperimentConfig) -> None:
        """Validate basic experiment configuration."""
        # Check experiment name
        if not config.experiment_name or not isinstance(config.experiment_name, str):
            self.validation_errors.append("experiment_name must be a non-empty string")
        elif not config.experiment_name.replace('_', '').replace('-', '').isalnum():
            self.validation_warnings.append(
                "experiment_name contains special characters that may cause issues"
            )
        
        # Check output directory
        if not config.output_dir:
            self.validation_errors.append("output_dir must be specified")
        else:
            try:
                os.makedirs(config.output_dir, exist_ok=True)
            except Exception as e:
                self.validation_errors.append(f"Cannot create output directory: {e}")
        
        # Check random seed
        if not isinstance(config.random_seed, int) or config.random_seed < 0:
            self.validation_errors.append("random_seed must be a non-negative integer")
        
        # Check log level
        valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if config.log_level not in valid_log_levels:
            self.validation_errors.append(f"log_level must be one of {valid_log_levels}")
    
    def _validate_data_config(self, data_config) -> None:
        """Validate data configuration and file availability."""
        required_files = [
            ('clinical_train_path', 'Clinical training data'),
            ('molecular_train_path', 'Molecular training data'),
            ('target_train_path', 'Target training data'),
            ('clinical_test_path', 'Clinical test data'),
            ('molecular_test_path', 'Molecular test data')
        ]
        
        for attr_name, description in required_files:
            file_path = getattr(data_config, attr_name, None)
            
            if not file_path:
                self.validation_errors.append(f"{description} path not specified")
                continue
            
            if not os.path.exists(file_path):
                self.validation_errors.append(f"{description} file not found: {file_path}")
                continue
            
            # Check file is readable and not empty
            try:
                file_size = os.path.getsize(file_path)
                if file_size == 0:
                    self.validation_errors.append(f"{description} file is empty: {file_path}")
                elif file_size < 100:  # Very small file
                    self.validation_warnings.append(f"{description} file is very small: {file_path}")
            except Exception as e:
                self.validation_errors.append(f"Cannot access {description} file: {e}")
        
        # Validate data parameters
        if not isinstance(data_config.max_missing_rate, (int, float)) or not 0 <= data_config.max_missing_rate <= 1:
            self.validation_errors.append("max_missing_rate must be between 0 and 1")
        
        if not isinstance(data_config.min_patients_per_site, int) or data_config.min_patients_per_site < 1:
            self.validation_errors.append("min_patients_per_site must be a positive integer")
    
    def _validate_model_config(self, model_config) -> None:
        """Validate model configuration parameters."""
        # Cross-validation parameters
        if not isinstance(model_config.n_cv_folds, int) or model_config.n_cv_folds < 2:
            self.validation_errors.append("n_cv_folds must be an integer >= 2")
        
        if not isinstance(model_config.n_inner_cv_folds, int) or model_config.n_inner_cv_folds < 2:
            self.validation_errors.append("n_inner_cv_folds must be an integer >= 2")
        
        if model_config.n_inner_cv_folds >= model_config.n_cv_folds:
            self.validation_warnings.append(
                "n_inner_cv_folds should typically be less than n_cv_folds"
            )
        
        # Random state
        if not isinstance(model_config.random_state, int) or model_config.random_state < 0:
            self.validation_errors.append("model random_state must be a non-negative integer")
        
        # Hyperparameter ranges
        self._validate_hyperparameter_ranges(model_config)
    
    def _validate_hyperparameter_ranges(self, model_config) -> None:
        """Validate hyperparameter ranges for all models."""
        # Cox model parameters
        if not isinstance(model_config.cox_alpha_range, list) or len(model_config.cox_alpha_range) == 0:
            self.validation_errors.append("cox_alpha_range must be a non-empty list")
        elif not all(isinstance(x, (int, float)) and x > 0 for x in model_config.cox_alpha_range):
            self.validation_errors.append("cox_alpha_range must contain positive numbers")
        
        if not isinstance(model_config.cox_l1_ratio_range, list) or len(model_config.cox_l1_ratio_range) == 0:
            self.validation_errors.append("cox_l1_ratio_range must be a non-empty list")
        elif not all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in model_config.cox_l1_ratio_range):
            self.validation_errors.append("cox_l1_ratio_range must contain values between 0 and 1")
        
        # RSF parameters
        if not isinstance(model_config.rsf_n_estimators_range, list) or len(model_config.rsf_n_estimators_range) == 0:
            self.validation_errors.append("rsf_n_estimators_range must be a non-empty list")
        elif not all(isinstance(x, int) and x > 0 for x in model_config.rsf_n_estimators_range):
            self.validation_errors.append("rsf_n_estimators_range must contain positive integers")
        
        # Check for reasonable ranges
        if max(model_config.rsf_n_estimators_range) > 1000:
            self.validation_warnings.append("Very large n_estimators may cause long training times")
        
        # XGBoost parameters
        xgb_params = [
            ('xgb_learning_rate_range', 0, 1, "learning rates between 0 and 1"),
            ('xgb_subsample_range', 0, 1, "subsample ratios between 0 and 1"),
            ('xgb_reg_alpha_range', 0, float('inf'), "non-negative regularization values"),
            ('xgb_reg_lambda_range', 0, float('inf'), "non-negative regularization values")
        ]
        
        for param_name, min_val, max_val, description in xgb_params:
            param_range = getattr(model_config, param_name, [])
            if not isinstance(param_range, list) or len(param_range) == 0:
                self.validation_errors.append(f"{param_name} must be a non-empty list")
            elif not all(isinstance(x, (int, float)) and min_val <= x <= max_val for x in param_range):
                self.validation_errors.append(f"{param_name} must contain {description}")
    
    def _validate_evaluation_config(self, eval_config) -> None:
        """Validate evaluation configuration parameters."""
        # Evaluation time
        if not isinstance(eval_config.evaluation_time, (int, float)) or eval_config.evaluation_time <= 0:
            self.validation_errors.append("evaluation_time must be a positive number")
        
        if eval_config.evaluation_time > 20:
            self.validation_warnings.append("evaluation_time > 20 years may be unrealistic for AML")
        
        # Bootstrap parameters
        if not isinstance(eval_config.n_bootstrap, int) or eval_config.n_bootstrap < 100:
            self.validation_errors.append("n_bootstrap must be an integer >= 100")
        
        if eval_config.n_bootstrap > 10000:
            self.validation_warnings.append("Very large n_bootstrap may cause long computation times")
        
        # Confidence level
        if not isinstance(eval_config.confidence_level, (int, float)) or not 0 < eval_config.confidence_level < 1:
            self.validation_errors.append("confidence_level must be between 0 and 1")
        
        # Calibration bins
        if not isinstance(eval_config.calibration_bins, int) or eval_config.calibration_bins < 2:
            self.validation_errors.append("calibration_bins must be an integer >= 2")
    
    def _validate_consistency(self, config: ExperimentConfig) -> None:
        """Validate consistency across configuration sections."""
        # Check random seeds are consistent
        if config.random_seed != config.model.random_state:
            self.validation_warnings.append(
                "Main random_seed differs from model.random_state - may affect reproducibility"
            )
        
        # Check CV folds are reasonable for expected data size
        if config.model.n_cv_folds > 10:
            self.validation_warnings.append(
                "Large number of CV folds may not be suitable for small datasets"
            )
    
    def validate_data_files(self, config: ExperimentConfig) -> Tuple[bool, List[str], List[str]]:
        """
        Validate data files can be loaded and have expected structure.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        errors = []
        warnings = []
        
        try:
            # Check clinical training data
            clinical_train = pd.read_csv(config.data.clinical_train_path)
            required_clinical_cols = ['ID', 'CENTER', 'BM_BLAST', 'WBC', 'CYTOGENETICS']
            missing_cols = [col for col in required_clinical_cols if col not in clinical_train.columns]
            if missing_cols:
                errors.append(f"Clinical training data missing columns: {missing_cols}")
            
            # Check molecular training data
            molecular_train = pd.read_csv(config.data.molecular_train_path)
            required_molecular_cols = ['ID', 'GENE', 'VAF', 'EFFECT']
            missing_cols = [col for col in required_molecular_cols if col not in molecular_train.columns]
            if missing_cols:
                errors.append(f"Molecular training data missing columns: {missing_cols}")
            
            # Check target data
            target_train = pd.read_csv(config.data.target_train_path)
            required_target_cols = ['ID', 'OS_YEARS', 'OS_STATUS']
            missing_cols = [col for col in required_target_cols if col not in target_train.columns]
            if missing_cols:
                errors.append(f"Target data missing columns: {missing_cols}")
            
            # Check ID consistency
            clinical_ids = set(clinical_train['ID'])
            target_ids = set(target_train['ID'])
            molecular_ids = set(molecular_train['ID'])
            
            if not clinical_ids == target_ids:
                errors.append("Clinical and target data have different patient IDs")
            
            if not molecular_ids.issubset(clinical_ids):
                warnings.append("Some molecular data patients not in clinical data")
            
            # Check data quality
            if clinical_train['ID'].duplicated().any():
                errors.append("Duplicate patient IDs in clinical data")
            
            if target_train['ID'].duplicated().any():
                errors.append("Duplicate patient IDs in target data")
            
            # Check survival data validity
            if (target_train['OS_YEARS'] <= 0).any():
                errors.append("Negative or zero survival times found")
            
            if not target_train['OS_STATUS'].isin([0, 1]).all():
                errors.append("OS_STATUS must be 0 (censored) or 1 (event)")
            
            # Check test data structure
            clinical_test = pd.read_csv(config.data.clinical_test_path)
            molecular_test = pd.read_csv(config.data.molecular_test_path)
            
            if not all(col in clinical_test.columns for col in required_clinical_cols):
                errors.append("Test clinical data missing required columns")
            
            if not all(col in molecular_test.columns for col in required_molecular_cols):
                errors.append("Test molecular data missing required columns")
            
        except Exception as e:
            errors.append(f"Error validating data files: {e}")
        
        is_valid = len(errors) == 0
        return is_valid, errors, warnings
    
    def generate_validation_report(self, config: ExperimentConfig) -> str:
        """
        Generate a comprehensive validation report.
        
        Args:
            config: Configuration to validate
            
        Returns:
            Formatted validation report string
        """
        config_valid, config_errors, config_warnings = self.validate_config(config)
        data_valid, data_errors, data_warnings = self.validate_data_files(config)
        
        report = []
        report.append("=" * 80)
        report.append("CONFIGURATION VALIDATION REPORT")
        report.append("=" * 80)
        report.append(f"Experiment: {config.experiment_name}")
        report.append(f"Validation Time: {pd.Timestamp.now()}")
        report.append("")
        
        # Overall status
        overall_valid = config_valid and data_valid
        status = "✓ PASSED" if overall_valid else "✗ FAILED"
        report.append(f"Overall Status: {status}")
        report.append("")
        
        # Configuration validation
        report.append("Configuration Validation:")
        if config_errors:
            report.append("  Errors:")
            for error in config_errors:
                report.append(f"    - {error}")
        if config_warnings:
            report.append("  Warnings:")
            for warning in config_warnings:
                report.append(f"    - {warning}")
        if not config_errors and not config_warnings:
            report.append("  ✓ No issues found")
        report.append("")
        
        # Data validation
        report.append("Data Validation:")
        if data_errors:
            report.append("  Errors:")
            for error in data_errors:
                report.append(f"    - {error}")
        if data_warnings:
            report.append("  Warnings:")
            for warning in data_warnings:
                report.append(f"    - {warning}")
        if not data_errors and not data_warnings:
            report.append("  ✓ No issues found")
        
        report.append("=" * 80)
        
        return "\n".join(report)