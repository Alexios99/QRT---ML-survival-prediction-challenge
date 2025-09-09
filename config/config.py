"""
Configuration management for AML survival prediction pipeline.
"""
import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class DataConfig:
    """Data-related configuration parameters."""
    clinical_train_path: str = "X_train/clinical_train.csv"
    molecular_train_path: str = "X_train/molecular_train.csv"
    target_train_path: str = "target_train.csv"
    clinical_test_path: str = "X_test/clinical_test.csv"
    molecular_test_path: str = "X_test/molecular_test.csv"
    
    # Data validation parameters
    max_missing_rate: float = 0.5
    min_patients_per_site: int = 10


@dataclass
class ModelConfig:
    """Model training configuration parameters."""
    # Cross-validation settings
    n_cv_folds: int = 5
    n_inner_cv_folds: int = 3
    random_state: int = 42
    
    # Cox model parameters
    cox_alpha_range: list = None
    cox_l1_ratio_range: list = None
    
    # Random Survival Forest parameters
    rsf_n_estimators_range: list = None
    rsf_max_depth_range: list = None
    rsf_min_samples_split_range: list = None
    
    # XGBoost parameters
    xgb_learning_rate_range: list = None
    xgb_max_depth_range: list = None
    xgb_subsample_range: list = None
    xgb_n_estimators_range: list = None
    xgb_reg_alpha_range: list = None
    xgb_reg_lambda_range: list = None
    
    def __post_init__(self):
        """Set default parameter ranges if not provided."""
        if self.cox_alpha_range is None:
            self.cox_alpha_range = [0.001, 0.01, 0.1, 1.0, 10.0]
        if self.cox_l1_ratio_range is None:
            self.cox_l1_ratio_range = [0.0, 0.1, 0.5, 0.7, 0.9, 1.0]
        if self.rsf_n_estimators_range is None:
            self.rsf_n_estimators_range = [50, 100, 200, 500]
        if self.rsf_max_depth_range is None:
            self.rsf_max_depth_range = [3, 5, 10, None]
        if self.rsf_min_samples_split_range is None:
            self.rsf_min_samples_split_range = [2, 5, 10, 20]
        if self.xgb_learning_rate_range is None:
            self.xgb_learning_rate_range = [0.01, 0.05, 0.1, 0.2]
        if self.xgb_max_depth_range is None:
            self.xgb_max_depth_range = [3, 5, 7, 10]
        if self.xgb_subsample_range is None:
            self.xgb_subsample_range = [0.6, 0.8, 1.0]
        if self.xgb_n_estimators_range is None:
            self.xgb_n_estimators_range = [100, 200, 500]
        if self.xgb_reg_alpha_range is None:
            self.xgb_reg_alpha_range = [0.0, 0.1, 1.0]
        if self.xgb_reg_lambda_range is None:
            self.xgb_reg_lambda_range = [0.0, 0.1, 1.0]


@dataclass
class EvaluationConfig:
    """Evaluation configuration parameters."""
    # Primary evaluation metric
    evaluation_time: float = 7.0  # years
    
    # Bootstrap parameters for confidence intervals
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    
    # Calibration assessment
    calibration_bins: int = 10


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    # Experiment metadata
    experiment_name: str = "aml_survival_baseline"
    output_dir: str = "outputs"
    
    # Reproducibility
    random_seed: int = 42
    
    # Logging
    log_level: str = "INFO"
    
    # Component configurations
    data: DataConfig = None
    model: ModelConfig = None
    evaluation: EvaluationConfig = None
    
    def __post_init__(self):
        """Initialize sub-configurations if not provided."""
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()


class ConfigManager:
    """Manages configuration loading and saving."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file (YAML)
        """
        self.config_path = config_path
        self._config = None
    
    def load_config(self, config_path: Optional[str] = None) -> ExperimentConfig:
        """
        Load configuration from file or create default.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Loaded configuration object
        """
        if config_path:
            self.config_path = config_path
            
        if self.config_path and os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            
            # Convert nested dictionaries to dataclass objects
            data_config = DataConfig(**config_dict.get('data', {}))
            model_config = ModelConfig(**config_dict.get('model', {}))
            eval_config = EvaluationConfig(**config_dict.get('evaluation', {}))
            
            # Create main config
            main_config_dict = {k: v for k, v in config_dict.items() 
                              if k not in ['data', 'model', 'evaluation']}
            
            self._config = ExperimentConfig(
                data=data_config,
                model=model_config,
                evaluation=eval_config,
                **main_config_dict
            )
        else:
            # Create default configuration
            self._config = ExperimentConfig()
            
        return self._config
    
    def save_config(self, config: ExperimentConfig, output_path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration object to save
            output_path: Path to save configuration file
        """
        # Convert dataclass to dictionary
        config_dict = asdict(config)
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    @property
    def config(self) -> ExperimentConfig:
        """Get current configuration."""
        if self._config is None:
            self._config = self.load_config()
        return self._config


# Global configuration instance
config_manager = ConfigManager()


def get_config() -> ExperimentConfig:
    """Get the global configuration instance."""
    return config_manager.config