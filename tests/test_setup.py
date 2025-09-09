"""
Test basic project setup and configuration.
"""
import pytest
import os
import sys
from pathlib import Path

# Add src to Python path for testing
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from config.config import ConfigManager, ExperimentConfig
from config.logging_config import setup_logging, get_logger


def test_config_loading():
    """Test configuration loading and default values."""
    config_manager = ConfigManager()
    config = config_manager.load_config()
    
    assert isinstance(config, ExperimentConfig)
    assert config.experiment_name == "aml_survival_baseline"
    assert config.random_seed == 42
    assert config.data.clinical_train_path == "X_train/clinical_train.csv"
    assert config.model.n_cv_folds == 5
    assert config.evaluation.evaluation_time == 7.0


def test_config_from_file():
    """Test loading configuration from YAML file."""
    config_path = "config/default_config.yaml"
    if os.path.exists(config_path):
        config_manager = ConfigManager(config_path)
        config = config_manager.load_config()
        
        assert isinstance(config, ExperimentConfig)
        assert config.experiment_name == "aml_survival_baseline"


def test_logging_setup():
    """Test logging configuration."""
    # Test basic logging setup
    setup_logging(log_level="DEBUG", log_dir="test_logs")
    logger = get_logger("test_module")
    
    assert logger is not None
    logger.info("Test log message")
    
    # Clean up test logs
    import shutil
    if os.path.exists("test_logs"):
        shutil.rmtree("test_logs")


def test_directory_structure():
    """Test that required directories and files exist."""
    required_dirs = [
        "src",
        "src/data",
        "src/preprocessing", 
        "src/models",
        "src/evaluation",
        "config",
        "tests"
    ]
    
    for dir_path in required_dirs:
        assert os.path.exists(dir_path), f"Directory {dir_path} should exist"
        assert os.path.exists(os.path.join(dir_path, "__init__.py")), f"__init__.py should exist in {dir_path}"


def test_requirements_file():
    """Test that requirements.txt exists and contains expected packages."""
    assert os.path.exists("requirements.txt")
    
    with open("requirements.txt", "r") as f:
        requirements = f.read()
    
    expected_packages = [
        "scikit-survival",
        "lifelines", 
        "xgboost",
        "pandas",
        "numpy",
        "scikit-learn"
    ]
    
    for package in expected_packages:
        assert package in requirements, f"Package {package} should be in requirements.txt"