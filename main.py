#!/usr/bin/env python3
"""
Main entry point for AML survival prediction pipeline.
"""
import os
import sys
import argparse
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from config.logging_config import setup_logging, get_logger
from config.config import ConfigManager
from src.pipeline.orchestrator import PipelineOrchestrator
from src.utils.config_validator import ConfigValidator


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="AML Survival Prediction Pipeline")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default_config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--experiment-name",
        type=str,
        help="Override experiment name from config"
    )
    
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training (use existing models)"
    )
    
    parser.add_argument(
        "--skip-evaluation",
        action="store_true", 
        help="Skip model evaluation"
    )
    
    parser.add_argument(
        "--skip-prediction",
        action="store_true",
        help="Skip prediction generation"
    )
    
    parser.add_argument(
        "--load-models",
        action="store_true",
        help="Load previously trained models"
    )
    
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate configuration and data, don't run pipeline"
    )
    
    return parser.parse_args()


def main():
    """Main pipeline execution."""
    # Parse command line arguments
    args = parse_arguments()
    
    # Load configuration
    config_manager = ConfigManager(args.config)
    config = config_manager.load_config()
    
    # Override experiment name if provided
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    
    # Setup logging
    setup_logging(log_level=config.log_level)
    logger = get_logger(__name__)
    
    logger.info("=" * 80)
    logger.info("AML SURVIVAL PREDICTION PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Experiment: {config.experiment_name}")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info(f"Random seed: {config.random_seed}")
    logger.info(f"Configuration file: {args.config}")
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Save configuration to output directory
    config_output_path = os.path.join(config.output_dir, config.experiment_name, "experiment_config.yaml")
    os.makedirs(os.path.dirname(config_output_path), exist_ok=True)
    config_manager.save_config(config, config_output_path)
    logger.info(f"Configuration saved to: {config_output_path}")
    
    try:
        # Validate configuration
        logger.info("Validating configuration and data...")
        validator = ConfigValidator()
        validation_report = validator.generate_validation_report(config)
        
        # Print validation report
        print(validation_report)
        
        # Save validation report
        validation_path = os.path.join(config.output_dir, config.experiment_name, "validation_report.txt")
        os.makedirs(os.path.dirname(validation_path), exist_ok=True)
        with open(validation_path, 'w') as f:
            f.write(validation_report)
        
        # Check if validation passed
        config_valid, config_errors, config_warnings = validator.validate_config(config)
        data_valid, data_errors, data_warnings = validator.validate_data_files(config)
        
        if not (config_valid and data_valid):
            logger.error("Configuration or data validation failed. Please fix errors before proceeding.")
            return 1
        
        if args.validate_only:
            logger.info("Validation completed successfully. Exiting as requested.")
            return 0
        
        # Initialize pipeline orchestrator
        orchestrator = PipelineOrchestrator(config)
        
        # Load existing models if requested
        if args.load_models:
            logger.info("Loading existing models...")
            orchestrator.load_models()
        
        # Run complete pipeline
        results = orchestrator.run_complete_pipeline(
            train_models=not args.skip_training,
            evaluate_models=not args.skip_evaluation,
            generate_predictions=not args.skip_prediction
        )
        
        # Print final status
        status = orchestrator.get_pipeline_status()
        logger.info("=" * 80)
        logger.info("PIPELINE STATUS SUMMARY")
        logger.info("=" * 80)
        for step, completed in status['pipeline_state'].items():
            status_str = "✓ COMPLETED" if completed else "✗ PENDING"
            logger.info(f"{step.replace('_', ' ').title()}: {status_str}")
        
        logger.info("=" * 80)
        logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        logger.error("Check the logs for detailed error information")
        return 1


if __name__ == "__main__":
    sys.exit(main())