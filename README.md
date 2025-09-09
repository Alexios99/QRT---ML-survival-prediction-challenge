# AML Survival Prediction Pipeline

A comprehensive survival modeling pipeline for Acute Myeloid Leukemia (AML) risk ranking using clinical and molecular data.

## Project Structure

```
aml-survival-prediction/
├── src/                          # Main source code
│   ├── data/                     # Data loading and validation
│   ├── preprocessing/            # Feature engineering and preprocessing
│   ├── models/                   # Survival modeling implementations
│   └── evaluation/               # Model evaluation and validation
├── config/                       # Configuration management
│   ├── config.py                 # Configuration classes and manager
│   ├── logging_config.py         # Logging setup
│   └── default_config.yaml       # Default configuration file
├── tests/                        # Test suite
├── logs/                         # Log files (created automatically)
├── outputs/                      # Experiment outputs (created automatically)
├── main.py                       # Main pipeline entry point
├── requirements.txt              # Python dependencies
└── setup.py                      # Package setup
```

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Install the package in development mode:
```bash
pip install -e .
```

## Usage

Run the main pipeline:
```bash
python main.py
```

## Dependencies

### Core Survival Analysis Libraries
- **scikit-survival**: Comprehensive survival analysis toolkit
- **lifelines**: Survival analysis and reliability engineering
- **xgboost**: Gradient boosting with Cox loss support

### Data Science Stack
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning utilities
- **matplotlib/seaborn**: Visualization

### Configuration and Logging
- **pyyaml**: YAML configuration files
- **python-dotenv**: Environment variable management

## Configuration

The pipeline uses YAML configuration files for reproducible experiments. See `config/default_config.yaml` for the default settings.

Key configuration sections:
- **data**: Data file paths and validation parameters
- **model**: Model hyperparameters and cross-validation settings
- **evaluation**: Evaluation metrics and bootstrap parameters

## Logging

Comprehensive logging is configured automatically with both console and file output. Log files are saved to the `logs/` directory with timestamps.

## Development

Run tests:
```bash
pytest tests/
```

Code formatting:
```bash
black src/ tests/
flake8 src/ tests/
```