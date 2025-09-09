"""
Submission file generation for AML survival prediction challenge.

This module implements CSV output generation with proper validation,
risk score interpretation, and summary statistics for challenge submission.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class SubmissionGenerator:
    """
    Generator for challenge submission files with validation and statistics.
    
    This class handles CSV output generation with ID and risk_score columns,
    validates submission format compliance, and provides risk score interpretation.
    """
    
    def __init__(self, 
                 submission_format: str = 'challenge',
                 validate_format: bool = True):
        """
        Initialize the submission generator.
        
        Args:
            submission_format: Format type ('challenge', 'standard')
            validate_format: Whether to validate submission format
        """
        self.submission_format = submission_format
        self.validate_format = validate_format
        
        # Define expected submission schema
        self.required_columns = ['ID', 'risk_score']
        self.column_types = {
            'ID': str,
            'risk_score': float
        }
        
        logger.info(f"Initialized submission generator with format: {submission_format}")
    
    def generate_submission(self, 
                          predictions_df: pd.DataFrame,
                          output_path: str,
                          metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate submission file with validation and statistics.
        
        Args:
            predictions_df: DataFrame with ID and risk_score columns
            output_path: Path for output CSV file
            metadata: Optional metadata to include in summary
            
        Returns:
            Dictionary with submission statistics and validation results
        """
        logger.info(f"Generating submission file: {output_path}")
        
        # Validate input predictions
        self._validate_predictions_input(predictions_df)
        
        # Prepare submission DataFrame
        submission_df = self._prepare_submission_dataframe(predictions_df)
        
        # Validate submission format
        validation_results = self._validate_submission_format(submission_df)
        
        # Generate risk score interpretation
        interpretation = self._interpret_risk_scores(submission_df['risk_score'])
        
        # Generate summary statistics
        summary_stats = self._generate_summary_statistics(submission_df, metadata)
        
        # Write submission file
        self._write_submission_file(submission_df, output_path)
        
        # Write summary report
        report_path = self._write_summary_report(
            output_path, validation_results, interpretation, summary_stats
        )
        
        # Compile results
        results = {
            'submission_path': str(output_path),
            'report_path': str(report_path),
            'validation_results': validation_results,
            'interpretation': interpretation,
            'summary_stats': summary_stats,
            'n_predictions': len(submission_df)
        }
        
        logger.info(f"Submission generated successfully: {len(submission_df)} predictions")
        
        return results
    
    def _validate_predictions_input(self, predictions_df: pd.DataFrame) -> None:
        """Validate input predictions DataFrame."""
        if not isinstance(predictions_df, pd.DataFrame):
            raise TypeError("predictions_df must be a pandas DataFrame")
        
        # Check required columns
        missing_cols = set(self.required_columns) - set(predictions_df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Check for empty DataFrame
        if len(predictions_df) == 0:
            raise ValueError("predictions_df is empty")
        
        # Check for duplicate IDs
        if predictions_df['ID'].duplicated().any():
            duplicates = predictions_df[predictions_df['ID'].duplicated()]['ID'].tolist()
            raise ValueError(f"Duplicate patient IDs found: {duplicates}")
        
        logger.debug("Input predictions validation passed")
    
    def _prepare_submission_dataframe(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and clean submission DataFrame."""
        # Create clean copy with only required columns
        submission_df = predictions_df[self.required_columns].copy()
        
        # Ensure proper data types
        submission_df['ID'] = submission_df['ID'].astype(str)
        submission_df['risk_score'] = pd.to_numeric(submission_df['risk_score'], errors='coerce')
        
        # Check for NaN risk scores after conversion
        nan_scores = submission_df['risk_score'].isna()
        if nan_scores.any():
            nan_ids = submission_df.loc[nan_scores, 'ID'].tolist()
            logger.warning(f"NaN risk scores found for IDs: {nan_ids}")
            # Replace NaN with median risk score
            median_score = submission_df['risk_score'].median()
            submission_df.loc[nan_scores, 'risk_score'] = median_score
            logger.warning(f"Replaced NaN risk scores with median: {median_score:.4f}")
        
        # Sort by ID for consistent output
        submission_df = submission_df.sort_values('ID').reset_index(drop=True)
        
        return submission_df
    
    def _validate_submission_format(self, submission_df: pd.DataFrame) -> Dict[str, Any]:
        """Validate submission format compliance."""
        validation_results = {
            'format_valid': True,
            'errors': [],
            'warnings': []
        }
        
        if not self.validate_format:
            return validation_results
        
        # Check column names
        if list(submission_df.columns) != self.required_columns:
            validation_results['format_valid'] = False
            validation_results['errors'].append(
                f"Column names must be exactly {self.required_columns}, got {list(submission_df.columns)}"
            )
        
        # Check data types
        for col, expected_type in self.column_types.items():
            if col in submission_df.columns:
                if expected_type == str and submission_df[col].dtype != 'object':
                    validation_results['warnings'].append(
                        f"Column {col} should be string type, got {submission_df[col].dtype}"
                    )
                elif expected_type == float and not np.issubdtype(submission_df[col].dtype, np.number):
                    validation_results['format_valid'] = False
                    validation_results['errors'].append(
                        f"Column {col} should be numeric, got {submission_df[col].dtype}"
                    )
        
        # Check ID format (should start with 'P') - only if ID column exists
        if 'ID' in submission_df.columns:
            invalid_ids = submission_df[~submission_df['ID'].str.startswith('P', na=False)]
            if len(invalid_ids) > 0:
                validation_results['warnings'].append(
                    f"Found {len(invalid_ids)} IDs not starting with 'P'"
                )
        
        # Check risk score range - only if risk_score column exists
        if 'risk_score' in submission_df.columns:
            risk_scores = submission_df['risk_score']
            if risk_scores.min() < 0:
                validation_results['warnings'].append(
                    f"Negative risk scores found (min: {risk_scores.min():.4f})"
                )
            
            # Check for infinite values
            infinite_scores = np.isinf(risk_scores)
            if infinite_scores.any():
                validation_results['format_valid'] = False
                validation_results['errors'].append(
                    f"Infinite risk scores found: {infinite_scores.sum()} values"
                )
            
            # Check for extremely large values
            large_scores = risk_scores > 1000
            if large_scores.any():
                validation_results['warnings'].append(
                    f"Very large risk scores found (max: {risk_scores.max():.4f})"
                )
        
        return validation_results
    
    def _interpret_risk_scores(self, risk_scores: pd.Series) -> Dict[str, Any]:
        """Generate risk score interpretation and summary."""
        interpretation = {
            'score_distribution': {
                'mean': float(risk_scores.mean()),
                'median': float(risk_scores.median()),
                'std': float(risk_scores.std()),
                'min': float(risk_scores.min()),
                'max': float(risk_scores.max()),
                'q25': float(risk_scores.quantile(0.25)),
                'q75': float(risk_scores.quantile(0.75)),
                'iqr': float(risk_scores.quantile(0.75) - risk_scores.quantile(0.25))
            },
            'risk_categories': self._categorize_risk_scores(risk_scores),
            'score_interpretation': self._generate_score_interpretation(risk_scores)
        }
        
        return interpretation
    
    def _categorize_risk_scores(self, risk_scores: pd.Series) -> Dict[str, Any]:
        """Categorize patients into risk groups."""
        # Define risk categories based on percentiles
        percentiles = [0, 25, 50, 75, 100]
        thresholds = risk_scores.quantile([p/100 for p in percentiles]).tolist()
        
        # Categorize patients
        categories = pd.cut(
            risk_scores, 
            bins=thresholds, 
            labels=['Low', 'Medium-Low', 'Medium-High', 'High'],
            include_lowest=True
        )
        
        category_counts = categories.value_counts().to_dict()
        category_percentages = (categories.value_counts(normalize=True) * 100).to_dict()
        
        return {
            'thresholds': {
                'low_medium_low': thresholds[1],
                'medium_low_medium_high': thresholds[2],
                'medium_high_high': thresholds[3]
            },
            'counts': {str(k): int(v) for k, v in category_counts.items()},
            'percentages': {str(k): float(v) for k, v in category_percentages.items()}
        }
    
    def _generate_score_interpretation(self, risk_scores: pd.Series) -> Dict[str, str]:
        """Generate human-readable interpretation of risk scores."""
        mean_score = risk_scores.mean()
        std_score = risk_scores.std()
        
        interpretation = {
            'overall_risk_level': self._classify_overall_risk(mean_score, risk_scores),
            'score_variability': self._classify_score_variability(std_score, risk_scores),
            'distribution_shape': self._classify_distribution_shape(risk_scores)
        }
        
        return interpretation
    
    def _classify_overall_risk(self, mean_score: float, risk_scores: pd.Series) -> str:
        """Classify overall risk level of the cohort."""
        # This is a heuristic classification - adjust based on your risk score scale
        score_range = risk_scores.max() - risk_scores.min()
        normalized_mean = (mean_score - risk_scores.min()) / score_range if score_range > 0 else 0.5
        
        if normalized_mean < 0.4:
            return "Generally low risk cohort"
        elif normalized_mean < 0.6:
            return "Mixed risk cohort"
        else:
            return "Generally high risk cohort"
    
    def _classify_score_variability(self, std_score: float, risk_scores: pd.Series) -> str:
        """Classify the variability in risk scores."""
        cv = std_score / risk_scores.mean() if risk_scores.mean() != 0 else 0
        
        if cv < 0.2:
            return "Low variability - patients have similar risk levels"
        elif cv < 0.5:
            return "Moderate variability - mixed risk levels"
        else:
            return "High variability - wide range of risk levels"
    
    def _classify_distribution_shape(self, risk_scores: pd.Series) -> str:
        """Classify the shape of the risk score distribution."""
        from scipy import stats
        
        try:
            skewness = stats.skew(risk_scores)
            kurtosis = stats.kurtosis(risk_scores)
            
            if abs(skewness) < 0.5:
                skew_desc = "approximately symmetric"
            elif skewness > 0.5:
                skew_desc = "right-skewed (more low-risk patients)"
            else:
                skew_desc = "left-skewed (more high-risk patients)"
            
            if kurtosis < -0.5:
                kurt_desc = "flatter than normal distribution"
            elif kurtosis > 0.5:
                kurt_desc = "more peaked than normal distribution"
            else:
                kurt_desc = "similar to normal distribution"
            
            return f"{skew_desc}, {kurt_desc}"
            
        except Exception:
            return "Distribution shape analysis unavailable"
    
    def _generate_summary_statistics(self, 
                                   submission_df: pd.DataFrame,
                                   metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comprehensive summary statistics."""
        risk_scores = submission_df['risk_score']
        
        summary = {
            'basic_stats': {
                'n_patients': len(submission_df),
                'n_unique_ids': submission_df['ID'].nunique(),
                'mean_risk_score': float(risk_scores.mean()),
                'median_risk_score': float(risk_scores.median()),
                'std_risk_score': float(risk_scores.std()),
                'min_risk_score': float(risk_scores.min()),
                'max_risk_score': float(risk_scores.max())
            },
            'percentile_stats': {
                f'p{p}': float(risk_scores.quantile(p/100))
                for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]
            },
            'quality_metrics': {
                'has_missing_scores': risk_scores.isna().any(),
                'has_infinite_scores': np.isinf(risk_scores).any(),
                'has_negative_scores': (risk_scores < 0).any(),
                'score_range': float(risk_scores.max() - risk_scores.min()),
                'coefficient_of_variation': float(risk_scores.std() / risk_scores.mean()) if risk_scores.mean() != 0 else 0
            },
            'generation_info': {
                'timestamp': datetime.now().isoformat(),
                'submission_format': self.submission_format,
                'validation_enabled': self.validate_format
            }
        }
        
        # Add metadata if provided
        if metadata:
            summary['metadata'] = metadata
        
        return summary
    
    def _write_submission_file(self, submission_df: pd.DataFrame, output_path: str) -> None:
        """Write submission DataFrame to CSV file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write CSV with specific formatting
        submission_df.to_csv(
            output_path,
            index=False,
            float_format='%.6f',  # 6 decimal places for risk scores
            lineterminator='\n'   # Ensure consistent line endings
        )
        
        logger.info(f"Submission file written: {output_path}")
    
    def _write_summary_report(self, 
                            submission_path: str,
                            validation_results: Dict[str, Any],
                            interpretation: Dict[str, Any],
                            summary_stats: Dict[str, Any]) -> str:
        """Write comprehensive summary report."""
        submission_path = Path(submission_path)
        report_path = submission_path.parent / f"{submission_path.stem}_report.json"
        
        report = {
            'submission_file': str(submission_path),
            'validation_results': validation_results,
            'risk_score_interpretation': interpretation,
            'summary_statistics': summary_stats
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Summary report written: {report_path}")
        
        return str(report_path)
    
    def validate_existing_submission(self, submission_path: str) -> Dict[str, Any]:
        """
        Validate an existing submission file.
        
        Args:
            submission_path: Path to existing submission CSV
            
        Returns:
            Dictionary with validation results and statistics
        """
        logger.info(f"Validating existing submission: {submission_path}")
        
        if not Path(submission_path).exists():
            raise FileNotFoundError(f"Submission file not found: {submission_path}")
        
        try:
            # Load submission file
            submission_df = pd.read_csv(submission_path)
            
            # Validate format
            validation_results = self._validate_submission_format(submission_df)
            
            # Generate interpretation
            if 'risk_score' in submission_df.columns:
                interpretation = self._interpret_risk_scores(submission_df['risk_score'])
            else:
                interpretation = {'error': 'risk_score column not found'}
            
            # Generate summary statistics
            summary_stats = self._generate_summary_statistics(submission_df, None)
            
            results = {
                'file_path': str(submission_path),
                'validation_results': validation_results,
                'interpretation': interpretation,
                'summary_stats': summary_stats,
                'file_valid': validation_results['format_valid']
            }
            
            logger.info(f"Validation completed: {'PASSED' if results['file_valid'] else 'FAILED'}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error validating submission file: {e}")
            return {
                'file_path': str(submission_path),
                'validation_results': {'format_valid': False, 'errors': [str(e)]},
                'file_valid': False
            }
    
    def compare_submissions(self, 
                          submission_paths: List[str],
                          output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Compare multiple submission files.
        
        Args:
            submission_paths: List of paths to submission files
            output_path: Optional path to save comparison report
            
        Returns:
            Dictionary with comparison results
        """
        logger.info(f"Comparing {len(submission_paths)} submission files")
        
        submissions = {}
        
        # Load and validate each submission
        for i, path in enumerate(submission_paths):
            try:
                df = pd.read_csv(path)
                name = f"submission_{i+1}"
                submissions[name] = {
                    'path': path,
                    'data': df,
                    'validation': self._validate_submission_format(df)
                }
            except Exception as e:
                logger.warning(f"Failed to load submission {path}: {e}")
                continue
        
        if len(submissions) < 2:
            raise ValueError("Need at least 2 valid submissions for comparison")
        
        # Compare risk scores
        comparison_results = self._compare_risk_scores(submissions)
        
        # Save comparison report if requested
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(comparison_results, f, indent=2, default=str)
            logger.info(f"Comparison report saved: {output_path}")
        
        return comparison_results
    
    def _compare_risk_scores(self, submissions: Dict[str, Any]) -> Dict[str, Any]:
        """Compare risk scores across multiple submissions."""
        # Find common patient IDs
        all_ids = [set(sub['data']['ID']) for sub in submissions.values()]
        common_ids = set.intersection(*all_ids) if all_ids else set()
        
        if len(common_ids) == 0:
            return {'error': 'No common patient IDs found across submissions'}
        
        # Extract risk scores for common patients
        risk_score_data = {}
        for name, sub in submissions.items():
            df = sub['data']
            common_df = df[df['ID'].isin(common_ids)].set_index('ID')
            risk_score_data[name] = common_df['risk_score']
        
        # Calculate correlations
        correlations = {}
        names = list(risk_score_data.keys())
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                name1, name2 = names[i], names[j]
                corr = risk_score_data[name1].corr(risk_score_data[name2])
                correlations[f"{name1}_vs_{name2}"] = float(corr)
        
        # Calculate summary statistics for each submission
        summary_stats = {}
        for name, scores in risk_score_data.items():
            summary_stats[name] = {
                'mean': float(scores.mean()),
                'std': float(scores.std()),
                'min': float(scores.min()),
                'max': float(scores.max()),
                'median': float(scores.median())
            }
        
        return {
            'n_common_patients': len(common_ids),
            'correlations': correlations,
            'summary_stats': summary_stats,
            'submissions_compared': list(submissions.keys())
        }