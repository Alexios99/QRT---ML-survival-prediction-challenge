"""
Unit tests for submission generator module.

Tests CSV output generation, format validation, risk score interpretation,
and summary statistics functionality.
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

from src.prediction.submission_generator import SubmissionGenerator


class TestSubmissionGenerator:
    """Test cases for SubmissionGenerator class."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions DataFrame."""
        return pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'risk_score': [25.5, 78.2, 12.1, 89.7, 45.3]
        })
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    def test_generator_initialization(self):
        """Test generator initialization."""
        generator = SubmissionGenerator()
        
        assert generator.submission_format == 'challenge'
        assert generator.validate_format == True
        assert generator.required_columns == ['ID', 'risk_score']
        assert generator.column_types == {'ID': str, 'risk_score': float}
    
    def test_generator_initialization_custom(self):
        """Test generator initialization with custom parameters."""
        generator = SubmissionGenerator(
            submission_format='standard',
            validate_format=False
        )
        
        assert generator.submission_format == 'standard'
        assert generator.validate_format == False
    
    def test_validate_predictions_input_valid(self, sample_predictions):
        """Test validation of valid predictions input."""
        generator = SubmissionGenerator()
        
        # Should not raise any exception
        generator._validate_predictions_input(sample_predictions)
    
    def test_validate_predictions_input_invalid_type(self):
        """Test validation fails with invalid input type."""
        generator = SubmissionGenerator()
        
        with pytest.raises(TypeError, match="predictions_df must be a pandas DataFrame"):
            generator._validate_predictions_input("not a dataframe")
    
    def test_validate_predictions_input_missing_columns(self):
        """Test validation fails with missing columns."""
        generator = SubmissionGenerator()
        invalid_df = pd.DataFrame({'ID': ['P001'], 'wrong_column': [1.0]})
        
        with pytest.raises(ValueError, match="Missing required columns"):
            generator._validate_predictions_input(invalid_df)
    
    def test_validate_predictions_input_empty_dataframe(self):
        """Test validation fails with empty DataFrame."""
        generator = SubmissionGenerator()
        empty_df = pd.DataFrame(columns=['ID', 'risk_score'])
        
        with pytest.raises(ValueError, match="predictions_df is empty"):
            generator._validate_predictions_input(empty_df)
    
    def test_validate_predictions_input_duplicate_ids(self):
        """Test validation fails with duplicate IDs."""
        generator = SubmissionGenerator()
        duplicate_df = pd.DataFrame({
            'ID': ['P001', 'P001', 'P002'],
            'risk_score': [25.5, 30.0, 78.2]
        })
        
        with pytest.raises(ValueError, match="Duplicate patient IDs found"):
            generator._validate_predictions_input(duplicate_df)
    
    def test_prepare_submission_dataframe(self, sample_predictions):
        """Test submission DataFrame preparation."""
        generator = SubmissionGenerator()
        
        result = generator._prepare_submission_dataframe(sample_predictions)
        
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ['ID', 'risk_score']
        assert result['ID'].dtype == 'object'  # string type
        assert np.issubdtype(result['risk_score'].dtype, np.number)
        assert result['ID'].is_monotonic_increasing  # Should be sorted
    
    def test_prepare_submission_dataframe_with_nan(self):
        """Test submission DataFrame preparation with NaN values."""
        generator = SubmissionGenerator()
        predictions_with_nan = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003'],
            'risk_score': [25.5, np.nan, 78.2]
        })
        
        result = generator._prepare_submission_dataframe(predictions_with_nan)
        
        # NaN should be replaced with median
        assert not result['risk_score'].isna().any()
        assert result.loc[1, 'risk_score'] == result['risk_score'].median()
    
    def test_validate_submission_format_valid(self, sample_predictions):
        """Test validation of valid submission format."""
        generator = SubmissionGenerator()
        
        result = generator._validate_submission_format(sample_predictions)
        
        assert result['format_valid'] == True
        assert len(result['errors']) == 0
    
    def test_validate_submission_format_invalid_columns(self):
        """Test validation fails with invalid columns."""
        generator = SubmissionGenerator()
        invalid_df = pd.DataFrame({
            'wrong_id': ['P001', 'P002'],
            'wrong_score': [25.5, 78.2]
        })
        
        result = generator._validate_submission_format(invalid_df)
        
        assert result['format_valid'] == False
        assert len(result['errors']) > 0
    
    def test_validate_submission_format_infinite_values(self):
        """Test validation fails with infinite values."""
        generator = SubmissionGenerator()
        invalid_df = pd.DataFrame({
            'ID': ['P001', 'P002'],
            'risk_score': [25.5, np.inf]
        })
        
        result = generator._validate_submission_format(invalid_df)
        
        assert result['format_valid'] == False
        assert any('Infinite risk scores' in error for error in result['errors'])
    
    def test_validate_submission_format_disabled(self, sample_predictions):
        """Test validation when disabled."""
        generator = SubmissionGenerator(validate_format=False)
        
        result = generator._validate_submission_format(sample_predictions)
        
        assert result['format_valid'] == True
        assert len(result['errors']) == 0
    
    def test_interpret_risk_scores(self, sample_predictions):
        """Test risk score interpretation."""
        generator = SubmissionGenerator()
        
        interpretation = generator._interpret_risk_scores(sample_predictions['risk_score'])
        
        assert 'score_distribution' in interpretation
        assert 'risk_categories' in interpretation
        assert 'score_interpretation' in interpretation
        
        # Check score distribution
        dist = interpretation['score_distribution']
        assert 'mean' in dist
        assert 'median' in dist
        assert 'std' in dist
        assert 'min' in dist
        assert 'max' in dist
        
        # Check risk categories
        categories = interpretation['risk_categories']
        assert 'thresholds' in categories
        assert 'counts' in categories
        assert 'percentages' in categories
    
    def test_categorize_risk_scores(self, sample_predictions):
        """Test risk score categorization."""
        generator = SubmissionGenerator()
        
        categories = generator._categorize_risk_scores(sample_predictions['risk_score'])
        
        assert 'thresholds' in categories
        assert 'counts' in categories
        assert 'percentages' in categories
        
        # Check that counts sum to total
        total_count = sum(categories['counts'].values())
        assert total_count == len(sample_predictions)
        
        # Check that percentages sum to 100
        total_percentage = sum(categories['percentages'].values())
        assert abs(total_percentage - 100.0) < 1e-6
    
    def test_generate_score_interpretation(self, sample_predictions):
        """Test score interpretation generation."""
        generator = SubmissionGenerator()
        
        interpretation = generator._generate_score_interpretation(sample_predictions['risk_score'])
        
        assert 'overall_risk_level' in interpretation
        assert 'score_variability' in interpretation
        assert 'distribution_shape' in interpretation
        
        assert isinstance(interpretation['overall_risk_level'], str)
        assert isinstance(interpretation['score_variability'], str)
        assert isinstance(interpretation['distribution_shape'], str)
    
    def test_generate_summary_statistics(self, sample_predictions):
        """Test summary statistics generation."""
        generator = SubmissionGenerator()
        
        metadata = {'model_type': 'ensemble', 'version': '1.0'}
        stats = generator._generate_summary_statistics(sample_predictions, metadata)
        
        assert 'basic_stats' in stats
        assert 'percentile_stats' in stats
        assert 'quality_metrics' in stats
        assert 'generation_info' in stats
        assert 'metadata' in stats
        
        # Check basic stats
        basic = stats['basic_stats']
        assert basic['n_patients'] == len(sample_predictions)
        assert basic['n_unique_ids'] == sample_predictions['ID'].nunique()
        
        # Check quality metrics
        quality = stats['quality_metrics']
        assert 'has_missing_scores' in quality
        assert 'has_infinite_scores' in quality
        assert 'score_range' in quality
    
    def test_write_submission_file(self, sample_predictions, temp_dir):
        """Test submission file writing."""
        generator = SubmissionGenerator()
        output_path = Path(temp_dir) / 'submission.csv'
        
        generator._write_submission_file(sample_predictions, str(output_path))
        
        assert output_path.exists()
        
        # Read back and verify
        loaded_df = pd.read_csv(output_path)
        assert list(loaded_df.columns) == ['ID', 'risk_score']
        assert len(loaded_df) == len(sample_predictions)
    
    def test_write_summary_report(self, temp_dir):
        """Test summary report writing."""
        generator = SubmissionGenerator()
        submission_path = Path(temp_dir) / 'submission.csv'
        
        validation_results = {'format_valid': True, 'errors': []}
        interpretation = {'score_distribution': {'mean': 50.0}}
        summary_stats = {'basic_stats': {'n_patients': 5}}
        
        report_path = generator._write_summary_report(
            str(submission_path), validation_results, interpretation, summary_stats
        )
        
        assert Path(report_path).exists()
        
        # Read back and verify
        with open(report_path, 'r') as f:
            report_data = json.load(f)
        
        assert 'validation_results' in report_data
        assert 'risk_score_interpretation' in report_data
        assert 'summary_statistics' in report_data
    
    def test_generate_submission_complete(self, sample_predictions, temp_dir):
        """Test complete submission generation."""
        generator = SubmissionGenerator()
        output_path = Path(temp_dir) / 'submission.csv'
        
        metadata = {'model_type': 'ensemble'}
        results = generator.generate_submission(
            sample_predictions, str(output_path), metadata
        )
        
        assert 'submission_path' in results
        assert 'report_path' in results
        assert 'validation_results' in results
        assert 'interpretation' in results
        assert 'summary_stats' in results
        assert 'n_predictions' in results
        
        assert results['n_predictions'] == len(sample_predictions)
        assert Path(results['submission_path']).exists()
        assert Path(results['report_path']).exists()
    
    def test_validate_existing_submission_valid(self, sample_predictions, temp_dir):
        """Test validation of existing valid submission."""
        generator = SubmissionGenerator()
        submission_path = Path(temp_dir) / 'submission.csv'
        
        # Create valid submission file
        sample_predictions.to_csv(submission_path, index=False)
        
        results = generator.validate_existing_submission(str(submission_path))
        
        assert results['file_valid'] == True
        assert 'validation_results' in results
        assert 'interpretation' in results
        assert 'summary_stats' in results
    
    def test_validate_existing_submission_not_found(self):
        """Test validation fails when file not found."""
        generator = SubmissionGenerator()
        
        with pytest.raises(FileNotFoundError, match="Submission file not found"):
            generator.validate_existing_submission('/nonexistent/file.csv')
    
    def test_validate_existing_submission_invalid(self, temp_dir):
        """Test validation of invalid submission file."""
        generator = SubmissionGenerator()
        submission_path = Path(temp_dir) / 'invalid_submission.csv'
        
        # Create invalid submission file
        invalid_df = pd.DataFrame({
            'wrong_column': ['P001', 'P002'],
            'another_wrong': [25.5, 78.2]
        })
        invalid_df.to_csv(submission_path, index=False)
        
        results = generator.validate_existing_submission(str(submission_path))
        
        assert results['file_valid'] == False
        assert len(results['validation_results']['errors']) > 0
    
    def test_compare_submissions(self, temp_dir):
        """Test submission comparison."""
        generator = SubmissionGenerator()
        
        # Create two submission files
        submission1 = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003'],
            'risk_score': [25.5, 78.2, 45.3]
        })
        submission2 = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003'],
            'risk_score': [30.0, 75.0, 50.0]
        })
        
        path1 = Path(temp_dir) / 'submission1.csv'
        path2 = Path(temp_dir) / 'submission2.csv'
        
        submission1.to_csv(path1, index=False)
        submission2.to_csv(path2, index=False)
        
        results = generator.compare_submissions([str(path1), str(path2)])
        
        assert 'n_common_patients' in results
        assert 'correlations' in results
        assert 'summary_stats' in results
        assert 'submissions_compared' in results
        
        assert results['n_common_patients'] == 3
        assert len(results['correlations']) == 1  # One pairwise comparison
    
    def test_compare_submissions_no_overlap(self, temp_dir):
        """Test submission comparison with no patient overlap."""
        generator = SubmissionGenerator()
        
        # Create submissions with different patient IDs
        submission1 = pd.DataFrame({
            'ID': ['P001', 'P002'],
            'risk_score': [25.5, 78.2]
        })
        submission2 = pd.DataFrame({
            'ID': ['P003', 'P004'],
            'risk_score': [30.0, 75.0]
        })
        
        path1 = Path(temp_dir) / 'submission1.csv'
        path2 = Path(temp_dir) / 'submission2.csv'
        
        submission1.to_csv(path1, index=False)
        submission2.to_csv(path2, index=False)
        
        results = generator.compare_submissions([str(path1), str(path2)])
        
        assert 'error' in results
        assert 'No common patient IDs' in results['error']
    
    def test_compare_submissions_insufficient_files(self, temp_dir):
        """Test comparison fails with insufficient files."""
        generator = SubmissionGenerator()
        
        # Create only one submission file
        submission1 = pd.DataFrame({
            'ID': ['P001', 'P002'],
            'risk_score': [25.5, 78.2]
        })
        
        path1 = Path(temp_dir) / 'submission1.csv'
        submission1.to_csv(path1, index=False)
        
        with pytest.raises(ValueError, match="Need at least 2 valid submissions"):
            generator.compare_submissions([str(path1)])
    
    def test_classify_overall_risk(self):
        """Test overall risk classification."""
        generator = SubmissionGenerator()
        
        # Test low risk (mean at 25% of range)
        low_risk_scores = pd.Series([10, 15, 20, 25, 50])  # mean=24, range=40, normalized=0.35
        classification = generator._classify_overall_risk(24, low_risk_scores)
        assert 'low risk' in classification.lower()
        
        # Test high risk (mean at 75% of range)
        high_risk_scores = pd.Series([10, 70, 75, 80, 90])  # mean=65, range=80, normalized=0.69
        classification = generator._classify_overall_risk(65, high_risk_scores)
        assert 'high risk' in classification.lower()
    
    def test_classify_score_variability(self):
        """Test score variability classification."""
        generator = SubmissionGenerator()
        
        # Test low variability
        low_var_scores = pd.Series([48, 49, 50, 51, 52])
        classification = generator._classify_score_variability(low_var_scores.std(), low_var_scores)
        assert 'low variability' in classification.lower()
        
        # Test high variability
        high_var_scores = pd.Series([10, 30, 50, 70, 90])
        classification = generator._classify_score_variability(high_var_scores.std(), high_var_scores)
        assert 'high variability' in classification.lower()
    
    @patch('scipy.stats.skew')
    @patch('scipy.stats.kurtosis')
    def test_classify_distribution_shape(self, mock_kurtosis, mock_skew):
        """Test distribution shape classification."""
        generator = SubmissionGenerator()
        
        # Mock scipy.stats functions
        mock_skew.return_value = 0.2
        mock_kurtosis.return_value = 0.1
        
        scores = pd.Series([10, 20, 30, 40, 50])
        classification = generator._classify_distribution_shape(scores)
        
        assert isinstance(classification, str)
        assert 'symmetric' in classification.lower()
    
    def test_classify_distribution_shape_exception(self):
        """Test distribution shape classification with exception."""
        generator = SubmissionGenerator()
        
        # Test with data that might cause scipy issues
        with patch('scipy.stats.skew', side_effect=Exception("Test error")):
            scores = pd.Series([10, 20, 30])
            classification = generator._classify_distribution_shape(scores)
            
            assert 'unavailable' in classification.lower()