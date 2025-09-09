"""
Unit tests for clinical feature engineering module.

Tests blood count feature engineering, cytogenetic parsing,
risk classification, and outlier handling functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.preprocessing.clinical_features import ClinicalFeatureEngineer


class TestClinicalFeatureEngineer:
    """Test suite for ClinicalFeatureEngineer class."""
    
    @pytest.fixture
    def sample_clinical_data(self):
        """Create sample clinical data for testing."""
        return pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004', 'P005'],
            'CENTER': ['MSK', 'MSK', 'OHSU', 'MSK', 'OHSU'],
            'BM_BLAST': [15.0, 5.0, 45.0, 80.0, 2.0],
            'WBC': [3.5, 12.0, 150.0, 2.1, 8.5],
            'ANC': [2.0, 8.0, 100.0, 1.0, 5.0],
            'MONOCYTES': [0.5, 1.0, 5.0, 0.2, 0.8],
            'HB': [9.5, 12.0, 6.0, 8.5, 11.5],
            'PLT': [50.0, 200.0, 15.0, 100.0, 250.0],
            'CYTOGENETICS': [
                '46,xy,t(8;21)(q22;q22)',
                '46,xx',
                '45,xy,-7,del(5q)',
                't(15;17)(q24;q21)',
                '46,xy,inv(16)(p13q22)'
            ]
        })
    
    @pytest.fixture
    def engineer(self):
        """Create ClinicalFeatureEngineer instance."""
        return ClinicalFeatureEngineer()
    
    def test_initialization(self):
        """Test ClinicalFeatureEngineer initialization."""
        engineer = ClinicalFeatureEngineer(outlier_method='zscore', outlier_factor=2.0)
        
        assert engineer.outlier_method == 'zscore'
        assert engineer.outlier_factor == 2.0
        assert engineer.feature_stats == {}
        assert 'favorable' in engineer.cytogenetic_risk_groups
        assert 'adverse' in engineer.cytogenetic_risk_groups
    
    def test_calculate_blood_ratios(self, engineer, sample_clinical_data):
        """Test blood count ratio calculations."""
        result = engineer._calculate_blood_ratios(sample_clinical_data.copy())
        
        # Check that new ratio columns are created
        expected_ratios = ['nlr', 'mlr', 'plr', 'hb_plt_ratio', 'wbc_plt_ratio', 'blast_wbc_ratio']
        for ratio in expected_ratios:
            assert ratio in result.columns
        
        # Check lymphocyte estimation
        assert 'lymphocytes_est' in result.columns
        assert (result['lymphocytes_est'] >= 0.1).all()  # Should have minimum value
        
        # Test specific calculations
        # For first patient: WBC=3.5, ANC=2.0, MONOCYTES=0.5
        # lymphocytes_est = max(3.5 - 2.0 - 0.5, 0.1) = 1.0
        # nlr = 2.0 / 1.0 = 2.0
        assert abs(result.loc[0, 'nlr'] - 2.0) < 0.01
        
        # Check division by zero handling
        assert not result[expected_ratios].isna().any().any()
    
    def test_categorize_blast_percentage(self, engineer, sample_clinical_data):
        """Test blast percentage categorization."""
        result = engineer._categorize_blast_percentage(sample_clinical_data.copy())
        
        # Check categorical features
        assert 'blast_category' in result.columns
        assert 'high_blast' in result.columns
        assert 'very_high_blast' in result.columns
        assert 'low_blast' in result.columns
        
        # Test specific categorizations
        # P001: 15% -> low (5-20%), not high, not very high, not low_blast
        assert result.loc[0, 'blast_category'] == 'low'
        assert result.loc[0, 'high_blast'] == 0
        assert result.loc[0, 'very_high_blast'] == 0
        assert result.loc[0, 'low_blast'] == 0
        
        # P002: 5% -> very_low category, not low_blast (since it's exactly 5%, not <5%)
        assert result.loc[1, 'blast_category'] == 'very_low'
        assert result.loc[1, 'low_blast'] == 0
        
        # P005: 2% -> very_low category, low blast (since it's <5%)
        assert result.loc[4, 'blast_category'] == 'very_low'
        assert result.loc[4, 'low_blast'] == 1
        
        # P003: 45% -> intermediate category (20-50%), high blast, not very high
        assert result.loc[2, 'blast_category'] == 'intermediate'
        assert result.loc[2, 'high_blast'] == 1
        assert result.loc[2, 'very_high_blast'] == 0
        
        # P004: 80% -> high category, high blast, very high blast
        assert result.loc[3, 'blast_category'] == 'high'
        assert result.loc[3, 'high_blast'] == 1
        assert result.loc[3, 'very_high_blast'] == 1
    
    def test_apply_log_transformations(self, engineer, sample_clinical_data):
        """Test log transformations."""
        result = engineer._apply_log_transformations(sample_clinical_data.copy())
        
        # Check log transformed columns
        log_cols = ['WBC_log', 'ANC_log', 'MONOCYTES_log', 'PLT_log']
        sqrt_cols = ['WBC_sqrt', 'ANC_sqrt', 'MONOCYTES_sqrt', 'PLT_sqrt']
        
        for col in log_cols + sqrt_cols:
            assert col in result.columns
            assert not result[col].isna().any()
            assert (result[col] >= 0).all()  # Log1p and sqrt should be non-negative
        
        # Test specific transformations
        # WBC = 3.5 -> log1p(3.5) ≈ 1.504
        assert abs(result.loc[0, 'WBC_log'] - np.log1p(3.5)) < 0.01
        assert abs(result.loc[0, 'WBC_sqrt'] - np.sqrt(3.5)) < 0.01
    
    def test_detect_outliers_iqr(self, engineer):
        """Test IQR outlier detection."""
        # Create data with known outliers
        data = pd.Series([1, 2, 3, 4, 5, 100])  # 100 is clear outlier
        
        outliers = engineer._detect_outliers(data)
        
        assert outliers.iloc[-1] == True  # Last value should be outlier
        assert outliers.iloc[:-1].sum() == 0  # Other values should not be outliers
    
    def test_detect_outliers_zscore(self):
        """Test z-score outlier detection."""
        engineer = ClinicalFeatureEngineer(outlier_method='zscore', outlier_factor=2.0)
        
        # Create data with known outliers
        data = pd.Series([1, 2, 3, 4, 5, 100])
        
        outliers = engineer._detect_outliers(data)
        
        assert outliers.iloc[-1] == True  # Last value should be outlier
    
    def test_detect_outliers_invalid_method(self):
        """Test invalid outlier detection method."""
        engineer = ClinicalFeatureEngineer(outlier_method='invalid')
        data = pd.Series([1, 2, 3, 4, 5])
        
        with pytest.raises(ValueError, match="Unknown outlier method"):
            engineer._detect_outliers(data)
    
    def test_winsorize_values(self, engineer):
        """Test value winsorization."""
        data = pd.Series([1, 2, 3, 4, 5, 100])
        
        winsorized = engineer._winsorize_values(data, percentiles=(0.1, 0.9))
        
        # Check that extreme values are capped
        assert winsorized.max() < 100
        assert winsorized.min() >= 1
    
    def test_create_derived_features(self, engineer, sample_clinical_data):
        """Test creation of derived clinical features."""
        result = engineer._create_derived_features(sample_clinical_data.copy())
        
        # Check anemia indicators
        anemia_cols = ['anemia_mild', 'anemia_moderate', 'anemia_severe']
        for col in anemia_cols:
            assert col in result.columns
        
        # Check thrombocytopenia indicators
        thrombocytopenia_cols = ['thrombocytopenia_mild', 'thrombocytopenia_moderate', 'thrombocytopenia_severe']
        for col in thrombocytopenia_cols:
            assert col in result.columns
        
        # Check leukocyte indicators
        leukocyte_cols = ['leukopenia', 'leukocytosis', 'hyperleukocytosis']
        for col in leukocyte_cols:
            assert col in result.columns
        
        # Check neutropenia indicators
        neutropenia_cols = ['neutropenia_mild', 'neutropenia_moderate', 'neutropenia_severe']
        for col in neutropenia_cols:
            assert col in result.columns
        
        # Test specific cases
        # P003: HB=6.0 -> severe anemia, PLT=15.0 -> severe thrombocytopenia, WBC=150.0 -> hyperleukocytosis
        assert result.loc[2, 'anemia_severe'] == 1
        assert result.loc[2, 'thrombocytopenia_severe'] == 1
        assert result.loc[2, 'hyperleukocytosis'] == 1
    
    def test_clean_cytogenetic_strings(self, engineer):
        """Test cytogenetic string cleaning."""
        cyto_data = pd.Series([
            '46,XY,t(8;21)(q22;q22)[10]/46,XY[10]',
            '46,XX   ',
            'Not available',
            'nan',
            '45,XY,-7'
        ])
        
        cleaned = engineer._clean_cytogenetic_strings(cyto_data)
        
        # Check cleaning
        assert 'normal_karyotype' in cleaned.iloc[2]  # 'Not available' -> 'normal_karyotype'
        assert 'normal_karyotype' in cleaned.iloc[3]  # 'nan' -> 'normal_karyotype'
        assert '46,xy,t(8;21)(q22;q22)' == cleaned.iloc[0]  # Cleaned and lowercased
        assert '45,xy,-7' == cleaned.iloc[4]  # Properly cleaned
    
    def test_extract_karyotype_features(self, engineer):
        """Test karyotype feature extraction."""
        cyto_data = pd.Series([
            '46,xy',
            '46,xx',
            '45,xy,-7',
            '47,xy,+8',
            'complex'
        ])
        
        result_df = pd.DataFrame(index=cyto_data.index)
        result = engineer._extract_karyotype_features(cyto_data, result_df)
        
        # Check normal karyotype detection
        assert result.loc[0, 'normal_karyotype'] == 1
        assert result.loc[1, 'normal_karyotype'] == 1
        
        # Check sex chromosome detection
        assert result.loc[0, 'male_karyotype'] == 1
        assert result.loc[1, 'female_karyotype'] == 1
        
        # Check chromosome number abnormalities
        assert result.loc[2, 'hypodiploid'] == 1
        assert result.loc[3, 'hyperdiploid'] == 1
    
    def test_extract_chromosomal_abnormalities(self, engineer):
        """Test chromosomal abnormality extraction."""
        cyto_data = pd.Series([
            't(8;21)(q22;q22)',
            't(15;17)(q24;q21)',
            'inv(16)(p13q22)',
            'del(5q)',
            '-7',
            '+8'
        ])
        
        result_df = pd.DataFrame(index=cyto_data.index)
        result = engineer._extract_chromosomal_abnormalities(cyto_data, result_df)
        
        # Check specific translocations
        assert result.loc[0, 't_8_21'] == 1
        assert result.loc[1, 't_15_17'] == 1
        
        # Check inversions
        assert result.loc[2, 'inv_16'] == 1
        
        # Check deletions
        assert result.loc[3, 'del_5q'] == 1
        
        # Check monosomies and trisomies
        assert result.loc[4, 'monosomy_7'] == 1
        assert result.loc[5, 'trisomy_8'] == 1
    
    def test_classify_cytogenetic_risk(self, engineer):
        """Test cytogenetic risk classification."""
        cyto_data = pd.Series([
            't(8;21)(q22;q22)',  # Favorable
            '46,xy',             # Intermediate
            '-7,del(5q)',        # Adverse
            't(15;17)(q24;q21)', # Favorable
            'complex'            # Adverse
        ])
        
        # Create result_df with complex_karyotype column
        result_df = pd.DataFrame(index=cyto_data.index)
        result_df['complex_karyotype'] = [0, 0, 0, 0, 1]
        
        result = engineer._classify_cytogenetic_risk(cyto_data, result_df)
        
        # Check risk classifications
        assert result.loc[0, 'cyto_risk_favorable'] == 1
        assert result.loc[0, 'cyto_risk_category'] == 'favorable'
        
        assert result.loc[1, 'cyto_risk_intermediate'] == 1
        assert result.loc[1, 'cyto_risk_category'] == 'intermediate'
        
        assert result.loc[2, 'cyto_risk_adverse'] == 1
        assert result.loc[2, 'cyto_risk_category'] == 'adverse'
        
        assert result.loc[3, 'cyto_risk_favorable'] == 1
        assert result.loc[3, 'cyto_risk_category'] == 'favorable'
        
        assert result.loc[4, 'cyto_risk_adverse'] == 1
        assert result.loc[4, 'cyto_risk_category'] == 'adverse'
    
    def test_parse_cytogenetics_complete(self, engineer, sample_clinical_data):
        """Test complete cytogenetic parsing."""
        result = engineer.parse_cytogenetics(sample_clinical_data['CYTOGENETICS'])
        
        # Check that all expected feature categories are present
        expected_features = [
            'normal_karyotype', 'male_karyotype', 'female_karyotype',
            't_8_21', 't_15_17', 'inv_16',
            'cyto_risk_favorable', 'cyto_risk_intermediate', 'cyto_risk_adverse',
            'cyto_risk_category'
        ]
        
        for feature in expected_features:
            assert feature in result.columns
        
        # Test specific cases from sample data
        # P001: t(8;21) -> favorable
        assert result.loc[0, 't_8_21'] == 1
        assert result.loc[0, 'cyto_risk_favorable'] == 1
        
        # P002: 46,xx -> intermediate
        assert result.loc[1, 'normal_karyotype'] == 1
        assert result.loc[1, 'cyto_risk_intermediate'] == 1
        
        # P003: -7,del(5q) -> adverse
        assert result.loc[2, 'cyto_risk_adverse'] == 1
    
    def test_create_combined_risk_scores(self, engineer):
        """Test combined risk score creation."""
        # Create test data with risk indicators
        df = pd.DataFrame({
            'high_blast': [1, 0, 1, 0],
            'hyperleukocytosis': [0, 1, 1, 0],
            'thrombocytopenia_severe': [1, 0, 0, 0],
            'anemia_severe': [0, 0, 1, 0],
            'cyto_risk_favorable': [0, 0, 0, 1],
            'cyto_risk_intermediate': [1, 1, 0, 0],
            'cyto_risk_adverse': [0, 0, 1, 0]
        })
        
        result = engineer._create_combined_risk_scores(df)
        
        # Check score calculations
        assert 'hematologic_risk_score' in result.columns
        assert 'cytogenetic_risk_score' in result.columns
        assert 'combined_risk_score' in result.columns
        
        # Test specific scores
        # Patient 0: high_blast(2) + thrombocytopenia_severe(1) + intermediate_cyto(0) = 3
        assert result.loc[0, 'hematologic_risk_score'] == 3
        assert result.loc[0, 'cytogenetic_risk_score'] == 0
        assert result.loc[0, 'combined_risk_score'] == 3
        
        # Patient 3: no hematologic risk + favorable_cyto(-1) = -1
        assert result.loc[3, 'hematologic_risk_score'] == 0
        assert result.loc[3, 'cytogenetic_risk_score'] == -1
        assert result.loc[3, 'combined_risk_score'] == -1
    
    def test_engineer_blood_counts_complete(self, engineer, sample_clinical_data):
        """Test complete blood count engineering."""
        result = engineer.engineer_blood_counts(sample_clinical_data)
        
        # Should have significantly more columns than input
        assert result.shape[1] > sample_clinical_data.shape[1]
        
        # Check that original columns are preserved
        for col in sample_clinical_data.columns:
            assert col in result.columns
        
        # Check that key engineered features are present
        key_features = [
            'nlr', 'blast_category', 'WBC_log', 'anemia_mild',
            'thrombocytopenia_mild', 'leukocytosis'
        ]
        for feature in key_features:
            assert feature in result.columns
    
    def test_fit_transform_complete(self, engineer, sample_clinical_data):
        """Test complete fit_transform pipeline."""
        result = engineer.fit_transform(sample_clinical_data)
        
        # Should have many more columns than input
        assert result.shape[1] > sample_clinical_data.shape[1] * 2
        
        # Check that feature statistics are stored
        assert engineer.feature_stats != {}
        assert 'means' in engineer.feature_stats
        assert 'stds' in engineer.feature_stats
        
        # Check that all major feature categories are present
        major_categories = [
            'nlr', 'blast_category', 'cyto_risk_category',
            'hematologic_risk_score', 'risk_stratification'
        ]
        for category in major_categories:
            assert category in result.columns
    
    def test_transform_without_fit(self, engineer, sample_clinical_data):
        """Test transform without prior fit_transform."""
        with pytest.raises(ValueError, match="Must call fit_transform first"):
            engineer.transform(sample_clinical_data)
    
    def test_transform_after_fit(self, engineer, sample_clinical_data):
        """Test transform after fit_transform."""
        # First fit
        engineer.fit_transform(sample_clinical_data)
        
        # Create new data
        new_data = sample_clinical_data.copy()
        new_data['ID'] = ['P006', 'P007', 'P008', 'P009', 'P010']
        
        # Transform should work
        result = engineer.transform(new_data)
        
        # Should have same number of columns as fit_transform result
        fit_result = engineer.fit_transform(sample_clinical_data)
        assert result.shape[1] == fit_result.shape[1]
    
    def test_missing_cytogenetics_handling(self, engineer):
        """Test handling of missing cytogenetic data."""
        df = pd.DataFrame({
            'ID': ['P001', 'P002'],
            'CYTOGENETICS': [np.nan, 'not available']
        })
        
        result = engineer.parse_cytogenetics(df['CYTOGENETICS'])
        
        # Should handle missing data gracefully
        assert not result.isna().all().any()  # No completely NaN columns
        
        # Missing data should be classified as intermediate risk
        assert result['cyto_risk_intermediate'].sum() == 2
    
    @patch('src.preprocessing.clinical_features.logger')
    def test_logging_calls(self, mock_logger, engineer, sample_clinical_data):
        """Test that appropriate logging calls are made."""
        engineer.fit_transform(sample_clinical_data)
        
        # Check that info level logging occurred
        mock_logger.info.assert_called()
        
        # Check specific log messages
        log_calls = [call.args[0] for call in mock_logger.info.call_args_list]
        assert any('Engineering blood count features' in msg for msg in log_calls)
        assert any('Parsing cytogenetic data' in msg for msg in log_calls)


class TestCytogeneticParsing:
    """Specific tests for cytogenetic parsing edge cases."""
    
    @pytest.fixture
    def engineer(self):
        return ClinicalFeatureEngineer()
    
    def test_complex_iscn_formats(self, engineer):
        """Test parsing of complex ISCN notation formats."""
        complex_cyto = pd.Series([
            '46,XY,t(8;21)(q22;q22.1)[10]/46,XY[10]',  # With clone counts
            '45,X,-Y,t(8;21)(q22;q22)',                 # Sex chromosome loss
            '47,XY,+8,t(15;17)(q24;q21)',              # Trisomy with translocation
            '46,XY,del(9)(q22q34),t(8;21)(q22;q22)',   # Multiple abnormalities
            'ish t(8;21)(q22;q22)(AML1+,ETO+)',        # FISH notation
        ])
        
        result = engineer.parse_cytogenetics(complex_cyto)
        
        # Should detect translocations despite complex notation
        assert result.loc[0, 't_8_21'] == 1
        assert result.loc[1, 't_8_21'] == 1
        assert result.loc[2, 't_15_17'] == 1
        assert result.loc[3, 't_8_21'] == 1
        
        # Should classify risks appropriately
        assert result.loc[0, 'cyto_risk_favorable'] == 1
        assert result.loc[2, 'cyto_risk_favorable'] == 1  # t(15;17) is favorable
    
    def test_edge_case_karyotypes(self, engineer):
        """Test edge cases in karyotype parsing."""
        edge_cases = pd.Series([
            '',                    # Empty string
            '46,XY[20]',          # Normal with clone count
            'FAILED',             # Failed karyotype
            '46~47,XY,+?8[cp20]', # Uncertain karyotype
            '46,XY,?t(8;21)',     # Uncertain translocation
        ])
        
        result = engineer.parse_cytogenetics(edge_cases)
        
        # Should handle all cases without errors
        assert result.shape[0] == len(edge_cases)
        assert not result.isna().all().any()
        
        # Empty and failed should be intermediate
        assert result.loc[0, 'cyto_risk_intermediate'] == 1
        assert result.loc[2, 'cyto_risk_intermediate'] == 1


if __name__ == '__main__':
    pytest.main([__file__])