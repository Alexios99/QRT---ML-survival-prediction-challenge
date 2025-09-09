"""
Unit tests for survival data loading and validation.

Tests cover data loading, schema validation, error handling,
and dataset merging functionality.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from pathlib import Path
from unittest.mock import patch

from src.data.loader import SurvivalDataLoader


class TestSurvivalDataLoader:
    """Test suite for SurvivalDataLoader class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.loader = SurvivalDataLoader()
        
        # Sample valid data
        self.valid_clinical = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003'],
            'CENTER': ['MSK', 'MSK', 'OHSU'],
            'BM_BLAST': [15.0, 20.0, 5.0],
            'WBC': [2.5, 3.8, 1.2],
            'ANC': [0.8, 1.2, 0.5],
            'MONOCYTES': [0.2, 0.3, 0.1],
            'HB': [8.5, 9.2, 10.1],
            'PLT': [150.0, 200.0, 100.0],
            'CYTOGENETICS': ['46,xy', '46,xx', '47,xy,+8']
        })
        
        self.valid_molecular = pd.DataFrame({
            'ID': ['P001', 'P001', 'P002', 'P003'],
            'CHR': ['1', '2', '3', '4'],
            'START': [1000.0, 2000.0, 3000.0, 4000.0],
            'END': [1001.0, 2001.0, 3001.0, 4001.0],
            'REF': ['A', 'T', 'G', 'C'],
            'ALT': ['T', 'A', 'C', 'G'],
            'GENE': ['TP53', 'FLT3', 'NPM1', 'CEBPA'],
            'PROTEIN_CHANGE': ['p.R175H', 'p.D835Y', 'p.W288fs', 'p.K313dup'],
            'EFFECT': ['missense', 'missense', 'frameshift', 'inframe_indel'],
            'VAF': [0.45, 0.32, 0.48, 0.25],
            'DEPTH': [500.0, 600.0, 450.0, 550.0]
        })
        
        self.valid_target = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003'],
            'OS_YEARS': [2.5, 1.8, 4.2],
            'OS_STATUS': [1.0, 1.0, 0.0]
        })
    
    def create_temp_csv(self, df: pd.DataFrame) -> str:
        """Create temporary CSV file from DataFrame."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        df.to_csv(temp_file.name, index=False)
        temp_file.close()
        return temp_file.name
    
    def test_load_clinical_data_success(self):
        """Test successful clinical data loading."""
        temp_file = self.create_temp_csv(self.valid_clinical)
        
        try:
            result = self.loader.load_clinical_data(temp_file)
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 3
            assert list(result.columns) == list(self.valid_clinical.columns)
        finally:
            os.unlink(temp_file)
    
    def test_load_molecular_data_success(self):
        """Test successful molecular data loading."""
        temp_file = self.create_temp_csv(self.valid_molecular)
        
        try:
            result = self.loader.load_molecular_data(temp_file)
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 4
            assert list(result.columns) == list(self.valid_molecular.columns)
        finally:
            os.unlink(temp_file)
    
    def test_load_target_data_success(self):
        """Test successful target data loading."""
        temp_file = self.create_temp_csv(self.valid_target)
        
        try:
            result = self.loader.load_target_data(temp_file)
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 3
            assert list(result.columns) == list(self.valid_target.columns)
        finally:
            os.unlink(temp_file)
    
    def test_load_nonexistent_file(self):
        """Test loading from non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.loader.load_clinical_data("nonexistent.csv")
        
        with pytest.raises(FileNotFoundError):
            self.loader.load_molecular_data("nonexistent.csv")
        
        with pytest.raises(FileNotFoundError):
            self.loader.load_target_data("nonexistent.csv")
    
    def test_validate_schema_success(self):
        """Test successful schema validation."""
        result = self.loader.validate_schema(
            self.valid_clinical, self.loader.clinical_schema, "clinical"
        )
        assert result is True
    
    def test_validate_schema_missing_columns(self):
        """Test schema validation with missing columns."""
        incomplete_df = self.valid_clinical.drop(columns=['BM_BLAST'])
        
        with pytest.raises(ValueError, match="Missing required columns"):
            self.loader.validate_schema(
                incomplete_df, self.loader.clinical_schema, "clinical"
            )
    
    def test_validate_schema_extra_columns(self):
        """Test schema validation with extra columns."""
        extra_df = self.valid_clinical.copy()
        extra_df['EXTRA_COL'] = 'extra'
        
        # Should not raise error but log warning
        result = self.loader.validate_schema(
            extra_df, self.loader.clinical_schema, "clinical"
        )
        assert result is True
    
    def test_validate_clinical_data_duplicate_ids(self):
        """Test clinical validation with duplicate IDs."""
        duplicate_df = self.valid_clinical.copy()
        duplicate_df.loc[len(duplicate_df)] = duplicate_df.iloc[0]
        
        temp_file = self.create_temp_csv(duplicate_df)
        
        try:
            with pytest.raises(ValueError, match="Duplicate patient IDs"):
                self.loader.load_clinical_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_validate_clinical_data_negative_values(self):
        """Test clinical validation with negative values."""
        negative_df = self.valid_clinical.copy()
        negative_df.loc[0, 'WBC'] = -1.0
        
        temp_file = self.create_temp_csv(negative_df)
        
        try:
            # Should load but log warning
            result = self.loader.load_clinical_data(temp_file)
            assert isinstance(result, pd.DataFrame)
        finally:
            os.unlink(temp_file)
    
    def test_validate_molecular_data_invalid_vaf(self):
        """Test molecular validation with invalid VAF values."""
        invalid_vaf_df = self.valid_molecular.copy()
        invalid_vaf_df.loc[0, 'VAF'] = 1.5  # Invalid VAF > 1
        
        temp_file = self.create_temp_csv(invalid_vaf_df)
        
        try:
            with pytest.raises(ValueError, match="Invalid VAF values"):
                self.loader.load_molecular_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_validate_molecular_data_invalid_coordinates(self):
        """Test molecular validation with invalid genomic coordinates."""
        invalid_coords_df = self.valid_molecular.copy()
        invalid_coords_df.loc[0, 'START'] = 2000.0
        invalid_coords_df.loc[0, 'END'] = 1000.0  # END < START
        
        temp_file = self.create_temp_csv(invalid_coords_df)
        
        try:
            with pytest.raises(ValueError, match="Invalid genomic coordinates"):
                self.loader.load_molecular_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_validate_survival_data_duplicate_ids(self):
        """Test survival validation with duplicate IDs."""
        duplicate_df = self.valid_target.copy()
        duplicate_df.loc[len(duplicate_df)] = duplicate_df.iloc[0]
        
        temp_file = self.create_temp_csv(duplicate_df)
        
        try:
            with pytest.raises(ValueError, match="Duplicate patient IDs"):
                self.loader.load_target_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_validate_survival_data_negative_times(self):
        """Test survival validation with negative survival times."""
        negative_time_df = self.valid_target.copy()
        negative_time_df.loc[0, 'OS_YEARS'] = -1.0
        
        temp_file = self.create_temp_csv(negative_time_df)
        
        try:
            with pytest.raises(ValueError, match="Negative survival times"):
                self.loader.load_target_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_validate_survival_data_invalid_status(self):
        """Test survival validation with invalid event status."""
        invalid_status_df = self.valid_target.copy()
        invalid_status_df.loc[0, 'OS_STATUS'] = 2.0  # Should be 0 or 1
        
        temp_file = self.create_temp_csv(invalid_status_df)
        
        try:
            with pytest.raises(ValueError, match="Invalid OS_STATUS values"):
                self.loader.load_target_data(temp_file)
        finally:
            os.unlink(temp_file)
    
    def test_merge_datasets_success(self):
        """Test successful dataset merging."""
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, self.valid_molecular, self.valid_target
        )
        
        assert isinstance(merged_features, pd.DataFrame)
        assert isinstance(survival_target, np.ndarray)
        assert len(merged_features) == 3  # All patients have data
        assert survival_target.shape == (3, 2)  # OS_YEARS and OS_STATUS
        assert 'mutation_count' in merged_features.columns
    
    def test_merge_datasets_missing_ids(self):
        """Test dataset merging with missing IDs."""
        # Remove one patient from molecular data
        partial_molecular = self.valid_molecular[self.valid_molecular['ID'] != 'P003']
        
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, partial_molecular, self.valid_target
        )
        
        # Should only include patients with data in all datasets
        assert len(merged_features) == 2  # P001 and P002 only
        assert survival_target.shape == (2, 2)
    
    def test_merge_datasets_no_common_ids(self):
        """Test dataset merging with no common IDs."""
        different_molecular = self.valid_molecular.copy()
        different_molecular['ID'] = ['P004', 'P005', 'P006', 'P007']
        
        with pytest.raises(ValueError, match="No common patient IDs"):
            self.loader.merge_datasets(
                self.valid_clinical, different_molecular, self.valid_target
            )
    
    def test_merge_datasets_missing_id_column(self):
        """Test dataset merging with missing ID column."""
        no_id_clinical = self.valid_clinical.drop(columns=['ID'])
        
        with pytest.raises(ValueError, match="ID column missing"):
            self.loader.merge_datasets(
                no_id_clinical, self.valid_molecular, self.valid_target
            )
    
    def test_schema_with_missing_values(self):
        """Test schema validation with missing values."""
        missing_df = self.valid_clinical.copy()
        missing_df.loc[0, 'BM_BLAST'] = np.nan
        missing_df.loc[1, 'WBC'] = np.nan
        
        # Should pass validation despite missing values
        result = self.loader.validate_schema(
            missing_df, self.loader.clinical_schema, "clinical"
        )
        assert result is True
    
    def test_schema_with_all_null_column(self):
        """Test schema validation with entirely null column."""
        all_null_df = self.valid_clinical.copy()
        all_null_df['BM_BLAST'] = np.nan
        
        # Should pass but log warning
        result = self.loader.validate_schema(
            all_null_df, self.loader.clinical_schema, "clinical"
        )
        assert result is True
    
    def test_molecular_data_zero_depth(self):
        """Test molecular validation with zero depth values."""
        zero_depth_df = self.valid_molecular.copy()
        zero_depth_df.loc[0, 'DEPTH'] = 0.0
        
        temp_file = self.create_temp_csv(zero_depth_df)
        
        try:
            # Should load but log warning
            result = self.loader.load_molecular_data(temp_file)
            assert isinstance(result, pd.DataFrame)
        finally:
            os.unlink(temp_file)
    
    def test_merge_datasets_enhanced_aggregation(self):
        """Test enhanced molecular data aggregation in merging."""
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, self.valid_molecular, self.valid_target
        )
        
        # Check that enhanced molecular features are present
        expected_molecular_cols = ['mutation_count', 'vaf_mean', 'vaf_max', 'vaf_std', 'depth_mean']
        for col in expected_molecular_cols:
            assert col in merged_features.columns
        
        # Validate aggregation values
        p001_data = merged_features[merged_features['ID'] == 'P001']
        assert len(p001_data) == 1
        assert p001_data['mutation_count'].iloc[0] == 2  # P001 has 2 mutations
    
    def test_merge_datasets_missing_id_values(self):
        """Test merging with missing ID values."""
        clinical_with_nan_id = self.valid_clinical.copy()
        clinical_with_nan_id.loc[0, 'ID'] = np.nan
        
        with pytest.raises(ValueError, match="Missing ID values found"):
            self.loader.merge_datasets(
                clinical_with_nan_id, self.valid_molecular, self.valid_target
            )
    
    def test_merge_datasets_invalid_id_formats(self):
        """Test merging with invalid ID formats."""
        invalid_clinical = self.valid_clinical.copy()
        invalid_clinical.loc[0, 'ID'] = 'INVALID001'  # Doesn't start with 'P'
        
        # Should not raise error but log warning
        merged_features, survival_target = self.loader.merge_datasets(
            invalid_clinical, self.valid_molecular, self.valid_target
        )
        
        # Should still work but exclude the invalid ID
        assert len(merged_features) == 2  # Only P002 and P003
    
    def test_merge_datasets_duplicate_ids_after_filtering(self):
        """Test merging with duplicate IDs in molecular data."""
        duplicate_molecular = self.valid_molecular.copy()
        # Add duplicate row for P001
        duplicate_row = duplicate_molecular[duplicate_molecular['ID'] == 'P001'].iloc[0].copy()
        duplicate_molecular = pd.concat([duplicate_molecular, duplicate_row.to_frame().T], ignore_index=True)
        
        # Should still work but log warning about duplicates
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, duplicate_molecular, self.valid_target
        )
        
        assert isinstance(merged_features, pd.DataFrame)
        assert len(merged_features) == 3
    
    def test_merge_datasets_survival_target_with_missing_values(self):
        """Test survival target creation with missing values."""
        target_with_missing = self.valid_target.copy()
        target_with_missing.loc[0, 'OS_STATUS'] = np.nan
        target_with_missing.loc[1, 'OS_YEARS'] = np.nan
        
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, self.valid_molecular, target_with_missing
        )
        
        assert isinstance(survival_target, np.ndarray)
        assert survival_target.shape == (3, 2)
        # Check that NaN values are preserved
        assert np.isnan(survival_target[0, 1])  # OS_STATUS for P001
        assert np.isnan(survival_target[1, 0])  # OS_YEARS for P002
    
    def test_aggregate_molecular_data_single_mutation(self):
        """Test molecular aggregation for patient with single mutation."""
        single_mutation = pd.DataFrame({
            'ID': ['P999'],
            'CHR': ['1'],
            'START': [1000.0],
            'END': [1001.0],
            'REF': ['A'],
            'ALT': ['T'],
            'GENE': ['TP53'],
            'PROTEIN_CHANGE': ['p.R175H'],
            'EFFECT': ['missense'],
            'VAF': [0.45],
            'DEPTH': [500.0]
        })
        
        agg_result = self.loader._aggregate_molecular_data(single_mutation)
        
        assert len(agg_result) == 1
        assert agg_result['mutation_count'].iloc[0] == 1
        assert agg_result['vaf_std'].iloc[0] == 0  # Should be filled with 0 for single mutation
        assert agg_result['vaf_mean'].iloc[0] == 0.45
    
    def test_id_alignment_validation(self):
        """Test strict ID alignment validation."""
        # Create misaligned data
        misaligned_target = self.valid_target.copy()
        misaligned_target = misaligned_target.sort_values('ID', ascending=False)  # Reverse order
        
        # Should still work because alignment is enforced
        merged_features, survival_target = self.loader.merge_datasets(
            self.valid_clinical, self.valid_molecular, misaligned_target
        )
        
        # Verify alignment is correct
        assert merged_features['ID'].iloc[0] == 'P001'
        assert merged_features['ID'].iloc[1] == 'P002'
        assert merged_features['ID'].iloc[2] == 'P003'


if __name__ == "__main__":
    pytest.main([__file__])