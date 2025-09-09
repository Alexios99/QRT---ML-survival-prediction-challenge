"""
Survival data loading and validation utilities for AML risk prediction.

This module provides the SurvivalDataLoader class for loading, validating,
and merging clinical, molecular, and survival target data with proper
schema validation and error handling.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SurvivalDataLoader:
    """
    Data loader for survival analysis with schema validation.
    
    Handles loading of clinical, molecular, and target CSV files with
    proper validation of data types, required columns, and data integrity.
    """
    
    def __init__(self):
        """Initialize the data loader with predefined schemas."""
        self.clinical_schema = {
            'ID': str,
            'CENTER': str,
            'BM_BLAST': float,
            'WBC': float,
            'ANC': float,
            'MONOCYTES': float,
            'HB': float,
            'PLT': float,
            'CYTOGENETICS': str
        }
        
        self.molecular_schema = {
            'ID': str,
            'CHR': str,
            'START': float,
            'END': float,
            'REF': str,
            'ALT': str,
            'GENE': str,
            'PROTEIN_CHANGE': str,
            'EFFECT': str,
            'VAF': float,
            'DEPTH': float
        }
        
        self.target_schema = {
            'ID': str,
            'OS_YEARS': float,
            'OS_STATUS': float
        }
    
    def load_clinical_data(self, path: str) -> pd.DataFrame:
        """
        Load clinical data from CSV file with schema validation.
        
        Args:
            path: Path to clinical CSV file
            
        Returns:
            DataFrame with validated clinical data
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If schema validation fails
        """
        logger.info(f"Loading clinical data from {path}")
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Clinical data file not found: {path}")
        
        try:
            df = pd.read_csv(path)
            logger.info(f"Loaded clinical data with shape {df.shape}")
            
            # Validate schema
            self.validate_schema(df, self.clinical_schema, "clinical")
            
            # Additional clinical-specific validations
            self._validate_clinical_data(df)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading clinical data: {str(e)}")
            raise
    
    def load_molecular_data(self, path: str) -> pd.DataFrame:
        """
        Load molecular data from CSV file with schema validation.
        
        Args:
            path: Path to molecular CSV file
            
        Returns:
            DataFrame with validated molecular data
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If schema validation fails
        """
        logger.info(f"Loading molecular data from {path}")
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Molecular data file not found: {path}")
        
        try:
            df = pd.read_csv(path)
            logger.info(f"Loaded molecular data with shape {df.shape}")
            
            # Validate schema
            self.validate_schema(df, self.molecular_schema, "molecular")
            
            # Additional molecular-specific validations
            self._validate_molecular_data(df)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading molecular data: {str(e)}")
            raise
    
    def load_target_data(self, path: str) -> pd.DataFrame:
        """
        Load survival target data from CSV file with schema validation.
        
        Args:
            path: Path to target CSV file
            
        Returns:
            DataFrame with validated survival data
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If schema validation fails
        """
        logger.info(f"Loading target data from {path}")
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Target data file not found: {path}")
        
        try:
            df = pd.read_csv(path)
            logger.info(f"Loaded target data with shape {df.shape}")
            
            # Validate schema
            self.validate_schema(df, self.target_schema, "target")
            
            # Additional survival-specific validations
            self._validate_survival_data(df)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading target data: {str(e)}")
            raise
    
    def validate_schema(self, df: pd.DataFrame, schema: Dict[str, type], data_type: str) -> bool:
        """
        Validate DataFrame against expected schema.
        
        Args:
            df: DataFrame to validate
            schema: Expected schema as {column: type} mapping
            data_type: Type of data for error messages
            
        Returns:
            True if validation passes
            
        Raises:
            ValueError: If validation fails
        """
        logger.debug(f"Validating {data_type} schema")
        
        # Check required columns
        missing_cols = set(schema.keys()) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns in {data_type} data: {missing_cols}")
        
        # Check for unexpected columns
        extra_cols = set(df.columns) - set(schema.keys())
        if extra_cols:
            logger.warning(f"Unexpected columns in {data_type} data: {extra_cols}")
        
        # Validate data types
        for col, expected_type in schema.items():
            if col not in df.columns:
                continue
                
            # Handle missing values before type checking
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                logger.warning(f"Column {col} in {data_type} data is entirely null")
                continue
            
            # Type validation
            if expected_type == str:
                # String columns should be object type in pandas
                if df[col].dtype not in ['object', 'string']:
                    logger.warning(f"Column {col} expected string but got {df[col].dtype}")
            elif expected_type == float:
                # Numeric columns should be convertible to float
                try:
                    pd.to_numeric(non_null_data, errors='raise')
                except (ValueError, TypeError):
                    raise ValueError(f"Column {col} in {data_type} data contains non-numeric values")
        
        logger.debug(f"{data_type.capitalize()} schema validation passed")
        return True
    
    def _validate_clinical_data(self, df: pd.DataFrame) -> None:
        """Validate clinical-specific data constraints."""
        # Check for duplicate IDs
        if df['ID'].duplicated().any():
            raise ValueError("Duplicate patient IDs found in clinical data")
        
        # Validate numeric ranges for clinical measurements
        numeric_cols = ['BM_BLAST', 'WBC', 'ANC', 'MONOCYTES', 'HB', 'PLT']
        for col in numeric_cols:
            if col in df.columns:
                # Check for negative values (shouldn't exist in clinical measurements)
                negative_mask = df[col] < 0
                if negative_mask.any():
                    logger.warning(f"Found {negative_mask.sum()} negative values in {col}")
                
                # Check for extreme outliers (basic sanity check)
                if col == 'BM_BLAST' and (df[col] > 100).any():
                    logger.warning("BM_BLAST values > 100% found")
    
    def _validate_molecular_data(self, df: pd.DataFrame) -> None:
        """Validate molecular-specific data constraints."""
        # Validate VAF range (should be between 0 and 1)
        if 'VAF' in df.columns:
            invalid_vaf = (df['VAF'] < 0) | (df['VAF'] > 1)
            if invalid_vaf.any():
                raise ValueError(f"Invalid VAF values found (should be 0-1): {invalid_vaf.sum()} rows")
        
        # Validate genomic coordinates
        if 'START' in df.columns and 'END' in df.columns:
            invalid_coords = df['START'] > df['END']
            if invalid_coords.any():
                raise ValueError(f"Invalid genomic coordinates (START > END): {invalid_coords.sum()} rows")
        
        # Validate depth (should be positive)
        if 'DEPTH' in df.columns:
            invalid_depth = df['DEPTH'] <= 0
            if invalid_depth.any():
                logger.warning(f"Non-positive DEPTH values found: {invalid_depth.sum()} rows")
    
    def _validate_survival_data(self, df: pd.DataFrame) -> None:
        """Validate survival-specific data constraints."""
        # Check for duplicate IDs
        if df['ID'].duplicated().any():
            raise ValueError("Duplicate patient IDs found in survival data")
        
        # Validate survival times (should be non-negative)
        if 'OS_YEARS' in df.columns:
            negative_times = df['OS_YEARS'] < 0
            if negative_times.any():
                raise ValueError(f"Negative survival times found: {negative_times.sum()} rows")
        
        # Validate event status (should be 0 or 1, NaN allowed)
        if 'OS_STATUS' in df.columns:
            # Check non-null values only
            non_null_status = df['OS_STATUS'].dropna()
            if len(non_null_status) > 0:
                invalid_status = ~non_null_status.isin([0, 1])
                if invalid_status.any():
                    raise ValueError(f"Invalid OS_STATUS values (should be 0 or 1): {invalid_status.sum()} rows")
            
            # Log warning about missing values
            missing_status = df['OS_STATUS'].isna().sum()
            if missing_status > 0:
                logger.warning(f"Missing OS_STATUS values found: {missing_status} rows")
    
    def merge_datasets(self, clinical: pd.DataFrame, molecular: pd.DataFrame, 
                      target: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Merge clinical and molecular data by patient ID with validation.
        
        Args:
            clinical: Clinical features DataFrame
            molecular: Molecular features DataFrame  
            target: Survival target DataFrame (None for test data)
            
        Returns:
            Tuple of (merged_features, survival_target)
            For test data, survival_target will be None
            
        Raises:
            ValueError: If ID validation fails or merge issues occur
        """
        logger.info("Merging datasets by patient ID")
        
        # Validate that clinical and molecular datasets have ID column
        for name, df in [("clinical", clinical), ("molecular", molecular)]:
            if 'ID' not in df.columns:
                raise ValueError(f"ID column missing from {name} data")
            if df['ID'].isna().any():
                raise ValueError(f"Missing ID values found in {name} data")
        
        # Validate target dataset if provided
        if target is not None:
            if 'ID' not in target.columns:
                raise ValueError(f"ID column missing from target data")
            if target['ID'].isna().any():
                raise ValueError(f"Missing ID values found in target data")
        
        # Get unique patient IDs from each dataset
        clinical_ids = set(clinical['ID'].unique())
        molecular_ids = set(molecular['ID'].unique())
        
        if target is not None:
            target_ids = set(target['ID'].unique())
            logger.info(f"Unique IDs - Clinical: {len(clinical_ids)}, "
                       f"Molecular: {len(molecular_ids)}, Target: {len(target_ids)}")
        else:
            target_ids = None
            logger.info(f"Unique IDs - Clinical: {len(clinical_ids)}, "
                       f"Molecular: {len(molecular_ids)}, Target: None (test data)")
        
        # Validate ID formats (should be strings starting with 'P')
        self._validate_id_formats(clinical_ids, "clinical")
        self._validate_id_formats(molecular_ids, "molecular")
        if target_ids is not None:
            self._validate_id_formats(target_ids, "target")
        
        # Find common IDs across datasets
        if target_ids is not None:
            # Training data: use intersection of all three datasets
            common_ids = clinical_ids & molecular_ids & target_ids
            if len(common_ids) == 0:
                raise ValueError("No common patient IDs found across all datasets")
            
            # Detailed ID overlap analysis
            clinical_molecular_overlap = clinical_ids & molecular_ids
            clinical_target_overlap = clinical_ids & target_ids
            molecular_target_overlap = molecular_ids & target_ids
            
            logger.info(f"ID overlap analysis:")
            logger.info(f"  Clinical-Molecular: {len(clinical_molecular_overlap)}")
            logger.info(f"  Clinical-Target: {len(clinical_target_overlap)}")
            logger.info(f"  Molecular-Target: {len(molecular_target_overlap)}")
            logger.info(f"  All three datasets: {len(common_ids)}")
            
            # Check for missing IDs and log details
            missing_in_molecular = target_ids - molecular_ids
            missing_in_clinical = target_ids - clinical_ids
            missing_in_target_clinical = clinical_ids - target_ids
            missing_in_target_molecular = molecular_ids - target_ids
        else:
            # Test data: use intersection of clinical and molecular only
            common_ids = clinical_ids & molecular_ids
            if len(common_ids) == 0:
                raise ValueError("No common patient IDs found between clinical and molecular datasets")
            
            logger.info(f"ID overlap analysis:")
            logger.info(f"  Clinical-Molecular: {len(common_ids)}")
            
            # For test data, we'll use all clinical IDs and match available molecular data
            missing_in_molecular = clinical_ids - molecular_ids
            missing_in_clinical = set()  # No missing clinical data by definition
        
        if target_ids is not None:
            # Training data warnings
            if missing_in_molecular:
                logger.warning(f"Patients in target but not molecular: {len(missing_in_molecular)}")
            if missing_in_clinical:
                logger.warning(f"Patients in target but not clinical: {len(missing_in_clinical)}")
            if missing_in_target_clinical:
                logger.warning(f"Patients in clinical but not target: {len(missing_in_target_clinical)}")
            if missing_in_target_molecular:
                logger.warning(f"Patients in molecular but not target: {len(missing_in_target_molecular)}")
            
            logger.info(f"Common patient IDs across all datasets: {len(common_ids)}")
            
            # Filter datasets to common IDs and validate
            clinical_filtered = self._filter_and_validate_ids(clinical, common_ids, "clinical")
            molecular_filtered = self._filter_and_validate_ids(molecular, common_ids, "molecular")
            target_filtered = self._filter_and_validate_ids(target, common_ids, "target")
        else:
            # Test data: use all clinical IDs, match available molecular data
            if missing_in_molecular:
                logger.warning(f"Patients in clinical but not molecular: {len(missing_in_molecular)}")
            
            logger.info(f"Using all clinical patient IDs: {len(clinical_ids)}")
            
            # For test data, use all clinical IDs and available molecular data
            clinical_filtered = clinical.copy()
            molecular_filtered = molecular[molecular['ID'].isin(clinical_ids)].copy()
            target_filtered = None
        
        # Basic molecular data aggregation (placeholder for feature engineering)
        molecular_agg = self._aggregate_molecular_data(molecular_filtered)
        
        # Merge clinical with aggregated molecular data
        if target_filtered is not None:
            # Training data: use inner join to ensure all patients have complete data
            merged_features = clinical_filtered.merge(molecular_agg, on='ID', how='inner')
            
            # Validate merge completeness
            if len(merged_features) != len(common_ids):
                raise ValueError(f"Merge failed: expected {len(common_ids)} patients, got {len(merged_features)}")
            
            # Ensure target data is properly aligned
            target_aligned = self._align_target_data(target_filtered, merged_features)
            
            # Final validation of ID alignment
            if not merged_features['ID'].equals(target_aligned['ID']):
                raise ValueError("ID alignment failed between features and target")
            
            # Create survival target array, handling missing values
            survival_target = self._create_survival_target(target_aligned)
        else:
            # Test data: use left join to keep all clinical patients
            merged_features = clinical_filtered.merge(molecular_agg, on='ID', how='left')
            survival_target = None
        
        logger.info(f"Successfully merged datasets: {merged_features.shape[0]} patients, "
                   f"{merged_features.shape[1]} features")
        
        return merged_features, survival_target
    
    def _validate_id_formats(self, ids: set, dataset_name: str) -> None:
        """Validate patient ID formats."""
        invalid_ids = [id_val for id_val in ids if not isinstance(id_val, str) or not id_val.startswith('P')]
        if invalid_ids:
            logger.warning(f"Invalid ID formats in {dataset_name}: {len(invalid_ids)} IDs don't follow 'P' prefix pattern")
    
    def _filter_and_validate_ids(self, df: pd.DataFrame, common_ids: set, dataset_name: str) -> pd.DataFrame:
        """Filter DataFrame to common IDs and validate."""
        filtered_df = df[df['ID'].isin(common_ids)].copy()
        
        # Check for duplicate IDs after filtering
        if filtered_df['ID'].duplicated().any():
            duplicates = filtered_df[filtered_df['ID'].duplicated(keep=False)]['ID'].unique()
            logger.warning(f"Duplicate IDs found in {dataset_name} after filtering: {len(duplicates)} IDs")
        
        # Sort by ID for consistent ordering
        filtered_df = filtered_df.sort_values('ID').reset_index(drop=True)
        
        logger.debug(f"Filtered {dataset_name} data: {len(filtered_df)} rows")
        return filtered_df
    
    def _aggregate_molecular_data(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic aggregation of molecular data by patient ID.
        
        This is a placeholder implementation. Full feature engineering
        will be implemented in the feature engineering module.
        """
        agg_data = molecular_df.groupby('ID').agg({
            'GENE': 'count',  # Total number of mutations
            'VAF': ['mean', 'max', 'std'],  # VAF statistics
            'DEPTH': 'mean'  # Average sequencing depth
        }).round(4)
        
        # Flatten column names
        agg_data.columns = ['mutation_count', 'vaf_mean', 'vaf_max', 'vaf_std', 'depth_mean']
        agg_data = agg_data.reset_index()
        
        # Fill NaN values for patients with single mutations (std = NaN)
        agg_data['vaf_std'] = agg_data['vaf_std'].fillna(0)
        
        logger.debug(f"Aggregated molecular data: {len(agg_data)} patients")
        return agg_data
    
    def _align_target_data(self, target_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
        """Align target data with features DataFrame."""
        # Merge to ensure same patient order
        target_aligned = target_df.merge(features_df[['ID']], on='ID', how='inner')
        target_aligned = target_aligned.sort_values('ID').reset_index(drop=True)
        
        if len(target_aligned) != len(features_df):
            raise ValueError("Target alignment failed: patient count mismatch")
        
        return target_aligned
    
    def _create_survival_target(self, target_df: pd.DataFrame) -> np.ndarray:
        """Create survival target array with proper handling of missing values."""
        # Check for missing survival data
        missing_time = target_df['OS_YEARS'].isna().sum()
        missing_status = target_df['OS_STATUS'].isna().sum()
        
        if missing_time > 0:
            logger.warning(f"Missing OS_YEARS values: {missing_time} patients")
        if missing_status > 0:
            logger.warning(f"Missing OS_STATUS values: {missing_status} patients")
        
        # For now, we'll keep the missing values as NaN
        # Proper imputation will be handled in preprocessing
        survival_target = target_df[['OS_YEARS', 'OS_STATUS']].values
        
        return survival_target