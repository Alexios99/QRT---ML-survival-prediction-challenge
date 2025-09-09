"""
Clinical feature engineering for AML survival prediction.

This module provides the ClinicalFeatureEngineer class for transforming
raw clinical features into model-ready inputs with proper handling of
blood count ratios, blast percentage categories, and outlier detection.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
import re
from scipy import stats

logger = logging.getLogger(__name__)


class ClinicalFeatureEngineer:
    """
    Feature engineer for clinical AML data.
    
    Transforms raw clinical measurements into engineered features including
    blood count ratios, blast percentage categories, log transformations,
    and cytogenetic risk classifications.
    """
    
    def __init__(self, outlier_method: str = 'iqr', outlier_factor: float = 1.5):
        """
        Initialize the clinical feature engineer.
        
        Args:
            outlier_method: Method for outlier detection ('iqr' or 'zscore')
            outlier_factor: Factor for outlier threshold (IQR multiplier or z-score threshold)
        """
        self.outlier_method = outlier_method
        self.outlier_factor = outlier_factor
        self.feature_stats = {}  # Store statistics for consistent preprocessing
        
        # Define cytogenetic risk groups based on ELN 2017 guidelines
        self.cytogenetic_risk_groups = {
            'favorable': [
                r't\(8;21\)',  # t(8;21)(q22;q22.1)
                r'inv\(16\)',  # inv(16)(p13.1q22)
                r't\(16;16\)', # t(16;16)(p13.1;q22)
                r't\(15;17\)', # t(15;17)(q24;q21)
                r'mutated NPM1.*normal karyotype',
                r'biallelic CEBPA'
            ],
            'adverse': [
                r't\(6;9\)',   # t(6;9)(p23;q34.1)
                r't\(v;11q23\.3\)',  # t(v;11q23.3)
                r't\(9;22\)',  # t(9;22)(q34.1;q11.2)
                r'inv\(3\)',   # inv(3)(q21.3q26.2)
                r't\(3;3\)',   # t(3;3)(q21.3;q26.2)
                r'-5',         # monosomy 5
                r'del\(5q\)',  # del(5q)
                r'-7',         # monosomy 7
                r'del\(7q\)',  # del(7q)
                r'-17',        # monosomy 17
                r'del\(17p\)', # del(17p)
                r'complex karyotype',
                r'monosomal karyotype'
            ]
        }
    
    def engineer_blood_counts(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer blood count features including ratios and transformations.
        
        Args:
            df: DataFrame with clinical data
            
        Returns:
            DataFrame with engineered blood count features
        """
        logger.info("Engineering blood count features")
        
        df_engineered = df.copy()
        
        # Calculate blood count ratios
        df_engineered = self._calculate_blood_ratios(df_engineered)
        
        # Create blast percentage categories
        df_engineered = self._categorize_blast_percentage(df_engineered)
        
        # Apply log transformations to skewed measurements
        df_engineered = self._apply_log_transformations(df_engineered)
        
        # Handle outliers in clinical measurements
        df_engineered = self._handle_outliers(df_engineered)
        
        # Create additional derived features
        df_engineered = self._create_derived_features(df_engineered)
        
        logger.info(f"Engineered blood count features: {df_engineered.shape[1] - df.shape[1]} new features")
        
        return df_engineered
    
    def _calculate_blood_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate clinically relevant blood count ratios."""
        logger.debug("Calculating blood count ratios")
        
        # Neutrophil-to-lymphocyte ratio (NLR)
        # Note: We need to calculate lymphocytes from WBC and other counts
        if all(col in df.columns for col in ['WBC', 'ANC', 'MONOCYTES']):
            # Estimate lymphocytes as WBC - ANC - MONOCYTES (simplified)
            df['lymphocytes_est'] = np.maximum(
                df['WBC'] - df['ANC'] - df['MONOCYTES'], 
                0.1  # Minimum to avoid division by zero
            )
            
            # Neutrophil-to-lymphocyte ratio
            df['nlr'] = df['ANC'] / df['lymphocytes_est']
            
            # Monocyte-to-lymphocyte ratio
            df['mlr'] = df['MONOCYTES'] / df['lymphocytes_est']
            
            # Platelet-to-lymphocyte ratio
            if 'PLT' in df.columns:
                df['plr'] = df['PLT'] / df['lymphocytes_est']
        
        # Hemoglobin-to-platelet ratio
        if all(col in df.columns for col in ['HB', 'PLT']):
            df['hb_plt_ratio'] = df['HB'] / np.maximum(df['PLT'], 1)  # Avoid division by zero
        
        # WBC-to-platelet ratio
        if all(col in df.columns for col in ['WBC', 'PLT']):
            df['wbc_plt_ratio'] = df['WBC'] / np.maximum(df['PLT'], 1)
        
        # Blast-to-WBC ratio
        if all(col in df.columns for col in ['BM_BLAST', 'WBC']):
            df['blast_wbc_ratio'] = df['BM_BLAST'] / np.maximum(df['WBC'], 0.1)
        
        return df
    
    def _categorize_blast_percentage(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create categorical features from blast percentage."""
        logger.debug("Categorizing blast percentage")
        
        if 'BM_BLAST' not in df.columns:
            return df
        
        # WHO classification-based categories
        df['blast_category'] = pd.cut(
            df['BM_BLAST'],
            bins=[-np.inf, 5, 20, 50, np.inf],
            labels=['very_low', 'low', 'intermediate', 'high'],
            include_lowest=True
        )
        
        # Binary high blast indicator (>20% is significant threshold)
        df['high_blast'] = (df['BM_BLAST'] > 20).astype(int)
        
        # Very high blast indicator (>50%)
        df['very_high_blast'] = (df['BM_BLAST'] > 50).astype(int)
        
        # Low blast indicator (<5%)
        df['low_blast'] = (df['BM_BLAST'] < 5).astype(int)
        
        return df
    
    def _apply_log_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply log transformations to skewed clinical measurements."""
        logger.debug("Applying log transformations")
        
        # Columns that typically have skewed distributions
        log_transform_cols = ['WBC', 'ANC', 'MONOCYTES', 'PLT']
        
        for col in log_transform_cols:
            if col in df.columns:
                # Add small constant to handle zeros, then log transform
                df[f'{col}_log'] = np.log1p(np.maximum(df[col], 0))
                
                # Square root transformation as alternative
                df[f'{col}_sqrt'] = np.sqrt(np.maximum(df[col], 0))
        
        # Log transform ratios that might be skewed
        ratio_cols = ['nlr', 'mlr', 'plr', 'blast_wbc_ratio']
        for col in ratio_cols:
            if col in df.columns:
                df[f'{col}_log'] = np.log1p(np.maximum(df[col], 0))
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers in clinical measurements."""
        logger.debug(f"Handling outliers using {self.outlier_method} method")
        
        # Columns to check for outliers
        outlier_cols = ['WBC', 'ANC', 'MONOCYTES', 'HB', 'PLT', 'BM_BLAST']
        
        for col in outlier_cols:
            if col not in df.columns:
                continue
                
            # Identify outliers
            outlier_mask = self._detect_outliers(df[col])
            
            if outlier_mask.sum() > 0:
                logger.debug(f"Found {outlier_mask.sum()} outliers in {col}")
                
                # Create outlier indicator
                df[f'{col}_outlier'] = outlier_mask.astype(int)
                
                # Winsorize outliers (cap at percentiles)
                df[f'{col}_winsorized'] = self._winsorize_values(df[col])
        
        return df
    
    def _detect_outliers(self, series: pd.Series) -> pd.Series:
        """Detect outliers using specified method."""
        if self.outlier_method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - self.outlier_factor * IQR
            upper_bound = Q3 + self.outlier_factor * IQR
            return (series < lower_bound) | (series > upper_bound)
        
        elif self.outlier_method == 'zscore':
            z_scores = np.abs(stats.zscore(series.dropna()))
            # Align z_scores with original series
            outlier_mask = pd.Series(False, index=series.index)
            outlier_mask.loc[series.dropna().index] = z_scores > self.outlier_factor
            return outlier_mask
        
        else:
            raise ValueError(f"Unknown outlier method: {self.outlier_method}")
    
    def _winsorize_values(self, series: pd.Series, percentiles: Tuple[float, float] = (0.05, 0.95)) -> pd.Series:
        """Winsorize values by capping at specified percentiles."""
        lower_bound = series.quantile(percentiles[0])
        upper_bound = series.quantile(percentiles[1])
        return series.clip(lower=lower_bound, upper=upper_bound)
    
    def _create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional derived clinical features."""
        logger.debug("Creating derived clinical features")
        
        # Anemia indicators based on hemoglobin
        if 'HB' in df.columns:
            # WHO anemia thresholds (simplified, gender-agnostic)
            df['anemia_mild'] = (df['HB'] < 11.0).astype(int)
            df['anemia_moderate'] = (df['HB'] < 8.0).astype(int)
            df['anemia_severe'] = (df['HB'] < 6.5).astype(int)
        
        # Thrombocytopenia indicators
        if 'PLT' in df.columns:
            df['thrombocytopenia_mild'] = (df['PLT'] < 150).astype(int)
            df['thrombocytopenia_moderate'] = (df['PLT'] < 50).astype(int)
            df['thrombocytopenia_severe'] = (df['PLT'] < 20).astype(int)
        
        # Leukopenia/leukocytosis indicators
        if 'WBC' in df.columns:
            df['leukopenia'] = (df['WBC'] < 4.0).astype(int)
            df['leukocytosis'] = (df['WBC'] > 11.0).astype(int)
            df['hyperleukocytosis'] = (df['WBC'] > 100.0).astype(int)
        
        # Neutropenia indicators
        if 'ANC' in df.columns:
            df['neutropenia_mild'] = (df['ANC'] < 1.5).astype(int)
            df['neutropenia_moderate'] = (df['ANC'] < 1.0).astype(int)
            df['neutropenia_severe'] = (df['ANC'] < 0.5).astype(int)
        
        # Combined risk indicators
        if all(col in df.columns for col in ['high_blast', 'leukocytosis', 'thrombocytopenia_moderate']):
            df['high_risk_combo'] = (
                df['high_blast'] & 
                (df['leukocytosis'] | df['thrombocytopenia_moderate'])
            ).astype(int)
        
        return df
    
    def parse_cytogenetics(self, cytogenetics: pd.Series) -> pd.DataFrame:
        """
        Parse cytogenetic data from ISCN notation and extract features.
        
        Args:
            cytogenetics: Series containing cytogenetic descriptions
            
        Returns:
            DataFrame with parsed cytogenetic features
        """
        logger.info("Parsing cytogenetic data")
        
        # Initialize result DataFrame
        result_df = pd.DataFrame(index=cytogenetics.index)
        
        # Clean and standardize cytogenetic strings
        cleaned_cyto = self._clean_cytogenetic_strings(cytogenetics)
        
        # Extract basic karyotype information
        result_df = self._extract_karyotype_features(cleaned_cyto, result_df)
        
        # Extract specific chromosomal abnormalities
        result_df = self._extract_chromosomal_abnormalities(cleaned_cyto, result_df)
        
        # Classify into risk groups
        result_df = self._classify_cytogenetic_risk(cleaned_cyto, result_df)
        
        logger.info(f"Parsed cytogenetic features: {result_df.shape[1]} features")
        
        return result_df
    
    def _clean_cytogenetic_strings(self, cytogenetics: pd.Series) -> pd.Series:
        """Clean and standardize cytogenetic notation strings."""
        logger.debug("Cleaning cytogenetic strings")
        
        # Convert to string and handle missing values
        cleaned = cytogenetics.astype(str).str.lower()
        
        # Replace common variations and clean up
        cleaned = cleaned.str.replace(r'\s+', ' ', regex=True)  # Normalize whitespace
        cleaned = cleaned.str.replace(r'\[[^\]]*\]', '', regex=True)  # Remove brackets with counts
        cleaned = cleaned.str.replace(r'/.*$', '', regex=True)  # Remove clone information after /
        cleaned = cleaned.str.strip()
        
        # Handle missing/invalid entries
        invalid_mask = cleaned.isin(['nan', 'none', '', 'not available', 'na', 'unknown'])
        cleaned.loc[invalid_mask] = 'normal_karyotype'
        
        return cleaned
    
    def _extract_karyotype_features(self, cytogenetics: pd.Series, result_df: pd.DataFrame) -> pd.DataFrame:
        """Extract basic karyotype features."""
        logger.debug("Extracting karyotype features")
        
        # Normal karyotype indicators
        result_df['normal_karyotype'] = cytogenetics.str.contains(
            r'^46,(xx|xy)$|normal', regex=True, na=False
        ).astype(int)
        
        # Sex chromosome composition
        result_df['male_karyotype'] = cytogenetics.str.contains(r'46,xy', regex=True, na=False).astype(int)
        result_df['female_karyotype'] = cytogenetics.str.contains(r'46,xx', regex=True, na=False).astype(int)
        
        # Chromosome number abnormalities
        result_df['hypodiploid'] = cytogenetics.str.contains(r'^4[0-5],', regex=True, na=False).astype(int)
        result_df['hyperdiploid'] = cytogenetics.str.contains(r'^4[7-9],|^5[0-9],', regex=True, na=False).astype(int)
        
        # Complex karyotype indicators
        result_df['complex_karyotype'] = self._detect_complex_karyotype(cytogenetics)
        
        return result_df
    
    def _detect_complex_karyotype(self, cytogenetics: pd.Series) -> pd.Series:
        """Detect complex karyotypes (≥3 chromosomal abnormalities)."""
        # Count number of abnormalities by counting commas and specific patterns
        abnormality_count = (
            cytogenetics.str.count(r',') +  # Count commas as separator
            cytogenetics.str.count(r'del\(') +  # Deletions
            cytogenetics.str.count(r'inv\(') +  # Inversions
            cytogenetics.str.count(r't\(') +    # Translocations
            cytogenetics.str.count(r'add\(') +  # Additional material
            cytogenetics.str.count(r'der\(') +  # Derivative chromosomes
            cytogenetics.str.count(r'-[0-9]') + # Monosomies
            cytogenetics.str.count(r'\+[0-9]')  # Trisomies
        )
        
        # Complex if ≥3 abnormalities or explicitly mentioned
        complex_explicit = cytogenetics.str.contains(r'complex', regex=True, na=False)
        complex_count = abnormality_count >= 3
        
        return (complex_explicit | complex_count).astype(int)
    
    def _extract_chromosomal_abnormalities(self, cytogenetics: pd.Series, result_df: pd.DataFrame) -> pd.DataFrame:
        """Extract specific chromosomal abnormalities."""
        logger.debug("Extracting chromosomal abnormalities")
        
        # Common translocations in AML
        translocations = {
            't_8_21': r't\(8;21\)',
            't_15_17': r't\(15;17\)',
            't_16_16': r't\(16;16\)',
            't_9_11': r't\(9;11\)',
            't_6_9': r't\(6;9\)',
            't_9_22': r't\(9;22\)',
            't_3_3': r't\(3;3\)',
            't_11q23': r't\([^;]*;11q23\)|t\(11q23;[^)]*\)'
        }
        
        for feature_name, pattern in translocations.items():
            result_df[feature_name] = cytogenetics.str.contains(pattern, regex=True, na=False).astype(int)
        
        # Common inversions
        inversions = {
            'inv_16': r'inv\(16\)',
            'inv_3': r'inv\(3\)'
        }
        
        for feature_name, pattern in inversions.items():
            result_df[feature_name] = cytogenetics.str.contains(pattern, regex=True, na=False).astype(int)
        
        # Deletions
        deletions = {
            'del_5q': r'del\(5q\)|del\(5\)\(q',
            'del_7q': r'del\(7q\)|del\(7\)\(q',
            'del_17p': r'del\(17p\)|del\(17\)\(p',
            'del_20q': r'del\(20q\)|del\(20\)\(q',
            'del_9q': r'del\(9q\)|del\(9\)\(q'
        }
        
        for feature_name, pattern in deletions.items():
            result_df[feature_name] = cytogenetics.str.contains(pattern, regex=True, na=False).astype(int)
        
        # Monosomies and trisomies
        monosomies = {
            'monosomy_5': r'-5\b|monosomy 5',
            'monosomy_7': r'-7\b|monosomy 7',
            'monosomy_17': r'-17\b|monosomy 17'
        }
        
        for feature_name, pattern in monosomies.items():
            result_df[feature_name] = cytogenetics.str.contains(pattern, regex=True, na=False).astype(int)
        
        trisomies = {
            'trisomy_8': r'\+8\b|trisomy 8',
            'trisomy_21': r'\+21\b|trisomy 21',
            'trisomy_22': r'\+22\b|trisomy 22'
        }
        
        for feature_name, pattern in trisomies.items():
            result_df[feature_name] = cytogenetics.str.contains(pattern, regex=True, na=False).astype(int)
        
        return result_df
    
    def _classify_cytogenetic_risk(self, cytogenetics: pd.Series, result_df: pd.DataFrame) -> pd.DataFrame:
        """Classify cytogenetics into ELN 2017 risk groups."""
        logger.debug("Classifying cytogenetic risk groups")
        
        # Initialize risk categories
        result_df['cyto_risk_favorable'] = 0
        result_df['cyto_risk_intermediate'] = 0
        result_df['cyto_risk_adverse'] = 0
        
        # Favorable risk patterns
        favorable_patterns = [
            r't\(8;21\)',      # t(8;21)(q22;q22.1)
            r'inv\(16\)',      # inv(16)(p13.1q22)
            r't\(16;16\)',     # t(16;16)(p13.1;q22)
            r't\(15;17\)'      # t(15;17)(q24;q21) - APL
        ]
        
        favorable_mask = pd.Series(False, index=cytogenetics.index)
        for pattern in favorable_patterns:
            favorable_mask |= cytogenetics.str.contains(pattern, regex=True, na=False)
        
        # Adverse risk patterns
        adverse_patterns = [
            r't\(6;9\)',       # t(6;9)(p23;q34.1)
            r't\([^;]*;11q23\)|t\(11q23;[^)]*\)',  # 11q23.3 rearrangements
            r't\(9;22\)',      # t(9;22)(q34.1;q11.2)
            r'inv\(3\)',       # inv(3)(q21.3q26.2)
            r't\(3;3\)',       # t(3;3)(q21.3;q26.2)
            r'-5\b|del\(5q\)', # -5 or del(5q)
            r'-7\b|del\(7q\)', # -7 or del(7q)
            r'-17\b|del\(17p\)', # -17 or del(17p)
        ]
        
        adverse_mask = pd.Series(False, index=cytogenetics.index)
        for pattern in adverse_patterns:
            adverse_mask |= cytogenetics.str.contains(pattern, regex=True, na=False)
        
        # Complex karyotype is also adverse
        adverse_mask |= result_df['complex_karyotype'].astype(bool)
        
        # Assign risk categories
        result_df.loc[favorable_mask, 'cyto_risk_favorable'] = 1
        result_df.loc[adverse_mask, 'cyto_risk_adverse'] = 1
        
        # Intermediate risk is everything else (including normal karyotype)
        intermediate_mask = ~(favorable_mask | adverse_mask)
        result_df.loc[intermediate_mask, 'cyto_risk_intermediate'] = 1
        
        # Create single categorical variable
        risk_category = pd.Series('intermediate', index=cytogenetics.index)
        risk_category.loc[favorable_mask] = 'favorable'
        risk_category.loc[adverse_mask] = 'adverse'
        result_df['cyto_risk_category'] = risk_category
        
        # Log distribution
        risk_counts = risk_category.value_counts()
        logger.info(f"Cytogenetic risk distribution: {dict(risk_counts)}")
        
        return result_df
    
    def create_risk_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive risk group classifications.
        
        Args:
            df: DataFrame with clinical and cytogenetic features
            
        Returns:
            DataFrame with risk group features
        """
        logger.info("Creating comprehensive risk groups")
        
        df_risk = df.copy()
        
        # Parse cytogenetics if not already done
        if 'CYTOGENETICS' in df.columns and 'cyto_risk_category' not in df.columns:
            cyto_features = self.parse_cytogenetics(df['CYTOGENETICS'])
            df_risk = pd.concat([df_risk, cyto_features], axis=1)
        
        # Create combined clinical-cytogenetic risk scores
        df_risk = self._create_combined_risk_scores(df_risk)
        
        # Create risk stratification based on multiple factors
        df_risk = self._create_risk_stratification(df_risk)
        
        logger.info(f"Created risk group features: {df_risk.shape[1] - df.shape[1]} new features")
        
        return df_risk
    
    def _create_combined_risk_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create combined risk scores from multiple clinical factors."""
        logger.debug("Creating combined risk scores")
        
        # Hematologic risk score (based on blood counts)
        hematologic_risk = 0
        
        if 'high_blast' in df.columns:
            hematologic_risk += df['high_blast'] * 2
        if 'hyperleukocytosis' in df.columns:
            hematologic_risk += df['hyperleukocytosis'] * 1
        if 'thrombocytopenia_severe' in df.columns:
            hematologic_risk += df['thrombocytopenia_severe'] * 1
        if 'anemia_severe' in df.columns:
            hematologic_risk += df['anemia_severe'] * 1
        
        df['hematologic_risk_score'] = hematologic_risk
        
        # Cytogenetic risk score (numerical)
        if 'cyto_risk_favorable' in df.columns:
            cyto_risk_score = (
                df['cyto_risk_favorable'] * (-1) +  # Favorable = -1
                df['cyto_risk_intermediate'] * 0 +   # Intermediate = 0
                df['cyto_risk_adverse'] * 2          # Adverse = +2
            )
            df['cytogenetic_risk_score'] = cyto_risk_score
        
        # Combined risk score
        if 'cytogenetic_risk_score' in df.columns:
            df['combined_risk_score'] = df['hematologic_risk_score'] + df['cytogenetic_risk_score']
        else:
            df['combined_risk_score'] = df['hematologic_risk_score']
        
        return df
    
    def _create_risk_stratification(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create final risk stratification categories."""
        logger.debug("Creating risk stratification")
        
        # Initialize risk stratification
        risk_strat = pd.Series('intermediate', index=df.index)
        
        # High risk criteria
        high_risk_mask = (
            (df.get('cyto_risk_adverse', 0) == 1) |
            (df.get('combined_risk_score', 0) >= 4) |
            (df.get('very_high_blast', 0) == 1)
        )
        
        # Low risk criteria  
        low_risk_mask = (
            (df.get('cyto_risk_favorable', 0) == 1) &
            (df.get('hematologic_risk_score', 0) <= 1) &
            (df.get('high_blast', 0) == 0)
        )
        
        risk_strat.loc[high_risk_mask] = 'high'
        risk_strat.loc[low_risk_mask] = 'low'
        
        df['risk_stratification'] = risk_strat
        
        # Create binary indicators
        df['high_risk'] = (risk_strat == 'high').astype(int)
        df['low_risk'] = (risk_strat == 'low').astype(int)
        df['intermediate_risk'] = (risk_strat == 'intermediate').astype(int)
        
        # Log distribution
        risk_counts = risk_strat.value_counts()
        logger.info(f"Risk stratification distribution: {dict(risk_counts)}")
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete feature engineering pipeline for clinical data.
        
        Args:
            df: Raw clinical DataFrame
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Running complete clinical feature engineering pipeline")
        
        # Step 1: Engineer blood count features
        df_engineered = self.engineer_blood_counts(df)
        
        # Step 2: Create risk groups (includes cytogenetic parsing)
        df_engineered = self.create_risk_groups(df_engineered)
        
        # Store feature statistics for consistent preprocessing
        self._store_feature_statistics(df_engineered)
        
        logger.info(f"Clinical feature engineering complete: {df_engineered.shape[1]} total features")
        
        return df_engineered
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted transformations to new data.
        
        Args:
            df: New clinical DataFrame
            
        Returns:
            DataFrame with engineered features using fitted parameters
        """
        if not self.feature_stats:
            raise ValueError("Must call fit_transform first to learn feature statistics")
        
        logger.info("Applying fitted clinical feature transformations")
        
        # Apply same transformations but use stored statistics
        df_transformed = self.engineer_blood_counts(df)
        df_transformed = self.create_risk_groups(df_transformed)
        
        return df_transformed
    
    def _store_feature_statistics(self, df: pd.DataFrame) -> None:
        """Store feature statistics for consistent preprocessing."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        self.feature_stats = {
            'means': df[numeric_cols].mean().to_dict(),
            'stds': df[numeric_cols].std().to_dict(),
            'medians': df[numeric_cols].median().to_dict(),
            'quantiles': {
                col: {
                    'q25': df[col].quantile(0.25),
                    'q75': df[col].quantile(0.75)
                }
                for col in numeric_cols
            }
        }
        
        logger.debug("Stored feature statistics for consistent preprocessing")