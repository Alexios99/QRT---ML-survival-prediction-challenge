"""
Molecular feature engineering for AML survival prediction.

This module provides functionality to process mutation data and create
meaningful features for survival analysis, including gene-level aggregation,
VAF statistics, and pathway-based features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Set, Tuple
import logging

logger = logging.getLogger(__name__)


class MolecularFeatureEngineer:
    """
    Feature engineering class for molecular mutation data.
    
    Processes mutation data to create gene-level aggregations, VAF statistics,
    and pathway-based features for AML survival prediction.
    """
    
    def __init__(self):
        """Initialize the molecular feature engineer."""
        # Key AML genes based on clinical literature
        self.key_aml_genes = {
            'FLT3', 'NPM1', 'CEBPA', 'DNMT3A', 'TET2', 'IDH1', 'IDH2', 
            'ASXL1', 'RUNX1', 'TP53', 'KIT', 'NRAS', 'KRAS', 'PTPN11',
            'WT1', 'PHF6', 'U2AF1', 'SF3B1', 'SRSF2', 'ZRSR2', 'EZH2',
            'BCOR', 'BCORL1', 'STAG2', 'RAD21', 'SMC1A', 'SMC3'
        }
        
        # AML pathway definitions
        self.aml_pathways = {
            'signaling': {
                'FLT3', 'KIT', 'NRAS', 'KRAS', 'PTPN11', 'CBL', 'NF1',
                'PIK3CA', 'PTEN', 'JAK2', 'JAK3'
            },
            'epigenetic': {
                'DNMT3A', 'DNMT3B', 'TET1', 'TET2', 'IDH1', 'IDH2',
                'EZH2', 'KDM6A', 'ASXL1', 'BCOR', 'BCORL1'
            },
            'transcription': {
                'NPM1', 'CEBPA', 'RUNX1', 'GATA2', 'ETV6', 'CBFB',
                'MYB', 'MECOM'
            },
            'splicing': {
                'SF3B1', 'SRSF2', 'U2AF1', 'ZRSR2', 'U2AF2', 'PRPF8'
            },
            'cohesin': {
                'STAG2', 'RAD21', 'SMC1A', 'SMC3', 'STAG1'
            },
            'tumor_suppressor': {
                'TP53', 'WT1', 'PHF6', 'CDKN2A', 'RB1'
            }
        }
        
        # High-impact mutation effects
        self.high_impact_effects = {
            'stop_gained', 'stop_lost', 'start_lost', 'frameshift_variant',
            'splice_acceptor_variant', 'splice_donor_variant'
        }
        
        # Moderate-impact mutation effects
        self.moderate_impact_effects = {
            'non_synonymous_codon', 'missense_variant', 'inframe_insertion',
            'inframe_deletion', 'splice_site_variant'
        }
        
        # Store fitted state
        self.is_fitted_ = False
    
    def fit_transform(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the feature engineer and transform the molecular data.
        
        Args:
            molecular_df: Raw molecular mutation data
            
        Returns:
            Engineered molecular features DataFrame
        """
        logger.info("Running complete molecular feature engineering pipeline")
        
        # Aggregate mutations by gene
        gene_features = self.aggregate_mutations_by_gene(molecular_df)
        logger.info(f"Gene aggregation features: {gene_features.shape[1] - 1} features")
        
        # Create key gene indicators
        key_gene_features = self.create_key_gene_indicators(molecular_df)
        logger.info(f"Key gene indicator features: {key_gene_features.shape[1] - 1} features")
        
        # Engineer VAF features
        vaf_features = self.engineer_vaf_features(molecular_df)
        logger.info(f"VAF-based features: {vaf_features.shape[1] - 1} features")
        
        # Create pathway features
        pathway_features = self.create_pathway_features(molecular_df)
        logger.info(f"Pathway-based features: {pathway_features.shape[1] - 1} features")
        
        # Merge all features
        result_df = gene_features
        for features_df in [key_gene_features, vaf_features, pathway_features]:
            result_df = result_df.merge(features_df, on='ID', how='outer')
        
        # Fill missing values with 0 (no mutations)
        feature_cols = [col for col in result_df.columns if col != 'ID']
        result_df[feature_cols] = result_df[feature_cols].fillna(0)
        
        logger.info(f"Molecular feature engineering complete: {len(feature_cols)} total features")
        
        # Mark as fitted
        self.is_fitted_ = True
        
        return result_df
    
    def transform(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform molecular data using fitted feature engineer.
        
        Args:
            molecular_df: Raw molecular mutation data
            
        Returns:
            Engineered molecular features DataFrame
        """
        if not self.is_fitted_:
            raise ValueError("Feature engineer must be fitted before transform")
        
        logger.info("Applying fitted molecular feature transformations")
        
        # Apply the same transformations as fit_transform
        # For molecular features, the transformations are deterministic
        # and don't require storing fitted parameters
        return self.fit_transform(molecular_df)
    
    def aggregate_mutations_by_gene(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate mutations by gene for each patient.
        
        Creates comprehensive gene-level features including mutation counts,
        VAF statistics, mutation types, and binary indicators for key AML genes.
        
        Args:
            molecular_df: DataFrame with mutation data containing columns:
                         ID, GENE, VAF, EFFECT, PROTEIN_CHANGE
            
        Returns:
            DataFrame with gene-level aggregated features per patient
            
        Raises:
            ValueError: If required columns are missing
        """
        logger.info("Aggregating mutations by gene")
        
        # Validate input data
        required_cols = ['ID', 'GENE', 'VAF', 'EFFECT']
        missing_cols = [col for col in required_cols if col not in molecular_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if molecular_df.empty:
            logger.warning("Empty molecular data provided")
            return pd.DataFrame(columns=['ID'])
        
        # Get unique patients
        patients = molecular_df['ID'].unique()
        gene_features = []
        
        logger.info(f"Processing {len(patients)} patients for gene-level aggregation")
        
        for patient_id in patients:
            patient_data = molecular_df[molecular_df['ID'] == patient_id].copy()
            patient_features = {'ID': patient_id}
            
            # Aggregate by gene
            gene_groups = patient_data.groupby('GENE')
            
            for gene, gene_data in gene_groups:
                # Basic mutation statistics
                patient_features[f'{gene}_mutation_count'] = len(gene_data)
                patient_features[f'{gene}_max_vaf'] = gene_data['VAF'].max()
                patient_features[f'{gene}_mean_vaf'] = gene_data['VAF'].mean()
                patient_features[f'{gene}_min_vaf'] = gene_data['VAF'].min()
                
                # VAF standard deviation (0 if single mutation)
                if len(gene_data) > 1:
                    patient_features[f'{gene}_vaf_std'] = gene_data['VAF'].std()
                else:
                    patient_features[f'{gene}_vaf_std'] = 0.0
                
                # Mutation type indicators
                effects = set(gene_data['EFFECT'])
                
                # High impact mutations
                has_high_impact = bool(effects & self.high_impact_effects)
                patient_features[f'{gene}_high_impact'] = int(has_high_impact)
                
                # Moderate impact mutations  
                has_moderate_impact = bool(effects & self.moderate_impact_effects)
                patient_features[f'{gene}_moderate_impact'] = int(has_moderate_impact)
                
                # Count of high and moderate impact mutations
                high_impact_count = sum(1 for effect in gene_data['EFFECT'] 
                                      if effect in self.high_impact_effects)
                moderate_impact_count = sum(1 for effect in gene_data['EFFECT'] 
                                          if effect in self.moderate_impact_effects)
                
                patient_features[f'{gene}_high_impact_count'] = high_impact_count
                patient_features[f'{gene}_moderate_impact_count'] = moderate_impact_count
                
                # Specific mutation type indicators
                patient_features[f'{gene}_has_frameshift'] = int('frameshift_variant' in effects)
                patient_features[f'{gene}_has_nonsense'] = int('stop_gained' in effects)
                patient_features[f'{gene}_has_missense'] = int(
                    any(effect in ['non_synonymous_codon', 'missense_variant'] for effect in effects)
                )
                patient_features[f'{gene}_has_splice'] = int(
                    any('splice' in effect for effect in effects)
                )
                
                # Clonality indicators based on VAF
                high_vaf_mutations = (gene_data['VAF'] >= 0.4).sum()
                low_vaf_mutations = (gene_data['VAF'] < 0.1).sum()
                
                patient_features[f'{gene}_high_vaf_count'] = high_vaf_mutations
                patient_features[f'{gene}_low_vaf_count'] = low_vaf_mutations
                patient_features[f'{gene}_clonal_mutations'] = high_vaf_mutations
                patient_features[f'{gene}_subclonal_mutations'] = low_vaf_mutations
            
            # Binary indicators for key AML genes
            mutated_genes = set(gene_groups.groups.keys())
            for key_gene in self.key_aml_genes:
                patient_features[f'{key_gene}_mutated'] = int(key_gene in mutated_genes)
            
            gene_features.append(patient_features)
        
        result_df = pd.DataFrame(gene_features)
        
        # Fill NaN values with 0 for genes not mutated in some patients
        numeric_cols = [col for col in result_df.columns if col != 'ID']
        result_df[numeric_cols] = result_df[numeric_cols].fillna(0)
        
        logger.info(f"Generated {len(result_df.columns)-1} gene-level features for {len(result_df)} patients")
        logger.info(f"Key AML gene mutation rates: {self._log_key_gene_stats(result_df)}")
        
        return result_df
    
    def create_key_gene_indicators(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary indicators for presence of mutations in key AML genes.
        
        Args:
            molecular_df: DataFrame with mutation data
            
        Returns:
            DataFrame with binary indicators for key AML genes
        """
        logger.info("Creating key AML gene mutation indicators")
        
        # Get patients with mutations in each key gene
        patients = molecular_df['ID'].unique()
        gene_indicators = []
        
        for patient_id in patients:
            patient_data = molecular_df[molecular_df['ID'] == patient_id]
            patient_genes = set(patient_data['GENE'].unique())
            
            indicators = {'ID': patient_id}
            for gene in self.key_aml_genes:
                indicators[f'{gene}_mutated'] = int(gene in patient_genes)
            
            gene_indicators.append(indicators)
        
        result_df = pd.DataFrame(gene_indicators)
        logger.info(f"Created binary indicators for {len(self.key_aml_genes)} key AML genes")
        return result_df
    
    def _log_key_gene_stats(self, result_df: pd.DataFrame) -> str:
        """
        Log statistics about key AML gene mutations.
        
        Args:
            result_df: DataFrame with gene mutation indicators
            
        Returns:
            String summary of key gene mutation rates
        """
        if result_df.empty:
            return "No data available"
        
        total_patients = len(result_df)
        key_gene_stats = []
        
        for gene in sorted(self.key_aml_genes):
            mutated_col = f'{gene}_mutated'
            if mutated_col in result_df.columns:
                mutation_rate = result_df[mutated_col].mean()
                mutated_count = result_df[mutated_col].sum()
                key_gene_stats.append(f"{gene}: {mutated_count}/{total_patients} ({mutation_rate:.1%})")
        
        return "; ".join(key_gene_stats[:5]) + ("..." if len(key_gene_stats) > 5 else "")
    
    def engineer_vaf_features(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer VAF-based features for each patient.
        
        Creates summary statistics and clonality features based on VAF distributions.
        
        Args:
            molecular_df: DataFrame with mutation data containing ID, VAF columns
            
        Returns:
            DataFrame with VAF-based features per patient
            
        Raises:
            ValueError: If required columns are missing
        """
        logger.info("Engineering VAF-based features")
        
        # Validate input data
        required_cols = ['ID', 'VAF']
        missing_cols = [col for col in required_cols if col not in molecular_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if molecular_df.empty:
            logger.warning("Empty molecular data provided")
            return pd.DataFrame(columns=['ID'])
        
        # Get unique patients
        patients = molecular_df['ID'].unique()
        vaf_features = []
        
        logger.info(f"Processing {len(patients)} patients for VAF feature engineering")
        
        for patient_id in patients:
            patient_data = molecular_df[molecular_df['ID'] == patient_id].copy()
            patient_features = {'ID': patient_id}
            
            vafs = patient_data['VAF'].values
            
            # Basic VAF statistics
            patient_features['vaf_mean'] = np.mean(vafs)
            patient_features['vaf_median'] = np.median(vafs)
            patient_features['vaf_max'] = np.max(vafs)
            patient_features['vaf_min'] = np.min(vafs)
            patient_features['vaf_std'] = np.std(vafs) if len(vafs) > 1 else 0.0
            patient_features['vaf_range'] = np.max(vafs) - np.min(vafs)
            
            # VAF percentiles
            patient_features['vaf_q25'] = np.percentile(vafs, 25)
            patient_features['vaf_q75'] = np.percentile(vafs, 75)
            patient_features['vaf_iqr'] = patient_features['vaf_q75'] - patient_features['vaf_q25']
            
            # Mutation burden features
            patient_features['total_mutations'] = len(vafs)
            patient_features['mutation_density'] = len(vafs)  # Could be normalized by genome size if available
            
            # Clonality features based on VAF thresholds
            high_vaf_threshold = 0.4  # Likely clonal
            moderate_vaf_threshold = 0.2  # Intermediate
            low_vaf_threshold = 0.1   # Likely subclonal
            
            patient_features['clonal_mutations'] = np.sum(vafs >= high_vaf_threshold)
            patient_features['subclonal_mutations'] = np.sum(vafs < low_vaf_threshold)
            patient_features['intermediate_vaf_mutations'] = np.sum(
                (vafs >= low_vaf_threshold) & (vafs < moderate_vaf_threshold)
            )
            
            # Clonality ratios
            if len(vafs) > 0:
                patient_features['clonal_fraction'] = patient_features['clonal_mutations'] / len(vafs)
                patient_features['subclonal_fraction'] = patient_features['subclonal_mutations'] / len(vafs)
            else:
                patient_features['clonal_fraction'] = 0.0
                patient_features['subclonal_fraction'] = 0.0
            
            # VAF distribution features
            patient_features['high_vaf_count'] = np.sum(vafs >= 0.3)
            patient_features['medium_vaf_count'] = np.sum((vafs >= 0.1) & (vafs < 0.3))
            patient_features['low_vaf_count'] = np.sum(vafs < 0.1)
            
            # Clonal evolution indicators
            patient_features['vaf_diversity'] = len(np.unique(np.round(vafs, 2)))  # Unique VAF values
            patient_features['dominant_clone_vaf'] = np.max(vafs)
            
            # Tumor heterogeneity indicators
            if len(vafs) > 1:
                patient_features['vaf_coefficient_variation'] = np.std(vafs) / np.mean(vafs)
                patient_features['vaf_entropy'] = self._calculate_vaf_entropy(vafs)
            else:
                patient_features['vaf_coefficient_variation'] = 0.0
                patient_features['vaf_entropy'] = 0.0
            
            vaf_features.append(patient_features)
        
        result_df = pd.DataFrame(vaf_features)
        
        logger.info(f"Generated {len(result_df.columns)-1} VAF-based features for {len(result_df)} patients")
        return result_df
    
    def create_pathway_features(self, molecular_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create pathway-based mutation features for key AML pathways.
        
        Args:
            molecular_df: DataFrame with mutation data containing ID, GENE, VAF, EFFECT columns
            
        Returns:
            DataFrame with pathway-based features per patient
            
        Raises:
            ValueError: If required columns are missing
        """
        logger.info("Creating pathway-based mutation features")
        
        # Validate input data
        required_cols = ['ID', 'GENE', 'VAF', 'EFFECT']
        missing_cols = [col for col in required_cols if col not in molecular_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        if molecular_df.empty:
            logger.warning("Empty molecular data provided")
            return pd.DataFrame(columns=['ID'])
        
        # Get unique patients
        patients = molecular_df['ID'].unique()
        pathway_features = []
        
        logger.info(f"Processing {len(patients)} patients for pathway feature engineering")
        
        for patient_id in patients:
            patient_data = molecular_df[molecular_df['ID'] == patient_id].copy()
            patient_features = {'ID': patient_id}
            
            patient_genes = set(patient_data['GENE'])
            
            # Pathway-level features
            for pathway_name, pathway_genes in self.aml_pathways.items():
                # Basic pathway indicators
                mutated_pathway_genes = patient_genes & pathway_genes
                patient_features[f'{pathway_name}_genes_mutated'] = len(mutated_pathway_genes)
                patient_features[f'{pathway_name}_pathway_affected'] = int(len(mutated_pathway_genes) > 0)
                
                # Pathway mutation burden
                pathway_mutations = patient_data[patient_data['GENE'].isin(pathway_genes)]
                patient_features[f'{pathway_name}_mutation_count'] = len(pathway_mutations)
                
                if len(pathway_mutations) > 0:
                    # VAF statistics for pathway
                    patient_features[f'{pathway_name}_max_vaf'] = pathway_mutations['VAF'].max()
                    patient_features[f'{pathway_name}_mean_vaf'] = pathway_mutations['VAF'].mean()
                    
                    # High impact mutations in pathway
                    high_impact_pathway = pathway_mutations[
                        pathway_mutations['EFFECT'].isin(self.high_impact_effects)
                    ]
                    patient_features[f'{pathway_name}_high_impact_mutations'] = len(high_impact_pathway)
                    
                    # Clonal mutations in pathway (VAF >= 0.4)
                    clonal_pathway = pathway_mutations[pathway_mutations['VAF'] >= 0.4]
                    patient_features[f'{pathway_name}_clonal_mutations'] = len(clonal_pathway)
                    
                else:
                    # No mutations in this pathway
                    patient_features[f'{pathway_name}_max_vaf'] = 0.0
                    patient_features[f'{pathway_name}_mean_vaf'] = 0.0
                    patient_features[f'{pathway_name}_high_impact_mutations'] = 0
                    patient_features[f'{pathway_name}_clonal_mutations'] = 0
            
            # Cross-pathway features
            affected_pathways = sum(1 for pathway_genes in self.aml_pathways.values() 
                                  if len(patient_genes & pathway_genes) > 0)
            patient_features['total_pathways_affected'] = affected_pathways
            
            # Multi-pathway involvement
            patient_features['multi_pathway_involvement'] = int(affected_pathways >= 2)
            patient_features['complex_pathway_profile'] = int(affected_pathways >= 3)
            
            # Pathway cooperation scores (simplified)
            signaling_affected = int(len(patient_genes & self.aml_pathways['signaling']) > 0)
            epigenetic_affected = int(len(patient_genes & self.aml_pathways['epigenetic']) > 0)
            transcription_affected = int(len(patient_genes & self.aml_pathways['transcription']) > 0)
            
            patient_features['signaling_epigenetic_coop'] = signaling_affected * epigenetic_affected
            patient_features['signaling_transcription_coop'] = signaling_affected * transcription_affected
            patient_features['epigenetic_transcription_coop'] = epigenetic_affected * transcription_affected
            
            pathway_features.append(patient_features)
        
        result_df = pd.DataFrame(pathway_features)
        
        # Fill NaN values with 0
        numeric_cols = [col for col in result_df.columns if col != 'ID']
        result_df[numeric_cols] = result_df[numeric_cols].fillna(0)
        
        logger.info(f"Generated {len(result_df.columns)-1} pathway-based features for {len(result_df)} patients")
        return result_df
    
    def _calculate_vaf_entropy(self, vafs: np.ndarray) -> float:
        """
        Calculate entropy of VAF distribution as a measure of tumor heterogeneity.
        
        Args:
            vafs: Array of VAF values
            
        Returns:
            Entropy value
        """
        # Bin VAFs into discrete categories for entropy calculation
        bins = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
        hist, _ = np.histogram(vafs, bins=bins)
        
        # Calculate probabilities
        probs = hist / np.sum(hist)
        probs = probs[probs > 0]  # Remove zero probabilities
        
        # Calculate entropy
        if len(probs) <= 1:
            return 0.0
        
        entropy = -np.sum(probs * np.log2(probs))
        return entropy