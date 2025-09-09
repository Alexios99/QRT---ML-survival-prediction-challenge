"""
Unit tests for molecular feature engineering module.

Tests gene-level mutation aggregation, VAF statistics, pathway features,
and mutation type classification functionality.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.preprocessing.molecular_features import MolecularFeatureEngineer


class TestMolecularFeatureEngineer:
    """Test suite for MolecularFeatureEngineer class."""
    
    @pytest.fixture
    def sample_molecular_data(self):
        """Create sample molecular data for testing."""
        return pd.DataFrame({
            'ID': ['P001', 'P001', 'P001', 'P002', 'P002', 'P003', 'P003', 'P003', 'P004'],
            'CHR': ['11', '5', '3', '22', '3', '3', '17', 'X', '4'],
            'START': [119149248, 131822301, 77694060, 29091725, 178936091, 178936091, 7579533, 123190080, 106156108],
            'END': [119149248, 131822301, 77694060, 29091725, 178936091, 178936091, 7579533, 123190081, 106156109],
            'REF': ['G', 'G', 'G', 'C', 'G', 'G', 'G', 'C', 'G'],
            'ALT': ['A', 'T', 'C', 'T', 'A', 'A', 'A', 'CA', 'GA'],
            'GENE': ['CBL', 'IRF1', 'ROBO2', 'CHEK2', 'PIK3CA', 'PIK3CA', 'TP53', 'STAG2', 'TET2'],
            'PROTEIN_CHANGE': ['p.C419Y', 'p.Y164*', 'p.?', 'p.W454*', 'p.E545K', 'p.E545K', 'p.Q52*', 'p.L436fs*5', 'p.N338fs*2'],
            'EFFECT': ['non_synonymous_codon', 'stop_gained', 'splice_site_variant', 'stop_gained', 
                      'non_synonymous_codon', 'non_synonymous_codon', 'stop_gained', 'frameshift_variant', 'frameshift_variant'],
            'VAF': [0.083, 0.022, 0.41, 0.418, 0.101, 0.197, 0.597, 0.469, 0.056],
            'DEPTH': [1308, 532, 876, 514, 558, 310, 487, 1296, 884]
        })
    
    @pytest.fixture
    def engineer(self):
        """Create MolecularFeatureEngineer instance."""
        return MolecularFeatureEngineer()
    
    def test_initialization(self, engineer):
        """Test MolecularFeatureEngineer initialization."""
        # Check key AML genes are defined
        assert len(engineer.key_aml_genes) > 20
        assert 'FLT3' in engineer.key_aml_genes
        assert 'NPM1' in engineer.key_aml_genes
        assert 'TP53' in engineer.key_aml_genes
        
        # Check pathway definitions
        assert 'signaling' in engineer.aml_pathways
        assert 'epigenetic' in engineer.aml_pathways
        assert 'transcription' in engineer.aml_pathways
        
        # Check mutation effect classifications
        assert 'stop_gained' in engineer.high_impact_effects
        assert 'frameshift_variant' in engineer.high_impact_effects
        assert 'missense_variant' in engineer.moderate_impact_effects
        assert 'non_synonymous_codon' in engineer.moderate_impact_effects
    
    def test_aggregate_mutations_by_gene_basic(self, engineer, sample_molecular_data):
        """Test basic gene-level mutation aggregation."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # Check basic structure
        assert 'ID' in result.columns
        assert len(result) == 4  # 4 unique patients
        assert result['ID'].tolist() == ['P001', 'P002', 'P003', 'P004']
        
        # Check that gene-specific features are created
        # P001 has mutations in CBL, IRF1, ROBO2
        assert 'CBL_mutation_count' in result.columns
        assert 'IRF1_mutation_count' in result.columns
        assert 'ROBO2_mutation_count' in result.columns
        
        # Check mutation counts
        assert result.loc[0, 'CBL_mutation_count'] == 1  # P001 has 1 CBL mutation
        assert result.loc[2, 'PIK3CA_mutation_count'] == 1  # P003 has 1 PIK3CA mutation
    
    def test_aggregate_mutations_vaf_statistics(self, engineer, sample_molecular_data):
        """Test VAF statistics calculation."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # P001 CBL mutation: VAF = 0.083
        assert abs(result.loc[0, 'CBL_max_vaf'] - 0.083) < 0.001
        assert abs(result.loc[0, 'CBL_mean_vaf'] - 0.083) < 0.001
        assert abs(result.loc[0, 'CBL_min_vaf'] - 0.083) < 0.001
        assert result.loc[0, 'CBL_vaf_std'] == 0.0  # Single mutation, std = 0
        
        # Looking at the sample data, P003 has only one PIK3CA mutation with VAF 0.197
        # P002 has one PIK3CA mutation with VAF 0.101
        p002_idx = result[result['ID'] == 'P002'].index[0]
        assert abs(result.loc[p002_idx, 'PIK3CA_max_vaf'] - 0.101) < 0.001
        assert abs(result.loc[p002_idx, 'PIK3CA_min_vaf'] - 0.101) < 0.001
        assert abs(result.loc[p002_idx, 'PIK3CA_mean_vaf'] - 0.101) < 0.001
        
        p003_idx = result[result['ID'] == 'P003'].index[0]
        assert abs(result.loc[p003_idx, 'PIK3CA_max_vaf'] - 0.197) < 0.001
    
    def test_aggregate_mutations_impact_classification(self, engineer, sample_molecular_data):
        """Test mutation impact classification."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # P001 IRF1 has stop_gained (high impact)
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'IRF1_high_impact'] == 1
        assert result.loc[p001_idx, 'IRF1_high_impact_count'] == 1
        
        # P001 CBL has non_synonymous_codon (moderate impact)
        assert result.loc[p001_idx, 'CBL_moderate_impact'] == 1
        assert result.loc[p001_idx, 'CBL_moderate_impact_count'] == 1
        assert result.loc[p001_idx, 'CBL_high_impact'] == 0
        
        # P004 TET2 has frameshift_variant (high impact)
        p004_idx = result[result['ID'] == 'P004'].index[0]
        assert result.loc[p004_idx, 'TET2_high_impact'] == 1
        assert result.loc[p004_idx, 'TET2_has_frameshift'] == 1
    
    def test_aggregate_mutations_specific_types(self, engineer, sample_molecular_data):
        """Test specific mutation type indicators."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # Check frameshift detection
        p004_idx = result[result['ID'] == 'P004'].index[0]
        assert result.loc[p004_idx, 'TET2_has_frameshift'] == 1
        
        # Check nonsense mutation detection
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'IRF1_has_nonsense'] == 1
        
        # Check missense mutation detection
        assert result.loc[p001_idx, 'CBL_has_missense'] == 1
        
        # Check splice site detection
        assert result.loc[p001_idx, 'ROBO2_has_splice'] == 1
    
    def test_aggregate_mutations_clonality_features(self, engineer, sample_molecular_data):
        """Test clonality-based features."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # P003 TP53 has VAF 0.597 (high VAF, clonal)
        p003_idx = result[result['ID'] == 'P003'].index[0]
        assert result.loc[p003_idx, 'TP53_high_vaf_count'] == 1
        assert result.loc[p003_idx, 'TP53_clonal_mutations'] == 1
        assert result.loc[p003_idx, 'TP53_low_vaf_count'] == 0
        
        # P001 IRF1 has VAF 0.022 (low VAF, subclonal)
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'IRF1_low_vaf_count'] == 1
        assert result.loc[p001_idx, 'IRF1_subclonal_mutations'] == 1
        assert result.loc[p001_idx, 'IRF1_high_vaf_count'] == 0
    
    def test_aggregate_mutations_key_aml_genes(self, engineer, sample_molecular_data):
        """Test key AML gene binary indicators."""
        result = engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # Check that key AML gene indicators are present
        for gene in engineer.key_aml_genes:
            assert f'{gene}_mutated' in result.columns
        
        # P003 has TP53 mutation (key AML gene)
        p003_idx = result[result['ID'] == 'P003'].index[0]
        assert result.loc[p003_idx, 'TP53_mutated'] == 1
        
        # P004 has TET2 mutation (key AML gene)
        p004_idx = result[result['ID'] == 'P004'].index[0]
        assert result.loc[p004_idx, 'TET2_mutated'] == 1
        
        # P001 doesn't have FLT3 mutation
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'FLT3_mutated'] == 0
    
    def test_aggregate_mutations_missing_columns(self, engineer):
        """Test error handling for missing required columns."""
        # Missing GENE column
        incomplete_data = pd.DataFrame({
            'ID': ['P001'],
            'VAF': [0.5],
            'EFFECT': ['missense_variant']
        })
        
        with pytest.raises(ValueError, match="Missing required columns"):
            engineer.aggregate_mutations_by_gene(incomplete_data)
    
    def test_aggregate_mutations_empty_data(self, engineer):
        """Test handling of empty molecular data."""
        empty_data = pd.DataFrame(columns=['ID', 'GENE', 'VAF', 'EFFECT'])
        
        result = engineer.aggregate_mutations_by_gene(empty_data)
        
        assert result.columns.tolist() == ['ID']
        assert len(result) == 0
    
    def test_aggregate_mutations_single_patient(self, engineer):
        """Test aggregation with single patient data."""
        single_patient_data = pd.DataFrame({
            'ID': ['P001', 'P001'],
            'GENE': ['FLT3', 'NPM1'],
            'VAF': [0.45, 0.52],
            'EFFECT': ['non_synonymous_codon', 'frameshift_variant'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W288fs*12']
        })
        
        result = engineer.aggregate_mutations_by_gene(single_patient_data)
        
        assert len(result) == 1
        assert result.loc[0, 'ID'] == 'P001'
        assert result.loc[0, 'FLT3_mutation_count'] == 1
        assert result.loc[0, 'NPM1_mutation_count'] == 1
        assert result.loc[0, 'FLT3_mutated'] == 1
        assert result.loc[0, 'NPM1_mutated'] == 1
    
    def test_create_key_gene_indicators(self, engineer, sample_molecular_data):
        """Test creation of key AML gene indicators."""
        result = engineer.create_key_gene_indicators(sample_molecular_data)
        
        # Check structure
        assert 'ID' in result.columns
        assert len(result) == 4  # 4 unique patients
        
        # Check that all key AML genes have indicator columns
        for gene in engineer.key_aml_genes:
            assert f'{gene}_mutated' in result.columns
        
        # Check specific indicators
        p003_idx = result[result['ID'] == 'P003'].index[0]
        assert result.loc[p003_idx, 'TP53_mutated'] == 1
        
        p004_idx = result[result['ID'] == 'P004'].index[0]
        assert result.loc[p004_idx, 'TET2_mutated'] == 1
        
        # Check that non-mutated genes are 0
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'FLT3_mutated'] == 0
        assert result.loc[p001_idx, 'NPM1_mutated'] == 0
    
    def test_log_key_gene_stats(self, engineer):
        """Test key gene statistics logging."""
        # Create test data with known mutation patterns
        # Use genes that will be first alphabetically
        test_data = pd.DataFrame({
            'ID': ['P001', 'P002', 'P003', 'P004'],
            'ASXL1_mutated': [1, 0, 1, 0],  # 50% mutation rate
            'BCOR_mutated': [0, 1, 1, 1],  # 75% mutation rate
            'CEBPA_mutated': [0, 0, 0, 1],  # 25% mutation rate
        })
        
        # Add other key gene columns with zeros
        for gene in engineer.key_aml_genes:
            if f'{gene}_mutated' not in test_data.columns:
                test_data[f'{gene}_mutated'] = 0
        
        stats_str = engineer._log_key_gene_stats(test_data)
        
        # Should contain mutation rates for key genes (first 5 alphabetically)
        assert 'ASXL1: 2/4 (50.0%)' in stats_str
        assert 'BCOR: 3/4 (75.0%)' in stats_str  
        assert 'CEBPA: 1/4 (25.0%)' in stats_str
        assert ':' in stats_str  # Should have gene names with colons
        assert '%' in stats_str  # Should have percentages
    
    def test_log_key_gene_stats_empty_data(self, engineer):
        """Test key gene statistics with empty data."""
        empty_data = pd.DataFrame()
        
        stats_str = engineer._log_key_gene_stats(empty_data)
        
        assert stats_str == "No data available"
    
    @patch('src.preprocessing.molecular_features.logger')
    def test_logging_calls(self, mock_logger, engineer, sample_molecular_data):
        """Test that appropriate logging calls are made."""
        engineer.aggregate_mutations_by_gene(sample_molecular_data)
        
        # Check that info level logging occurred
        mock_logger.info.assert_called()
        
        # Check specific log messages
        log_calls = [call.args[0] for call in mock_logger.info.call_args_list]
        assert any('Aggregating mutations by gene' in msg for msg in log_calls)
        assert any('Generated' in msg and 'gene-level features' in msg for msg in log_calls)
    
    def test_engineer_vaf_features_basic(self, engineer, sample_molecular_data):
        """Test basic VAF feature engineering."""
        result = engineer.engineer_vaf_features(sample_molecular_data)
        
        # Check structure
        assert 'ID' in result.columns
        assert len(result) == 4  # 4 unique patients
        
        # Check VAF statistics columns
        vaf_stat_cols = ['vaf_mean', 'vaf_median', 'vaf_max', 'vaf_min', 'vaf_std', 'vaf_range']
        for col in vaf_stat_cols:
            assert col in result.columns
        
        # Check clonality features
        clonality_cols = ['clonal_mutations', 'subclonal_mutations', 'clonal_fraction', 'subclonal_fraction']
        for col in clonality_cols:
            assert col in result.columns
        
        # Test specific calculations for P001 (has 3 mutations with VAFs: 0.083, 0.022, 0.41)
        p001_idx = result[result['ID'] == 'P001'].index[0]
        assert result.loc[p001_idx, 'total_mutations'] == 3
        assert abs(result.loc[p001_idx, 'vaf_max'] - 0.41) < 0.001
        assert abs(result.loc[p001_idx, 'vaf_min'] - 0.022) < 0.001
        
        # P001 should have 1 clonal mutation (VAF 0.41 >= 0.4) and 2 subclonal (VAFs 0.083, 0.022 < 0.1)
        assert result.loc[p001_idx, 'clonal_mutations'] == 1
        assert result.loc[p001_idx, 'subclonal_mutations'] == 2
    
    def test_engineer_vaf_features_empty_data(self, engineer):
        """Test VAF feature engineering with empty data."""
        empty_data = pd.DataFrame(columns=['ID', 'VAF'])
        
        result = engineer.engineer_vaf_features(empty_data)
        
        assert result.columns.tolist() == ['ID']
        assert len(result) == 0
    
    def test_engineer_vaf_features_missing_columns(self, engineer):
        """Test error handling for missing VAF column."""
        incomplete_data = pd.DataFrame({
            'ID': ['P001'],
            'GENE': ['FLT3']
        })
        
        with pytest.raises(ValueError, match="Missing required columns"):
            engineer.engineer_vaf_features(incomplete_data)
    
    def test_create_pathway_features_basic(self, engineer, sample_molecular_data):
        """Test basic pathway feature creation."""
        result = engineer.create_pathway_features(sample_molecular_data)
        
        # Check structure
        assert 'ID' in result.columns
        assert len(result) == 4  # 4 unique patients
        
        # Check pathway features for each defined pathway
        for pathway in engineer.aml_pathways.keys():
            assert f'{pathway}_genes_mutated' in result.columns
            assert f'{pathway}_pathway_affected' in result.columns
            assert f'{pathway}_mutation_count' in result.columns
            assert f'{pathway}_max_vaf' in result.columns
            assert f'{pathway}_mean_vaf' in result.columns
        
        # Check cross-pathway features
        assert 'total_pathways_affected' in result.columns
        assert 'multi_pathway_involvement' in result.columns
        assert 'complex_pathway_profile' in result.columns
    
    def test_create_pathway_features_specific_pathways(self, engineer, sample_molecular_data):
        """Test specific pathway feature calculations."""
        result = engineer.create_pathway_features(sample_molecular_data)
        
        # P003 has TP53 mutation (tumor_suppressor pathway)
        p003_idx = result[result['ID'] == 'P003'].index[0]
        assert result.loc[p003_idx, 'tumor_suppressor_pathway_affected'] == 1
        assert result.loc[p003_idx, 'tumor_suppressor_genes_mutated'] >= 1
        
        # P004 has TET2 mutation (epigenetic pathway)
        p004_idx = result[result['ID'] == 'P004'].index[0]
        assert result.loc[p004_idx, 'epigenetic_pathway_affected'] == 1
        assert result.loc[p004_idx, 'epigenetic_genes_mutated'] >= 1


class TestMolecularFeatureEngineerEdgeCases:
    """Test edge cases and error conditions."""
    
    @pytest.fixture
    def engineer(self):
        return MolecularFeatureEngineer()
    
    def test_duplicate_mutations_same_gene(self, engineer):
        """Test handling of multiple mutations in the same gene for same patient."""
        duplicate_data = pd.DataFrame({
            'ID': ['P001', 'P001', 'P001'],
            'GENE': ['FLT3', 'FLT3', 'FLT3'],
            'VAF': [0.45, 0.32, 0.18],
            'EFFECT': ['non_synonymous_codon', 'frameshift_variant', 'missense_variant'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W51fs*2', 'p.R834Q']
        })
        
        result = engineer.aggregate_mutations_by_gene(duplicate_data)
        
        assert len(result) == 1
        assert result.loc[0, 'FLT3_mutation_count'] == 3
        assert abs(result.loc[0, 'FLT3_max_vaf'] - 0.45) < 0.001
        assert abs(result.loc[0, 'FLT3_min_vaf'] - 0.18) < 0.001
        assert result.loc[0, 'FLT3_high_impact'] == 1  # Has frameshift
        assert result.loc[0, 'FLT3_moderate_impact'] == 1  # Has missense
    
    def test_extreme_vaf_values(self, engineer):
        """Test handling of extreme VAF values."""
        extreme_data = pd.DataFrame({
            'ID': ['P001', 'P001', 'P002', 'P002'],
            'GENE': ['FLT3', 'NPM1', 'TP53', 'DNMT3A'],
            'VAF': [0.0, 1.0, 0.001, 0.999],
            'EFFECT': ['missense_variant', 'frameshift_variant', 'stop_gained', 'non_synonymous_codon'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W288fs*12', 'p.R273*', 'p.R882H']
        })
        
        result = engineer.aggregate_mutations_by_gene(extreme_data)
        
        # Check that extreme values are handled correctly
        assert result.loc[0, 'FLT3_min_vaf'] == 0.0
        assert result.loc[0, 'NPM1_max_vaf'] == 1.0
        
        # Check clonality classification
        assert result.loc[0, 'NPM1_high_vaf_count'] == 1  # VAF = 1.0 >= 0.4
        assert result.loc[1, 'TP53_low_vaf_count'] == 1   # VAF = 0.001 < 0.1
    
    def test_missing_protein_change(self, engineer):
        """Test handling of missing protein change information."""
        missing_protein_data = pd.DataFrame({
            'ID': ['P001', 'P001'],
            'GENE': ['FLT3', 'NPM1'],
            'VAF': [0.45, 0.52],
            'EFFECT': ['non_synonymous_codon', 'frameshift_variant'],
            'PROTEIN_CHANGE': [np.nan, 'p.W288fs*12']
        })
        
        # Should not raise error even with missing protein change
        result = engineer.aggregate_mutations_by_gene(missing_protein_data)
        
        assert len(result) == 1
        assert result.loc[0, 'FLT3_mutation_count'] == 1
        assert result.loc[0, 'NPM1_mutation_count'] == 1
    
    def test_unknown_mutation_effects(self, engineer):
        """Test handling of unknown mutation effects."""
        unknown_effect_data = pd.DataFrame({
            'ID': ['P001', 'P001'],
            'GENE': ['FLT3', 'NPM1'],
            'VAF': [0.45, 0.52],
            'EFFECT': ['unknown_effect', 'novel_variant'],
            'PROTEIN_CHANGE': ['p.D835Y', 'p.W288fs*12']
        })
        
        result = engineer.aggregate_mutations_by_gene(unknown_effect_data)
        
        # Unknown effects should not be classified as high or moderate impact
        assert result.loc[0, 'FLT3_high_impact'] == 0
        assert result.loc[0, 'FLT3_moderate_impact'] == 0
        assert result.loc[0, 'NPM1_high_impact'] == 0
        assert result.loc[0, 'NPM1_moderate_impact'] == 0


    def test_create_pathway_features_cooperation(self, engineer):
        """Test pathway cooperation features."""
        # Create data with mutations in multiple pathways
        multi_pathway_data = pd.DataFrame({
            'ID': ['P001', 'P001', 'P001'],
            'GENE': ['FLT3', 'DNMT3A', 'NPM1'],  # signaling, epigenetic, transcription
            'VAF': [0.45, 0.42, 0.48],
            'EFFECT': ['missense_variant', 'frameshift_variant', 'frameshift_variant']
        })
        
        result = engineer.create_pathway_features(multi_pathway_data)
        
        # Should have cooperation between pathways
        assert result.loc[0, 'signaling_epigenetic_coop'] == 1
        assert result.loc[0, 'signaling_transcription_coop'] == 1
        assert result.loc[0, 'epigenetic_transcription_coop'] == 1
        assert result.loc[0, 'multi_pathway_involvement'] == 1
        assert result.loc[0, 'complex_pathway_profile'] == 1
    
    def test_calculate_vaf_entropy(self, engineer):
        """Test VAF entropy calculation."""
        # Uniform distribution should have high entropy
        uniform_vafs = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55])
        entropy_uniform = engineer._calculate_vaf_entropy(uniform_vafs)
        
        # Single value should have zero entropy
        single_vaf = np.array([0.5])
        entropy_single = engineer._calculate_vaf_entropy(single_vaf)
        
        assert entropy_uniform > entropy_single
        assert entropy_single == 0.0
        assert entropy_uniform > 0.0
    
    def test_create_pathway_features_empty_data(self, engineer):
        """Test pathway feature creation with empty data."""
        empty_data = pd.DataFrame(columns=['ID', 'GENE', 'VAF', 'EFFECT'])
        
        result = engineer.create_pathway_features(empty_data)
        
        assert result.columns.tolist() == ['ID']
        assert len(result) == 0
    
    def test_create_pathway_features_missing_columns(self, engineer):
        """Test error handling for missing required columns."""
        incomplete_data = pd.DataFrame({
            'ID': ['P001'],
            'GENE': ['FLT3'],
            'VAF': [0.5]
            # Missing EFFECT column
        })
        
        with pytest.raises(ValueError, match="Missing required columns"):
            engineer.create_pathway_features(incomplete_data)


if __name__ == '__main__':
    pytest.main([__file__])