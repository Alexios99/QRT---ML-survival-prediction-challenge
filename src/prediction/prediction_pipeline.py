"""
End-to-end prediction pipeline for AML survival prediction.

This module implements the complete prediction workflow from raw test data
to risk scores, ensuring identical preprocessing pipeline application without
target leakage and proper risk score scaling and normalization.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from pathlib import Path
import pickle
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

from src.data.loader import SurvivalDataLoader
from src.preprocessing.clinical_features import ClinicalFeatureEngineer
from src.preprocessing.molecular_features import MolecularFeatureEngineer
from src.preprocessing.survival_preprocessor import SurvivalPreprocessor
from src.models.survival_ensemble import SurvivalEnsemble
from config.config import get_config

logger = logging.getLogger(__name__)


class PredictionPipeline:
    """
    End-to-end prediction pipeline for generating risk scores from test data.
    
    This class handles the complete workflow from raw test data loading through
    feature engineering, preprocessing, model prediction, and risk score scaling.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the prediction pipeline.
        
        Args:
            config: Configuration dictionary. If None, uses global config.
        """
        self.config = config or get_config()
        self.random_state = getattr(self.config.model, 'random_state', 42)
        
        # Pipeline components
        self.data_loader = SurvivalDataLoader()
        self.clinical_engineer = None
        self.molecular_engineer = None
        self.preprocessor = None
        self.ensemble_model = None
        self.risk_scaler = None
        
        # Fitted pipeline state
        self.is_fitted = False
        self.feature_columns = None
        self.preprocessing_stats = {}
        
        # Risk score scaling parameters
        self.risk_scaling_method = getattr(self.config.prediction, 'risk_scaling_method', 'minmax')
        self.risk_score_range = getattr(self.config.prediction, 'risk_score_range', (0, 100))
        
        logger.info("Initialized prediction pipeline")
    
    def fit_pipeline(self, 
                    clinical_path: str,
                    molecular_path: str,
                    target_path: str,
                    ensemble_model: SurvivalEnsemble) -> None:
        """
        Fit the complete prediction pipeline on training data.
        
        Args:
            clinical_path: Path to training clinical data
            molecular_path: Path to training molecular data
            target_path: Path to training target data
            ensemble_model: Fitted ensemble model
        """
        logger.info("Fitting prediction pipeline on training data")
        
        # Load training data
        clinical_data = self.data_loader.load_clinical_data(clinical_path)
        molecular_data = self.data_loader.load_molecular_data(molecular_path)
        target_data = self.data_loader.load_target_data(target_path)
        
        # Merge datasets
        merged_features, survival_target = self.data_loader.merge_datasets(
            clinical_data, molecular_data, target_data
        )
        
        # Initialize and fit feature engineering components
        self.clinical_engineer = ClinicalFeatureEngineer()
        self.molecular_engineer = MolecularFeatureEngineer()
        
        # Engineer clinical features
        logger.info("Engineering clinical features")
        clinical_features = self.clinical_engineer.engineer_blood_counts(
            merged_features[self.clinical_engineer.get_clinical_columns()]
        )
        clinical_features = self.clinical_engineer.parse_cytogenetics(clinical_features)
        clinical_features = self.clinical_engineer.create_risk_groups(clinical_features)
        
        # Engineer molecular features (need to reconstruct molecular data for engineering)
        logger.info("Engineering molecular features")
        molecular_features = self.molecular_engineer.aggregate_mutations_by_gene(molecular_data)
        molecular_features = self.molecular_engineer.create_pathway_features(molecular_features)
        molecular_features = self.molecular_engineer.engineer_vaf_features(molecular_features)
        
        # Merge engineered features
        engineered_features = clinical_features.merge(molecular_features, on='ID', how='inner')
        
        # Prepare survival data for preprocessing
        survival_array = self._prepare_survival_array(survival_target)
        
        # Initialize and fit preprocessor
        self.preprocessor = SurvivalPreprocessor(
            imputation_method=getattr(self.config.preprocessing, 'imputation_method', 'survival_forest'),
            scaler_type=getattr(self.config.preprocessing, 'scaler_type', 'robust'),
            random_state=self.random_state
        )
        
        # Apply preprocessing
        logger.info("Applying survival-aware preprocessing")
        feature_cols = [col for col in engineered_features.columns if col != 'ID']
        X_features = engineered_features[feature_cols]
        
        # Fit imputation and scaling
        X_processed = self.preprocessor.survival_aware_imputation(X_features, survival_array, fit=True)
        X_processed, _ = self.preprocessor.scale_features(X_processed, X_processed)
        
        # Store feature columns for consistency checking
        self.feature_columns = X_processed.columns.tolist()
        
        # Store the fitted ensemble model
        self.ensemble_model = ensemble_model
        
        # Fit risk score scaling
        logger.info("Fitting risk score scaling")
        training_risk_scores = self.ensemble_model.predict_risk_scores(X_processed)
        self._fit_risk_scaling(training_risk_scores)
        
        # Store preprocessing statistics
        self.preprocessing_stats = {
            'n_features': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'risk_score_stats': {
                'mean': np.mean(training_risk_scores),
                'std': np.std(training_risk_scores),
                'min': np.min(training_risk_scores),
                'max': np.max(training_risk_scores)
            }
        }
        
        self.is_fitted = True
        logger.info("Prediction pipeline fitted successfully")
    
    def predict_test_set(self, 
                        clinical_path: str,
                        molecular_path: str,
                        patient_ids: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate predictions for test set data.
        
        Args:
            clinical_path: Path to test clinical data
            molecular_path: Path to test molecular data
            patient_ids: Optional list of specific patient IDs to predict
            
        Returns:
            Tuple of (predictions_df, prediction_stats)
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before making predictions")
        
        logger.info("Generating predictions for test set")
        
        # Load test data
        clinical_data = self.data_loader.load_clinical_data(clinical_path)
        molecular_data = self.data_loader.load_molecular_data(molecular_path)
        
        # Filter to specific patient IDs if provided
        if patient_ids is not None:
            logger.info(f"Filtering to {len(patient_ids)} specific patient IDs")
            clinical_data = clinical_data[clinical_data['ID'].isin(patient_ids)]
            molecular_data = molecular_data[molecular_data['ID'].isin(patient_ids)]
        
        # Validate test data
        self._validate_test_data(clinical_data, molecular_data)
        
        # Apply identical feature engineering pipeline
        logger.info("Applying feature engineering to test data")
        engineered_features = self._engineer_test_features(clinical_data, molecular_data)
        
        # Apply identical preprocessing pipeline
        logger.info("Applying preprocessing to test data")
        X_processed = self._preprocess_test_features(engineered_features)
        
        # Generate risk scores
        logger.info("Generating risk scores")
        raw_risk_scores = self.ensemble_model.predict_risk_scores(X_processed)
        
        # Scale and normalize risk scores
        scaled_risk_scores = self._scale_risk_scores(raw_risk_scores)
        
        # Create predictions DataFrame
        predictions_df = pd.DataFrame({
            'ID': engineered_features['ID'],
            'risk_score': scaled_risk_scores
        })
        
        # Generate prediction statistics
        prediction_stats = self._generate_prediction_stats(
            raw_risk_scores, scaled_risk_scores, X_processed
        )
        
        logger.info(f"Generated predictions for {len(predictions_df)} patients")
        
        return predictions_df, prediction_stats
    
    def _prepare_survival_array(self, survival_target: np.ndarray) -> np.ndarray:
        """Prepare survival data as structured array."""
        if survival_target.dtype.names:
            return survival_target
        
        # Convert from regular array to structured array
        events = survival_target[:, 1].astype(bool)
        times = survival_target[:, 0].astype(float)
        
        survival_array = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('event', bool), ('time', float)]
        )
        
        return survival_array
    
    def _validate_test_data(self, clinical_data: pd.DataFrame, molecular_data: pd.DataFrame) -> None:
        """Validate test data format and completeness."""
        # Check for required columns
        required_clinical_cols = set(self.data_loader.clinical_schema.keys())
        required_molecular_cols = set(self.data_loader.molecular_schema.keys())
        
        missing_clinical = required_clinical_cols - set(clinical_data.columns)
        missing_molecular = required_molecular_cols - set(molecular_data.columns)
        
        if missing_clinical:
            raise ValueError(f"Missing required clinical columns: {missing_clinical}")
        if missing_molecular:
            raise ValueError(f"Missing required molecular columns: {missing_molecular}")
        
        # Check for patient ID overlap
        clinical_ids = set(clinical_data['ID'].unique())
        molecular_ids = set(molecular_data['ID'].unique())
        common_ids = clinical_ids & molecular_ids
        
        if len(common_ids) == 0:
            raise ValueError("No common patient IDs between clinical and molecular test data")
        
        missing_molecular_ids = clinical_ids - molecular_ids
        missing_clinical_ids = molecular_ids - clinical_ids
        
        if missing_molecular_ids:
            logger.warning(f"Patients in clinical but not molecular test data: {len(missing_molecular_ids)}")
        if missing_clinical_ids:
            logger.warning(f"Patients in molecular but not clinical test data: {len(missing_clinical_ids)}")
        
        logger.info(f"Test data validation passed: {len(common_ids)} patients with complete data")
    
    def _engineer_test_features(self, clinical_data: pd.DataFrame, molecular_data: pd.DataFrame) -> pd.DataFrame:
        """Apply identical feature engineering pipeline to test data."""
        # Filter to common patient IDs
        clinical_ids = set(clinical_data['ID'].unique())
        molecular_ids = set(molecular_data['ID'].unique())
        common_ids = clinical_ids & molecular_ids
        
        clinical_filtered = clinical_data[clinical_data['ID'].isin(common_ids)]
        molecular_filtered = molecular_data[molecular_data['ID'].isin(common_ids)]
        
        # Engineer clinical features
        clinical_features = self.clinical_engineer.engineer_blood_counts(
            clinical_filtered[self.clinical_engineer.get_clinical_columns()]
        )
        clinical_features = self.clinical_engineer.parse_cytogenetics(clinical_features)
        clinical_features = self.clinical_engineer.create_risk_groups(clinical_features)
        
        # Engineer molecular features
        molecular_features = self.molecular_engineer.aggregate_mutations_by_gene(molecular_filtered)
        molecular_features = self.molecular_engineer.create_pathway_features(molecular_features)
        molecular_features = self.molecular_engineer.engineer_vaf_features(molecular_features)
        
        # Merge engineered features
        engineered_features = clinical_features.merge(molecular_features, on='ID', how='inner')
        
        return engineered_features
    
    def _preprocess_test_features(self, engineered_features: pd.DataFrame) -> pd.DataFrame:
        """Apply identical preprocessing pipeline to test features."""
        # Extract feature columns (exclude ID)
        feature_cols = [col for col in engineered_features.columns if col != 'ID']
        X_features = engineered_features[feature_cols]
        
        # Check feature consistency with training
        missing_features = set(self.feature_columns) - set(X_features.columns)
        extra_features = set(X_features.columns) - set(self.feature_columns)
        
        if missing_features:
            logger.warning(f"Missing features in test data: {missing_features}")
            # Add missing features with zeros
            for feature in missing_features:
                X_features[feature] = 0.0
        
        if extra_features:
            logger.warning(f"Extra features in test data: {extra_features}")
            # Remove extra features
            X_features = X_features.drop(columns=list(extra_features))
        
        # Reorder columns to match training
        X_features = X_features[self.feature_columns]
        
        # Apply imputation (transform mode)
        X_processed = self.preprocessor.survival_aware_imputation(
            X_features, 
            y=None,  # No target data for test set
            fit=False
        )
        
        # Apply scaling (transform mode)
        X_processed, _ = self.preprocessor.scale_features(X_processed, X_processed)
        
        return X_processed
    
    def _fit_risk_scaling(self, training_risk_scores: np.ndarray) -> None:
        """Fit risk score scaling parameters."""
        if self.risk_scaling_method == 'minmax':
            self.risk_scaler = MinMaxScaler(feature_range=self.risk_score_range)
            self.risk_scaler.fit(training_risk_scores.reshape(-1, 1))
        
        elif self.risk_scaling_method == 'standard':
            self.risk_scaler = StandardScaler()
            self.risk_scaler.fit(training_risk_scores.reshape(-1, 1))
        
        elif self.risk_scaling_method == 'robust':
            self.risk_scaler = RobustScaler()
            self.risk_scaler.fit(training_risk_scores.reshape(-1, 1))
        
        elif self.risk_scaling_method == 'percentile':
            # Use percentile-based scaling
            self.risk_scaler = {
                'method': 'percentile',
                'percentiles': np.percentile(training_risk_scores, [0, 25, 50, 75, 100])
            }
        
        else:
            raise ValueError(f"Unknown risk scaling method: {self.risk_scaling_method}")
        
        logger.info(f"Fitted risk scaling using {self.risk_scaling_method} method")
    
    def _scale_risk_scores(self, raw_risk_scores: np.ndarray) -> np.ndarray:
        """Scale and normalize risk scores for interpretability."""
        if self.risk_scaling_method in ['minmax', 'standard', 'robust']:
            scaled_scores = self.risk_scaler.transform(raw_risk_scores.reshape(-1, 1)).flatten()
            
            # Ensure scores are in the expected range for minmax
            if self.risk_scaling_method == 'minmax':
                scaled_scores = np.clip(scaled_scores, self.risk_score_range[0], self.risk_score_range[1])
        
        elif self.risk_scaling_method == 'percentile':
            # Map to percentile ranks
            percentiles = self.risk_scaler['percentiles']
            scaled_scores = np.zeros_like(raw_risk_scores)
            
            for i, score in enumerate(raw_risk_scores):
                # Find percentile rank
                percentile_rank = np.searchsorted(percentiles, score) / len(percentiles) * 100
                scaled_scores[i] = np.clip(percentile_rank, 0, 100)
        
        else:
            # No scaling
            scaled_scores = raw_risk_scores
        
        # Ensure higher scores indicate higher risk
        # (Most survival models output negative log hazard ratios, so we may need to flip)
        if np.corrcoef(raw_risk_scores, scaled_scores)[0, 1] < 0:
            scaled_scores = self.risk_score_range[1] - scaled_scores + self.risk_score_range[0]
        
        return scaled_scores
    
    def _generate_prediction_stats(self, 
                                 raw_risk_scores: np.ndarray,
                                 scaled_risk_scores: np.ndarray,
                                 X_processed: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive prediction statistics."""
        # Get prediction uncertainty if available
        uncertainty_scores = None
        if hasattr(self.ensemble_model, 'get_prediction_uncertainty'):
            try:
                uncertainty_scores = self.ensemble_model.get_prediction_uncertainty(X_processed)
            except Exception as e:
                logger.warning(f"Could not compute prediction uncertainty: {e}")
        
        # Detect potential outliers
        outliers = None
        if hasattr(self.ensemble_model, 'detect_prediction_outliers'):
            try:
                outliers = self.ensemble_model.detect_prediction_outliers(X_processed)
            except Exception as e:
                logger.warning(f"Could not detect prediction outliers: {e}")
        
        stats = {
            'n_predictions': len(raw_risk_scores),
            'raw_risk_scores': {
                'mean': float(np.mean(raw_risk_scores)),
                'std': float(np.std(raw_risk_scores)),
                'min': float(np.min(raw_risk_scores)),
                'max': float(np.max(raw_risk_scores)),
                'median': float(np.median(raw_risk_scores)),
                'q25': float(np.percentile(raw_risk_scores, 25)),
                'q75': float(np.percentile(raw_risk_scores, 75))
            },
            'scaled_risk_scores': {
                'mean': float(np.mean(scaled_risk_scores)),
                'std': float(np.std(scaled_risk_scores)),
                'min': float(np.min(scaled_risk_scores)),
                'max': float(np.max(scaled_risk_scores)),
                'median': float(np.median(scaled_risk_scores)),
                'q25': float(np.percentile(scaled_risk_scores, 25)),
                'q75': float(np.percentile(scaled_risk_scores, 75))
            },
            'scaling_method': self.risk_scaling_method,
            'risk_score_range': self.risk_score_range
        }
        
        # Add uncertainty statistics if available
        if uncertainty_scores is not None:
            stats['uncertainty'] = {
                'mean': float(np.mean(uncertainty_scores)),
                'std': float(np.std(uncertainty_scores)),
                'min': float(np.min(uncertainty_scores)),
                'max': float(np.max(uncertainty_scores))
            }
        
        # Add outlier statistics if available
        if outliers is not None:
            stats['outliers'] = {
                'n_outliers': int(np.sum(outliers)),
                'outlier_rate': float(np.mean(outliers))
            }
        
        return stats
    
    def save_pipeline(self, save_path: str) -> None:
        """
        Save the fitted pipeline to disk.
        
        Args:
            save_path: Path to save the pipeline
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before saving")
        
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual components
        joblib.dump(self.clinical_engineer, save_path / 'clinical_engineer.pkl')
        joblib.dump(self.molecular_engineer, save_path / 'molecular_engineer.pkl')
        joblib.dump(self.preprocessor, save_path / 'preprocessor.pkl')
        joblib.dump(self.ensemble_model, save_path / 'ensemble_model.pkl')
        joblib.dump(self.risk_scaler, save_path / 'risk_scaler.pkl')
        
        # Save pipeline metadata
        metadata = {
            'feature_columns': self.feature_columns,
            'preprocessing_stats': self.preprocessing_stats,
            'risk_scaling_method': self.risk_scaling_method,
            'risk_score_range': self.risk_score_range,
            'config': self.config
        }
        
        with open(save_path / 'pipeline_metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Pipeline saved to {save_path}")
    
    def load_pipeline(self, load_path: str) -> None:
        """
        Load a fitted pipeline from disk.
        
        Args:
            load_path: Path to load the pipeline from
        """
        load_path = Path(load_path)
        
        if not load_path.exists():
            raise FileNotFoundError(f"Pipeline path not found: {load_path}")
        
        # Load individual components
        self.clinical_engineer = joblib.load(load_path / 'clinical_engineer.pkl')
        self.molecular_engineer = joblib.load(load_path / 'molecular_engineer.pkl')
        self.preprocessor = joblib.load(load_path / 'preprocessor.pkl')
        self.ensemble_model = joblib.load(load_path / 'ensemble_model.pkl')
        self.risk_scaler = joblib.load(load_path / 'risk_scaler.pkl')
        
        # Load pipeline metadata
        with open(load_path / 'pipeline_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        self.feature_columns = metadata['feature_columns']
        self.preprocessing_stats = metadata['preprocessing_stats']
        self.risk_scaling_method = metadata['risk_scaling_method']
        self.risk_score_range = metadata['risk_score_range']
        
        self.is_fitted = True
        logger.info(f"Pipeline loaded from {load_path}")
    
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """
        Get summary information about the fitted pipeline.
        
        Returns:
            Dictionary with pipeline summary information
        """
        if not self.is_fitted:
            return {'fitted': False}
        
        summary = {
            'fitted': True,
            'n_features': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'preprocessing_stats': self.preprocessing_stats,
            'risk_scaling_method': self.risk_scaling_method,
            'risk_score_range': self.risk_score_range
        }
        
        # Add ensemble summary if available
        if hasattr(self.ensemble_model, 'get_ensemble_summary'):
            summary['ensemble_summary'] = self.ensemble_model.get_ensemble_summary()
        
        return summary