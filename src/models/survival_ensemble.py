"""
Survival model ensemble module for AML risk prediction.

This module implements the SurvivalEnsemble class for combining multiple survival models
using weighted ensemble combination, cross-validation-based weight optimization, and
stacking meta-learner approaches.
"""
import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Any, Union
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw
from scipy.optimize import minimize
import logging

from config.config import get_config


logger = logging.getLogger(__name__)


class SurvivalEnsemble:
    """
    Ensemble class for combining multiple survival models with weighted combination
    and stacking meta-learner approaches.
    
    This class implements cross-validation-based weight optimization for model combination
    and provides stacking meta-learner option using Cox regression on model predictions.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the survival ensemble.
        
        Args:
            config: Configuration dictionary. If None, uses global config.
        """
        self.config = config or get_config().model
        self.random_state = getattr(self.config, 'random_state', 42)
        self.n_cv_folds = getattr(self.config, 'n_cv_folds', 5)
        
        # Model storage
        self.base_models = {}
        self.model_weights = {}
        self.meta_learner = None
        self.ensemble_type = None
        self.cv_scores = {}
        self.fitted = False
        
        # Set random seed for reproducibility
        np.random.seed(self.random_state)
    
    def add_model(self, name: str, model: Any, fitted: bool = False) -> None:
        """
        Add a base model to the ensemble.
        
        Args:
            name: Name identifier for the model
            model: The model object (fitted or unfitted)
            fitted: Whether the model is already fitted
        """
        self.base_models[name] = {
            'model': model,
            'fitted': fitted,
            'weight': 1.0 / (len(self.base_models) + 1)  # Initialize with equal weights
        }
        
        # Redistribute weights equally
        n_models = len(self.base_models)
        for model_info in self.base_models.values():
            model_info['weight'] = 1.0 / n_models
        
        logger.info(f"Added model '{name}' to ensemble. Total models: {n_models}")
    
    def _prepare_survival_data(self, X: pd.DataFrame, y: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare survival data for ensemble training.
        
        Args:
            X: Feature matrix
            y: Survival data (time, event) or structured array
            
        Returns:
            Tuple of (X_array, y_structured) where y_structured is a structured array
        """
        # Convert features to numpy array
        X_array = X.values if isinstance(X, pd.DataFrame) else X
        
        # Handle different y formats
        if isinstance(y, pd.DataFrame):
            if 'OS_STATUS' in y.columns and 'OS_YEARS' in y.columns:
                events = y['OS_STATUS'].astype(bool).values
                times = y['OS_YEARS'].values
            else:
                raise ValueError("DataFrame y must contain 'OS_STATUS' and 'OS_YEARS' columns")
        elif isinstance(y, np.ndarray):
            if y.dtype.names:  # Already structured array
                return X_array, y
            elif len(y.shape) == 2 and y.shape[1] == 2:  # Assume [event, time] format
                events = y[:, 0].astype(bool)
                times = y[:, 1]
            else:
                raise ValueError("Array y must be structured array or have shape (n, 2)")
        else:
            raise ValueError("y must be DataFrame or numpy array")
        
        # Create structured array for scikit-survival
        y_structured = np.array(
            [(event, time) for event, time in zip(events, times)],
            dtype=[('OS_STATUS', bool), ('OS_YEARS', float)]
        )
        
        return X_array, y_structured
    
    def _create_stratification_labels(self, y_structured: np.ndarray) -> np.ndarray:
        """
        Create stratification labels for survival data splitting.
        
        Args:
            y_structured: Structured survival array
            
        Returns:
            Stratification labels combining event status and time quartiles
        """
        events = y_structured['OS_STATUS']
        times = y_structured['OS_YEARS']
        
        # Create time quartiles
        time_quartiles = pd.qcut(times, q=4, labels=False, duplicates='drop')
        
        # Combine event status and time quartiles
        stratify_labels = events.astype(int) * 10 + time_quartiles
        
        return stratify_labels
    
    def _get_model_predictions(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """
        Get predictions from a specific model.
        
        Args:
            model_name: Name of the model
            X: Feature matrix
            
        Returns:
            Risk scores from the model
        """
        model_info = self.base_models[model_name]
        model = model_info['model']
        
        try:
            # Handle different model types
            if hasattr(model, 'predict'):
                predictions = model.predict(X)
            elif hasattr(model, 'predict_risk_scores'):
                predictions = model.predict_risk_scores(X)
            else:
                raise ValueError(f"Model {model_name} doesn't have a predict method")
            
            return predictions
        except Exception as e:
            logger.warning(f"Prediction failed for model {model_name}: {e}")
            # Return zeros as fallback
            return np.zeros(X.shape[0])
    
    def fit_ensemble(self, X: pd.DataFrame, y: Union[pd.DataFrame, np.ndarray], 
                    ensemble_type: str = 'weighted', optimize_weights: bool = True) -> None:
        """
        Fit the ensemble using cross-validation-based weight optimization.
        
        Args:
            X: Feature matrix
            y: Survival data
            ensemble_type: Type of ensemble ('weighted' or 'stacking')
            optimize_weights: Whether to optimize weights via cross-validation
        """
        logger.info(f"Fitting {ensemble_type} ensemble with {len(self.base_models)} models")
        
        if len(self.base_models) == 0:
            raise ValueError("No base models added to ensemble")
        
        # Prepare data
        X_array, y_structured = self._prepare_survival_data(X, y)
        self.ensemble_type = ensemble_type
        
        # Fit base models if not already fitted
        for name, model_info in self.base_models.items():
            if not model_info['fitted']:
                logger.info(f"Fitting base model: {name}")
                try:
                    model_info['model'].fit(X_array, y_structured)
                    model_info['fitted'] = True
                except Exception as e:
                    logger.warning(f"Failed to fit model {name}: {e}")
                    continue
        
        if ensemble_type == 'weighted':
            if optimize_weights:
                self._optimize_weights_cv(X_array, y_structured)
            else:
                # Use equal weights
                n_models = len(self.base_models)
                for model_info in self.base_models.values():
                    model_info['weight'] = 1.0 / n_models
        
        elif ensemble_type == 'stacking':
            self._fit_stacking_meta_learner(X_array, y_structured)
        
        else:
            raise ValueError(f"Unknown ensemble type: {ensemble_type}")
        
        self.fitted = True
        logger.info("Ensemble fitting completed")
    
    def _optimize_weights_cv(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Optimize ensemble weights using cross-validation.
        
        Args:
            X: Feature matrix
            y: Survival data
        """
        logger.info("Optimizing ensemble weights via cross-validation")
        
        # Create CV strategy
        cv_strategy = StratifiedKFold(
            n_splits=self.n_cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        # Create stratification labels
        stratify_labels = self._create_stratification_labels(y)
        
        # Collect cross-validation predictions for each model
        model_names = list(self.base_models.keys())
        cv_predictions = {name: [] for name in model_names}
        cv_targets = []
        
        # Perform cross-validation
        for fold, (train_idx, val_idx) in enumerate(cv_strategy.split(X, stratify_labels)):
            logger.info(f"Processing CV fold {fold + 1}/{self.n_cv_folds}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Store validation targets
            cv_targets.append(y_val)
            
            # Get predictions from each model
            for name in model_names:
                model_info = self.base_models[name]
                model = model_info['model']
                
                try:
                    # Create a copy of the model for this fold
                    if hasattr(model, 'fit'):
                        # Fit model on training fold
                        fold_model = type(model)(**model.get_params()) if hasattr(model, 'get_params') else model
                        fold_model.fit(X_train, y_train)
                        
                        # Get predictions on validation fold
                        val_predictions = fold_model.predict(X_val)
                    else:
                        # Use pre-fitted model
                        val_predictions = model.predict(X_val)
                    
                    cv_predictions[name].append(val_predictions)
                    
                except Exception as e:
                    logger.warning(f"CV prediction failed for model {name} in fold {fold}: {e}")
                    # Use zeros as fallback
                    cv_predictions[name].append(np.zeros(len(val_idx)))
        
        # Concatenate all CV predictions
        for name in model_names:
            if len(cv_predictions[name]) > 0:
                cv_predictions[name] = np.concatenate(cv_predictions[name])
            else:
                cv_predictions[name] = np.array([])
        
        cv_targets = np.concatenate(cv_targets)
        
        # Optimize weights using the CV predictions
        self._optimize_weights_objective(cv_predictions, cv_targets, model_names)
    
    def _optimize_weights_objective(self, cv_predictions: Dict[str, np.ndarray], 
                                  cv_targets: np.ndarray, model_names: List[str]) -> None:
        """
        Optimize ensemble weights using an objective function.
        
        Args:
            cv_predictions: Cross-validation predictions for each model
            cv_targets: Cross-validation targets
            model_names: List of model names
        """
        def objective(weights):
            """Objective function to minimize (negative C-index)."""
            # Ensure weights sum to 1
            weights = weights / np.sum(weights)
            
            # Calculate weighted ensemble predictions
            ensemble_pred = np.zeros_like(cv_predictions[model_names[0]])
            for i, name in enumerate(model_names):
                ensemble_pred += weights[i] * cv_predictions[name]
            
            # Calculate C-index
            try:
                c_index = concordance_index_ipcw(cv_targets, cv_targets, ensemble_pred)[0]
                return -c_index  # Minimize negative C-index
            except Exception:
                return 1.0  # Return poor score on failure
        
        # Initial weights (equal)
        n_models = len(model_names)
        initial_weights = np.ones(n_models) / n_models
        
        # Constraints: weights sum to 1 and are non-negative
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0) for _ in range(n_models)]
        
        # Optimize weights
        try:
            result = minimize(
                objective,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000}
            )
            
            if result.success:
                optimized_weights = result.x / np.sum(result.x)  # Ensure normalization
                
                # Update model weights
                for i, name in enumerate(model_names):
                    self.base_models[name]['weight'] = optimized_weights[i]
                
                logger.info(f"Optimized weights: {dict(zip(model_names, optimized_weights))}")
                logger.info(f"Optimization objective value: {-result.fun:.4f}")
            else:
                logger.warning("Weight optimization failed. Using equal weights.")
                
        except Exception as e:
            logger.warning(f"Weight optimization error: {e}. Using equal weights.")
    
    def _fit_stacking_meta_learner(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit stacking meta-learner using Cox regression on model predictions.
        
        Args:
            X: Feature matrix
            y: Survival data
        """
        logger.info("Fitting stacking meta-learner")
        
        # Create CV strategy
        cv_strategy = StratifiedKFold(
            n_splits=self.n_cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        # Create stratification labels
        stratify_labels = self._create_stratification_labels(y)
        
        # Collect out-of-fold predictions for meta-learner training
        model_names = list(self.base_models.keys())
        n_models = len(model_names)
        meta_features = np.zeros((X.shape[0], n_models))
        
        # Generate out-of-fold predictions
        for fold, (train_idx, val_idx) in enumerate(cv_strategy.split(X, stratify_labels)):
            logger.info(f"Generating meta-features for fold {fold + 1}/{self.n_cv_folds}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Get predictions from each model
            for i, name in enumerate(model_names):
                model_info = self.base_models[name]
                model = model_info['model']
                
                try:
                    # Create a copy of the model for this fold
                    if hasattr(model, 'fit'):
                        fold_model = type(model)(**model.get_params()) if hasattr(model, 'get_params') else model
                        fold_model.fit(X_train, y_train)
                        val_predictions = fold_model.predict(X_val)
                    else:
                        val_predictions = model.predict(X_val)
                    
                    meta_features[val_idx, i] = val_predictions
                    
                except Exception as e:
                    logger.warning(f"Meta-feature generation failed for model {name} in fold {fold}: {e}")
                    meta_features[val_idx, i] = 0.0
        
        # Fit Cox regression meta-learner
        try:
            self.meta_learner = CoxPHSurvivalAnalysis(
                alpha=0.1,  # Light regularization
                ties='breslow',
                n_iter=1000,
                tol=1e-9
            )
            
            # Scale meta-features
            scaler = StandardScaler()
            meta_features_scaled = scaler.fit_transform(meta_features)
            
            # Fit meta-learner
            self.meta_learner.fit(meta_features_scaled, y)
            self.meta_scaler = scaler
            
            logger.info("Stacking meta-learner fitted successfully")
            
        except Exception as e:
            logger.warning(f"Meta-learner fitting failed: {e}. Falling back to weighted ensemble.")
            self.ensemble_type = 'weighted'
            # Use equal weights as fallback
            for model_info in self.base_models.values():
                model_info['weight'] = 1.0 / len(self.base_models)
    
    def predict_risk_scores(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble risk scores for new data.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Ensemble risk scores (higher = higher risk)
        """
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before making predictions")
        
        X_array = X.values if isinstance(X, pd.DataFrame) else X
        
        if self.ensemble_type == 'weighted':
            return self._predict_weighted_ensemble(X_array)
        elif self.ensemble_type == 'stacking':
            return self._predict_stacking_ensemble(X_array)
        else:
            raise ValueError(f"Unknown ensemble type: {self.ensemble_type}")
    
    def _predict_weighted_ensemble(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using weighted ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Weighted ensemble predictions
        """
        ensemble_predictions = np.zeros(X.shape[0])
        total_weight = 0.0
        
        for name, model_info in self.base_models.items():
            if model_info['fitted']:
                try:
                    predictions = self._get_model_predictions(name, X)
                    weight = model_info['weight']
                    
                    ensemble_predictions += weight * predictions
                    total_weight += weight
                    
                except Exception as e:
                    logger.warning(f"Prediction failed for model {name}: {e}")
                    continue
        
        # Normalize by total weight (in case some models failed)
        if total_weight > 0:
            ensemble_predictions /= total_weight
        
        return ensemble_predictions
    
    def _predict_stacking_ensemble(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using stacking meta-learner.
        
        Args:
            X: Feature matrix
            
        Returns:
            Stacking ensemble predictions
        """
        if self.meta_learner is None:
            logger.warning("Meta-learner not available. Falling back to weighted ensemble.")
            return self._predict_weighted_ensemble(X)
        
        # Get predictions from all base models
        model_names = list(self.base_models.keys())
        meta_features = np.zeros((X.shape[0], len(model_names)))
        
        for i, name in enumerate(model_names):
            if self.base_models[name]['fitted']:
                try:
                    predictions = self._get_model_predictions(name, X)
                    meta_features[:, i] = predictions
                except Exception as e:
                    logger.warning(f"Meta-feature generation failed for model {name}: {e}")
                    meta_features[:, i] = 0.0
        
        # Scale meta-features and make predictions
        try:
            meta_features_scaled = self.meta_scaler.transform(meta_features)
            ensemble_predictions = self.meta_learner.predict(meta_features_scaled)
            return ensemble_predictions
        except Exception as e:
            logger.warning(f"Meta-learner prediction failed: {e}. Falling back to weighted ensemble.")
            return self._predict_weighted_ensemble(X)
    
    def get_model_weights(self) -> Dict[str, float]:
        """
        Get the current model weights.
        
        Returns:
            Dictionary mapping model names to their weights
        """
        return {name: info['weight'] for name, info in self.base_models.items()}
    
    def predict_with_uncertainty(self, X: pd.DataFrame, n_bootstrap: int = 100, 
                               confidence_level: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate ensemble predictions with uncertainty quantification.
        
        Args:
            X: Feature matrix for prediction
            n_bootstrap: Number of bootstrap samples for uncertainty estimation
            confidence_level: Confidence level for prediction intervals
            
        Returns:
            Tuple of (predictions, lower_bounds, upper_bounds)
        """
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before making predictions")
        
        X_array = X.values if isinstance(X, pd.DataFrame) else X
        n_samples = X_array.shape[0]
        
        # Collect predictions from all models
        model_predictions = []
        for name, model_info in self.base_models.items():
            if model_info['fitted']:
                try:
                    predictions = self._get_model_predictions(name, X_array)
                    model_predictions.append(predictions)
                except Exception as e:
                    logger.warning(f"Uncertainty prediction failed for model {name}: {e}")
                    continue
        
        if len(model_predictions) == 0:
            raise ValueError("No models available for uncertainty quantification")
        
        model_predictions = np.array(model_predictions)
        
        # Bootstrap sampling for uncertainty estimation
        bootstrap_predictions = []
        np.random.seed(self.random_state)
        
        for _ in range(n_bootstrap):
            # Sample models with replacement
            n_models = len(model_predictions)
            bootstrap_indices = np.random.choice(n_models, size=n_models, replace=True)
            
            # Calculate weighted ensemble prediction for this bootstrap sample
            bootstrap_pred = np.zeros(n_samples)
            total_weight = 0.0
            
            for idx in bootstrap_indices:
                model_name = list(self.base_models.keys())[idx]
                weight = self.base_models[model_name]['weight']
                bootstrap_pred += weight * model_predictions[idx]
                total_weight += weight
            
            if total_weight > 0:
                bootstrap_pred /= total_weight
            
            bootstrap_predictions.append(bootstrap_pred)
        
        bootstrap_predictions = np.array(bootstrap_predictions)
        
        # Calculate ensemble prediction (mean across bootstrap samples)
        ensemble_prediction = np.mean(bootstrap_predictions, axis=0)
        
        # Calculate prediction intervals
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bounds = np.percentile(bootstrap_predictions, lower_percentile, axis=0)
        upper_bounds = np.percentile(bootstrap_predictions, upper_percentile, axis=0)
        
        return ensemble_prediction, lower_bounds, upper_bounds
    
    def get_prediction_uncertainty(self, X: pd.DataFrame) -> np.ndarray:
        """
        Calculate prediction uncertainty based on model disagreement.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Array of uncertainty scores (higher = more uncertain)
        """
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before calculating uncertainty")
        
        X_array = X.values if isinstance(X, pd.DataFrame) else X
        
        # Collect predictions from all models
        model_predictions = []
        for name, model_info in self.base_models.items():
            if model_info['fitted']:
                try:
                    predictions = self._get_model_predictions(name, X_array)
                    model_predictions.append(predictions)
                except Exception as e:
                    logger.warning(f"Uncertainty calculation failed for model {name}: {e}")
                    continue
        
        if len(model_predictions) < 2:
            logger.warning("Need at least 2 models for uncertainty quantification. Returning zeros.")
            return np.zeros(X_array.shape[0])
        
        model_predictions = np.array(model_predictions)
        
        # Calculate uncertainty as standard deviation across models
        uncertainty = np.std(model_predictions, axis=0)
        
        return uncertainty
    
    def detect_prediction_outliers(self, X: pd.DataFrame, uncertainty_threshold: float = 2.0) -> np.ndarray:
        """
        Detect predictions with high uncertainty (potential outliers).
        
        Args:
            X: Feature matrix for prediction
            uncertainty_threshold: Threshold for outlier detection (in standard deviations)
            
        Returns:
            Boolean array indicating outliers (True = outlier)
        """
        uncertainty_scores = self.get_prediction_uncertainty(X)
        
        if len(uncertainty_scores) == 0:
            return np.zeros(X.shape[0], dtype=bool)
        
        # Calculate threshold based on uncertainty distribution
        mean_uncertainty = np.mean(uncertainty_scores)
        std_uncertainty = np.std(uncertainty_scores)
        
        threshold = mean_uncertainty + uncertainty_threshold * std_uncertainty
        
        # Identify outliers
        outliers = uncertainty_scores > threshold
        
        return outliers
    
    def get_confidence_measures(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Calculate various confidence measures for predictions.
        
        Args:
            X: Feature matrix for prediction
            
        Returns:
            Dictionary with different confidence measures
        """
        if not self.fitted:
            raise ValueError("Ensemble must be fitted before calculating confidence")
        
        X_array = X.values if isinstance(X, pd.DataFrame) else X
        
        # Get model predictions
        model_predictions = []
        model_weights = []
        
        for name, model_info in self.base_models.items():
            if model_info['fitted']:
                try:
                    predictions = self._get_model_predictions(name, X_array)
                    model_predictions.append(predictions)
                    model_weights.append(model_info['weight'])
                except Exception as e:
                    logger.warning(f"Confidence calculation failed for model {name}: {e}")
                    continue
        
        if len(model_predictions) == 0:
            n_samples = X_array.shape[0]
            return {
                'model_agreement': np.zeros(n_samples),
                'weighted_variance': np.zeros(n_samples),
                'prediction_stability': np.zeros(n_samples),
                'ensemble_confidence': np.zeros(n_samples)
            }
        
        model_predictions = np.array(model_predictions)
        model_weights = np.array(model_weights)
        
        # Normalize weights
        model_weights = model_weights / np.sum(model_weights)
        
        # Calculate weighted ensemble prediction
        weighted_prediction = np.average(model_predictions, axis=0, weights=model_weights)
        
        # Model agreement (inverse of coefficient of variation)
        mean_pred = np.mean(model_predictions, axis=0)
        std_pred = np.std(model_predictions, axis=0)
        cv = np.where(np.abs(mean_pred) > 1e-8, std_pred / np.abs(mean_pred), std_pred)
        model_agreement = 1.0 / (1.0 + cv)
        
        # Weighted variance
        weighted_variance = np.average((model_predictions - weighted_prediction)**2, 
                                     axis=0, weights=model_weights)
        
        # Prediction stability (inverse of range)
        pred_range = np.max(model_predictions, axis=0) - np.min(model_predictions, axis=0)
        prediction_stability = 1.0 / (1.0 + pred_range)
        
        # Ensemble confidence (combination of agreement and stability)
        ensemble_confidence = (model_agreement + prediction_stability) / 2.0
        
        return {
            'model_agreement': model_agreement,
            'weighted_variance': weighted_variance,
            'prediction_stability': prediction_stability,
            'ensemble_confidence': ensemble_confidence
        }
    
    def get_ensemble_summary(self) -> Dict[str, Any]:
        """
        Get summary information about the ensemble.
        
        Returns:
            Dictionary with ensemble summary information
        """
        summary = {
            'ensemble_type': self.ensemble_type,
            'n_models': len(self.base_models),
            'fitted': self.fitted,
            'model_weights': self.get_model_weights(),
            'cv_scores': self.cv_scores
        }
        
        if self.ensemble_type == 'stacking':
            summary['meta_learner_fitted'] = self.meta_learner is not None
        
        return summary