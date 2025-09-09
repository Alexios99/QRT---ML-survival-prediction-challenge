"""
Survival-aware preprocessing for AML survival prediction.

This module provides the SurvivalPreprocessor class for handling survival-specific
preprocessing tasks including censoring-aware imputation, stratified splitting,
and feature scaling without introducing data leakage.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import KNNImputer
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
import warnings

logger = logging.getLogger(__name__)


class SurvivalPreprocessor:
    """
    Survival-aware preprocessing for AML data.
    
    Provides methods for censoring-aware imputation, stratified survival splitting,
    and feature scaling that respects survival patterns without introducing leakage.
    """
    
    def __init__(self, 
                 imputation_method: str = 'survival_forest',
                 scaler_type: str = 'robust',
                 random_state: int = 42):
        """
        Initialize the survival preprocessor.
        
        Args:
            imputation_method: Method for imputation ('survival_forest', 'cox', 'knn', 'median')
            scaler_type: Type of scaler ('standard', 'robust', 'none')
            random_state: Random state for reproducibility
        """
        self.imputation_method = imputation_method
        self.scaler_type = scaler_type
        self.random_state = random_state
        
        # Store fitted components
        self.imputation_model_ = None
        self.scaler_ = None
        self.imputation_stats_ = {}
        self.is_fitted_ = False
        
        # Validation
        valid_imputation_methods = ['survival_forest', 'cox', 'knn', 'median']
        if imputation_method not in valid_imputation_methods:
            raise ValueError(f"imputation_method must be one of {valid_imputation_methods}")
        
        valid_scaler_types = ['standard', 'robust', 'none']
        if scaler_type not in valid_scaler_types:
            raise ValueError(f"scaler_type must be one of {valid_scaler_types}")
    
    def survival_aware_imputation(self, 
                                 X: pd.DataFrame, 
                                 y: np.ndarray,
                                 fit: bool = True) -> pd.DataFrame:
        """
        Perform survival-aware imputation of missing values.
        
        Args:
            X: Feature DataFrame with missing values
            y: Survival data as structured array with 'event' and 'time' fields
            fit: Whether to fit the imputation model (True for training, False for test)
            
        Returns:
            DataFrame with imputed values
        """
        logger.info(f"Performing survival-aware imputation using {self.imputation_method}")
        
        X_imputed = X.copy()
        
        # Identify columns with missing values
        missing_cols = X_imputed.columns[X_imputed.isnull().any()].tolist()
        
        if not missing_cols:
            logger.info("No missing values found, returning original data")
            return X_imputed
        
        logger.info(f"Found missing values in {len(missing_cols)} columns: {missing_cols}")
        
        if fit:
            # Fit imputation model on training data
            if self.imputation_method == 'survival_forest':
                X_imputed = self._fit_survival_forest_imputation(X_imputed, y, missing_cols)
            elif self.imputation_method == 'cox':
                X_imputed = self._fit_cox_imputation(X_imputed, y, missing_cols)
            elif self.imputation_method == 'knn':
                X_imputed = self._fit_knn_imputation(X_imputed, y, missing_cols)
            elif self.imputation_method == 'median':
                X_imputed = self._fit_median_imputation(X_imputed, y, missing_cols)
        else:
            # Apply fitted imputation model to new data
            if not self.is_fitted_:
                raise ValueError("Must fit imputation model first")
            X_imputed = self._transform_imputation(X_imputed, missing_cols)
        
        # Validate imputation results
        remaining_missing = X_imputed.isnull().sum().sum()
        if remaining_missing > 0:
            logger.warning(f"Still have {remaining_missing} missing values after imputation")
        else:
            logger.info("Successfully imputed all missing values")
        
        return X_imputed
    
    def _fit_survival_forest_imputation(self, 
                                       X: pd.DataFrame, 
                                       y: np.ndarray, 
                                       missing_cols: List[str]) -> pd.DataFrame:
        """Fit survival forest-based imputation."""
        logger.debug("Fitting survival forest imputation")
        
        X_imputed = X.copy()
        if not hasattr(self, 'imputation_model_') or self.imputation_model_ is None:
            self.imputation_model_ = {}
        
        for col in missing_cols:
            logger.debug(f"Imputing column: {col}")
            
            # Get complete cases for this column
            complete_mask = ~X[col].isnull()
            
            if complete_mask.sum() < 10:  # Need minimum samples
                logger.warning(f"Too few complete cases for {col}, using median imputation")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
                continue
            
            # Prepare features for imputation (exclude target column and other missing columns)
            feature_cols = [c for c in X.columns if c != col and X[c].isnull().sum() == 0]
            
            if len(feature_cols) < 2:
                logger.warning(f"Too few complete features for {col}, using median imputation")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
                continue
            
            try:
                # Fit survival forest to predict missing values
                X_complete = X.loc[complete_mask, feature_cols]
                y_complete = y[complete_mask]
                
                # Use survival forest as regressor by predicting risk scores
                rsf = RandomSurvivalForest(
                    n_estimators=50,  # Smaller for imputation
                    max_depth=5,
                    min_samples_split=10,
                    random_state=self.random_state,
                    n_jobs=1  # Avoid nested parallelism
                )
                
                rsf.fit(X_complete, y_complete)
                
                # Predict for missing values
                X_missing = X.loc[~complete_mask, feature_cols]
                if len(X_missing) > 0:
                    # Get risk scores and use them to predict missing values
                    risk_scores_complete = rsf.predict(X_complete)
                    risk_scores_missing = rsf.predict(X_missing)
                    
                    # Use weighted average based on similarity of risk scores
                    imputed_values = self._weighted_imputation_from_risk_scores(
                        X.loc[complete_mask, col].values,
                        risk_scores_complete,
                        risk_scores_missing
                    )
                    
                    X_imputed.loc[~complete_mask, col] = imputed_values
                
                self.imputation_model_[col] = {
                    'method': 'survival_forest',
                    'model': rsf,
                    'feature_cols': feature_cols
                }
                
            except Exception as e:
                logger.warning(f"Survival forest imputation failed for {col}: {e}, using median")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
        
        return X_imputed
    
    def _fit_cox_imputation(self, 
                           X: pd.DataFrame, 
                           y: np.ndarray, 
                           missing_cols: List[str]) -> pd.DataFrame:
        """Fit Cox regression-based imputation."""
        logger.debug("Fitting Cox regression imputation")
        
        X_imputed = X.copy()
        if not hasattr(self, 'imputation_model_') or self.imputation_model_ is None:
            self.imputation_model_ = {}
        
        for col in missing_cols:
            logger.debug(f"Imputing column: {col}")
            
            # Get complete cases for this column
            complete_mask = ~X[col].isnull()
            
            if complete_mask.sum() < 10:
                logger.warning(f"Too few complete cases for {col}, using median imputation")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
                continue
            
            # Prepare features for imputation
            feature_cols = [c for c in X.columns if c != col and X[c].isnull().sum() == 0]
            
            if len(feature_cols) < 2:
                logger.warning(f"Too few complete features for {col}, using median imputation")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
                continue
            
            try:
                # Fit Cox model to get risk scores
                X_complete = X.loc[complete_mask, feature_cols]
                y_complete = y[complete_mask]
                
                cox_model = CoxPHSurvivalAnalysis(alpha=0.1)  # Some regularization
                cox_model.fit(X_complete, y_complete)
                
                # Predict for missing values
                X_missing = X.loc[~complete_mask, feature_cols]
                if len(X_missing) > 0:
                    risk_scores_complete = cox_model.predict(X_complete)
                    risk_scores_missing = cox_model.predict(X_missing)
                    
                    # Use weighted average based on risk score similarity
                    imputed_values = self._weighted_imputation_from_risk_scores(
                        X.loc[complete_mask, col].values,
                        risk_scores_complete,
                        risk_scores_missing
                    )
                    
                    X_imputed.loc[~complete_mask, col] = imputed_values
                
                self.imputation_model_[col] = {
                    'method': 'cox',
                    'model': cox_model,
                    'feature_cols': feature_cols
                }
                
            except Exception as e:
                logger.warning(f"Cox imputation failed for {col}: {e}, using median")
                median_val = X.loc[complete_mask, col].median()
                X_imputed.loc[~complete_mask, col] = median_val
                self.imputation_model_[col] = {'method': 'median', 'value': median_val}
        
        return X_imputed
    
    def _fit_knn_imputation(self, 
                           X: pd.DataFrame, 
                           y: np.ndarray, 
                           missing_cols: List[str]) -> pd.DataFrame:
        """Fit KNN-based imputation with survival weighting."""
        logger.debug("Fitting KNN imputation")
        
        # Only use numeric columns for KNN imputation
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        X_imputed = X.copy()
        if not hasattr(self, 'imputation_model_') or self.imputation_model_ is None:
            self.imputation_model_ = {}
        
        if not numeric_cols:
            logger.warning("No numeric columns found for KNN imputation, using median fallback")
            return self._fit_median_imputation(X_imputed, y, missing_cols)
        
        # Handle numeric columns with KNN
        numeric_missing_cols = [col for col in missing_cols if col in numeric_cols]
        
        if numeric_missing_cols:
            # Use KNN imputer on numeric data only
            knn_imputer = KNNImputer(n_neighbors=5, weights='distance')
            
            # Add survival information as features for KNN
            X_numeric = X[numeric_cols].copy()
            X_numeric['_survival_time'] = y['time']
            X_numeric['_survival_event'] = y['event'].astype(float)
            
            # Fit and transform
            X_numeric_imputed = knn_imputer.fit_transform(X_numeric)
            
            # Convert back to DataFrame and remove survival columns
            X_numeric_df = pd.DataFrame(X_numeric_imputed, columns=X_numeric.columns, index=X.index)
            X_numeric_df = X_numeric_df.drop(['_survival_time', '_survival_event'], axis=1)
            
            # Update the imputed data
            X_imputed[numeric_cols] = X_numeric_df
            
            self.imputation_model_['knn'] = {
                'method': 'knn',
                'model': knn_imputer,
                'numeric_cols': numeric_cols
            }
        
        # Handle categorical columns with mode imputation
        categorical_missing_cols = [col for col in missing_cols if col in categorical_cols]
        
        for col in categorical_missing_cols:
            # Use mode for categorical variables, stratified by event status
            event_mask = y['event'].astype(bool)
            
            mode_event = X.loc[event_mask, col].mode()
            mode_censored = X.loc[~event_mask, col].mode()
            
            # Use overall mode if stratified modes are empty
            if len(mode_event) == 0:
                mode_event = X[col].mode()
            if len(mode_censored) == 0:
                mode_censored = X[col].mode()
            
            # Impute based on event status
            missing_mask = X[col].isnull()
            missing_event_mask = missing_mask & event_mask
            missing_censored_mask = missing_mask & ~event_mask
            
            if len(mode_event) > 0:
                X_imputed.loc[missing_event_mask, col] = mode_event.iloc[0]
            if len(mode_censored) > 0:
                X_imputed.loc[missing_censored_mask, col] = mode_censored.iloc[0]
            
            self.imputation_model_[col] = {
                'method': 'mode',
                'mode_event': mode_event.iloc[0] if len(mode_event) > 0 else None,
                'mode_censored': mode_censored.iloc[0] if len(mode_censored) > 0 else None
            }
        
        return X_imputed
    
    def _fit_median_imputation(self, 
                              X: pd.DataFrame, 
                              y: np.ndarray, 
                              missing_cols: List[str]) -> pd.DataFrame:
        """Fit median imputation stratified by event status."""
        logger.debug("Fitting median imputation")
        
        X_imputed = X.copy()
        if not hasattr(self, 'imputation_model_') or self.imputation_model_ is None:
            self.imputation_model_ = {}
        
        for col in missing_cols:
            # Calculate median separately for censored and uncensored patients
            event_mask = y['event'].astype(bool)
            
            # Handle case where all values are missing
            if X[col].isnull().all():
                # Use a default value (0 for numeric, 'unknown' for categorical)
                if X[col].dtype in ['object', 'category']:
                    default_value = 'unknown'
                else:
                    default_value = 0.0
                
                X_imputed[col] = default_value
                self.imputation_model_[col] = {
                    'method': 'median',
                    'median_event': default_value,
                    'median_censored': default_value
                }
                continue
            
            median_event = X.loc[event_mask, col].median()
            median_censored = X.loc[~event_mask, col].median()
            
            # Handle case where one group has all missing values
            if pd.isna(median_event):
                median_event = X[col].median()
            if pd.isna(median_censored):
                median_censored = X[col].median()
            
            # If still NaN, use 0 as fallback
            if pd.isna(median_event):
                median_event = 0.0 if X[col].dtype != 'object' else 'unknown'
            if pd.isna(median_censored):
                median_censored = 0.0 if X[col].dtype != 'object' else 'unknown'
            
            # Impute based on event status
            missing_mask = X[col].isnull()
            missing_event_mask = missing_mask & event_mask
            missing_censored_mask = missing_mask & ~event_mask
            
            X_imputed.loc[missing_event_mask, col] = median_event
            X_imputed.loc[missing_censored_mask, col] = median_censored
            
            self.imputation_model_[col] = {
                'method': 'median',
                'median_event': median_event,
                'median_censored': median_censored
            }
        
        return X_imputed
    
    def _weighted_imputation_from_risk_scores(self, 
                                            values: np.ndarray,
                                            risk_scores_complete: np.ndarray,
                                            risk_scores_missing: np.ndarray,
                                            k: int = 5) -> np.ndarray:
        """Impute values using weighted average based on risk score similarity."""
        imputed_values = np.zeros(len(risk_scores_missing))
        
        for i, risk_score in enumerate(risk_scores_missing):
            # Find k nearest neighbors by risk score
            distances = np.abs(risk_scores_complete - risk_score)
            nearest_indices = np.argsort(distances)[:k]
            
            # Weight by inverse distance (add small constant to avoid division by zero)
            weights = 1 / (distances[nearest_indices] + 1e-8)
            weights = weights / weights.sum()
            
            # Weighted average of values
            imputed_values[i] = np.average(values[nearest_indices], weights=weights)
        
        return imputed_values
    
    def _transform_imputation(self, X: pd.DataFrame, missing_cols: List[str]) -> pd.DataFrame:
        """Apply fitted imputation to new data."""
        X_imputed = X.copy()
        
        for col in missing_cols:
            if col not in self.imputation_model_:
                continue
                
            missing_mask = X[col].isnull()
            if not missing_mask.any():
                continue
            
            model_info = self.imputation_model_[col]
            method = model_info['method']
            
            if method == 'median':
                if 'value' in model_info:
                    # Simple median
                    X_imputed.loc[missing_mask, col] = model_info['value']
                else:
                    # Stratified median - need event status, use overall median as fallback
                    median_val = (model_info['median_event'] + model_info['median_censored']) / 2
                    X_imputed.loc[missing_mask, col] = median_val
            
            elif method in ['survival_forest', 'cox']:
                try:
                    model = model_info['model']
                    feature_cols = model_info['feature_cols']
                    
                    # Check if all required features are available
                    available_features = [c for c in feature_cols if c in X.columns]
                    if len(available_features) < len(feature_cols) * 0.8:  # Need at least 80% of features
                        logger.warning(f"Missing too many features for {col}, using median fallback")
                        median_val = X.loc[~missing_mask, col].median()
                        X_imputed.loc[missing_mask, col] = median_val
                        continue
                    
                    X_missing = X.loc[missing_mask, available_features]
                    X_complete = X.loc[~missing_mask, available_features]
                    
                    if len(X_complete) > 0 and len(X_missing) > 0:
                        risk_scores_complete = model.predict(X_complete)
                        risk_scores_missing = model.predict(X_missing)
                        
                        imputed_values = self._weighted_imputation_from_risk_scores(
                            X.loc[~missing_mask, col].values,
                            risk_scores_complete,
                            risk_scores_missing
                        )
                        
                        X_imputed.loc[missing_mask, col] = imputed_values
                    
                except Exception as e:
                    logger.warning(f"Failed to apply {method} imputation for {col}: {e}")
                    # Fallback to median
                    median_val = X.loc[~missing_mask, col].median()
                    X_imputed.loc[missing_mask, col] = median_val
        
        return X_imputed
    
    def stratified_survival_split(self, 
                                 X: pd.DataFrame, 
                                 y: np.ndarray,
                                 test_size: float = 0.2,
                                 stratify_cols: Optional[List[str]] = None,
                                 min_events_per_fold: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Perform stratified survival data splitting.
        
        Args:
            X: Feature DataFrame
            y: Survival data as structured array
            test_size: Proportion of data for test set
            stratify_cols: Columns to use for stratification (e.g., ['CENTER'])
            min_events_per_fold: Minimum number of events required per fold
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Performing stratified survival data splitting")
        
        # Create stratification labels
        stratify_labels = self._create_stratification_labels(X, y, stratify_cols)
        
        # Perform stratified split
        try:
            indices = np.arange(len(X))
            train_idx, test_idx = train_test_split(
                indices,
                test_size=test_size,
                stratify=stratify_labels,
                random_state=self.random_state
            )
            
            # Validate split quality
            self._validate_split_quality(y[train_idx], y[test_idx], min_events_per_fold)
            
            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_train = y[train_idx]
            y_test = y[test_idx]
            
            logger.info(f"Split completed: train={len(X_train)}, test={len(X_test)}")
            logger.info(f"Train events: {y_train['event'].sum()}/{len(y_train)} ({y_train['event'].mean():.3f})")
            logger.info(f"Test events: {y_test['event'].sum()}/{len(y_test)} ({y_test['event'].mean():.3f})")
            
            return X_train, X_test, y_train, y_test
            
        except ValueError as e:
            logger.warning(f"Stratified split failed: {e}, falling back to simple split")
            return self._simple_survival_split(X, y, test_size)
    
    def _create_stratification_labels(self, 
                                    X: pd.DataFrame, 
                                    y: np.ndarray, 
                                    stratify_cols: Optional[List[str]]) -> np.ndarray:
        """Create labels for stratification."""
        # Start with event status
        event_status = y['event'].astype(int)
        
        # Add survival time quartiles
        time_quartiles = pd.qcut(y['time'], q=4, labels=False, duplicates='drop')
        
        # Combine event status and time quartiles
        base_labels = event_status * 10 + time_quartiles
        
        # Add additional stratification columns if provided
        if stratify_cols:
            available_cols = [col for col in stratify_cols if col in X.columns]
            if available_cols:
                logger.info(f"Using stratification columns: {available_cols}")
                
                # Encode categorical variables
                for col in available_cols:
                    if X[col].dtype == 'object':
                        # Convert to categorical codes
                        col_codes = pd.Categorical(X[col]).codes
                        # Handle missing values
                        col_codes = np.where(col_codes == -1, col_codes.max() + 1, col_codes)
                    else:
                        # Bin numeric variables
                        col_codes = pd.qcut(X[col], q=min(5, X[col].nunique()), 
                                          labels=False, duplicates='drop')
                        col_codes = np.nan_to_num(col_codes, nan=col_codes.max() + 1)
                    
                    # Combine with base labels
                    base_labels = base_labels * 100 + col_codes.astype(int)
        
        # Ensure we don't have too many unique labels (would make stratification impossible)
        unique_labels = np.unique(base_labels)
        if len(unique_labels) > len(X) * 0.5:
            logger.warning("Too many unique stratification labels, simplifying")
            # Fall back to simpler stratification
            base_labels = event_status * 4 + time_quartiles
        
        return base_labels
    
    def _validate_split_quality(self, 
                               y_train: np.ndarray, 
                               y_test: np.ndarray, 
                               min_events_per_fold: int) -> None:
        """Validate the quality of the survival split."""
        train_events = y_train['event'].sum()
        test_events = y_test['event'].sum()
        
        if train_events < min_events_per_fold:
            raise ValueError(f"Training set has only {train_events} events, need at least {min_events_per_fold}")
        
        if test_events < min_events_per_fold:
            raise ValueError(f"Test set has only {test_events} events, need at least {min_events_per_fold}")
        
        # Check event rate similarity
        train_event_rate = y_train['event'].mean()
        test_event_rate = y_test['event'].mean()
        rate_diff = abs(train_event_rate - test_event_rate)
        
        if rate_diff > 0.1:  # More than 10% difference
            logger.warning(f"Event rates differ significantly: train={train_event_rate:.3f}, test={test_event_rate:.3f}")
    
    def _simple_survival_split(self, 
                              X: pd.DataFrame, 
                              y: np.ndarray, 
                              test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Fallback to simple random split."""
        logger.info("Using simple random split")
        
        indices = np.arange(len(X))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=self.random_state
        )
        
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]
        
        return X_train, X_test, y_train, y_test
    
    def create_survival_cv_folds(self, 
                                X: pd.DataFrame, 
                                y: np.ndarray,
                                n_splits: int = 5,
                                stratify_cols: Optional[List[str]] = None,
                                min_events_per_fold: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create cross-validation folds with survival-aware stratification.
        
        Args:
            X: Feature DataFrame
            y: Survival data as structured array
            n_splits: Number of CV folds
            stratify_cols: Columns to use for stratification
            min_events_per_fold: Minimum events per fold
            
        Returns:
            List of (train_indices, val_indices) tuples
        """
        logger.info(f"Creating {n_splits} survival-aware CV folds")
        
        # Create stratification labels
        stratify_labels = self._create_stratification_labels(X, y, stratify_cols)
        
        try:
            # Use stratified k-fold
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            folds = list(skf.split(X, stratify_labels))
            
            # Validate each fold
            valid_folds = []
            for i, (train_idx, val_idx) in enumerate(folds):
                y_train_fold = y[train_idx]
                y_val_fold = y[val_idx]
                
                train_events = y_train_fold['event'].sum()
                val_events = y_val_fold['event'].sum()
                
                if train_events >= min_events_per_fold and val_events >= min_events_per_fold:
                    valid_folds.append((train_idx, val_idx))
                    logger.debug(f"Fold {i}: train_events={train_events}, val_events={val_events}")
                else:
                    logger.warning(f"Fold {i} has insufficient events: train={train_events}, val={val_events}")
            
            if len(valid_folds) < 3:  # Need at least 3 folds
                raise ValueError("Too few valid folds created")
            
            logger.info(f"Created {len(valid_folds)} valid CV folds")
            return valid_folds
            
        except Exception as e:
            logger.warning(f"Stratified CV failed: {e}, using simple CV")
            return self._simple_cv_folds(X, y, n_splits, min_events_per_fold)
    
    def _simple_cv_folds(self, 
                        X: pd.DataFrame, 
                        y: np.ndarray, 
                        n_splits: int,
                        min_events_per_fold: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Create simple CV folds without stratification."""
        from sklearn.model_selection import KFold
        
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        folds = []
        
        for train_idx, val_idx in kf.split(X):
            y_train_fold = y[train_idx]
            y_val_fold = y[val_idx]
            
            if y_train_fold['event'].sum() >= min_events_per_fold and y_val_fold['event'].sum() >= min_events_per_fold:
                folds.append((train_idx, val_idx))
        
        return folds
    
    def scale_features(self, 
                      X_train: pd.DataFrame, 
                      X_test: Optional[pd.DataFrame] = None) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Scale features using fitted scaler.
        
        Args:
            X_train: Training features to fit scaler
            X_test: Test features to transform (optional)
            
        Returns:
            Scaled training features, or tuple of (scaled_train, scaled_test)
        """
        if self.scaler_type == 'none':
            logger.info("No scaling applied")
            return (X_train, X_test) if X_test is not None else X_train
        
        logger.info(f"Scaling features using {self.scaler_type} scaler")
        
        # Select numeric columns only
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            logger.warning("No numeric columns found for scaling")
            return (X_train, X_test) if X_test is not None else X_train
        
        # Initialize scaler
        if self.scaler_type == 'standard':
            self.scaler_ = StandardScaler()
        elif self.scaler_type == 'robust':
            self.scaler_ = RobustScaler()
        
        # Fit and transform training data
        X_train_scaled = X_train.copy()
        X_train_scaled[numeric_cols] = self.scaler_.fit_transform(X_train[numeric_cols])
        
        if X_test is not None:
            # Transform test data
            X_test_scaled = X_test.copy()
            X_test_scaled[numeric_cols] = self.scaler_.transform(X_test[numeric_cols])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def fit_transform(self, 
                     X: pd.DataFrame, 
                     y: np.ndarray) -> pd.DataFrame:
        """
        Fit preprocessing pipeline and transform training data.
        
        Args:
            X: Training feature DataFrame
            y: Training survival data
            
        Returns:
            Preprocessed training features
        """
        logger.info("Fitting survival preprocessing pipeline")
        
        # Step 1: Imputation
        X_imputed = self.survival_aware_imputation(X, y, fit=True)
        
        # Step 2: Scaling
        X_scaled = self.scale_features(X_imputed)
        
        self.is_fitted_ = True
        logger.info("Survival preprocessing pipeline fitted successfully")
        
        return X_scaled
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessing pipeline.
        
        Args:
            X: New feature DataFrame
            
        Returns:
            Preprocessed features
        """
        if not self.is_fitted_:
            raise ValueError("Must call fit_transform first")
        
        logger.info("Applying fitted survival preprocessing pipeline")
        
        # Step 1: Imputation
        X_imputed = self.survival_aware_imputation(X, y=None, fit=False)
        
        # Step 2: Scaling
        if self.scaler_ is not None and self.scaler_type != 'none':
            numeric_cols = X_imputed.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                X_scaled = X_imputed.copy()
                X_scaled[numeric_cols] = self.scaler_.transform(X_imputed[numeric_cols])
            else:
                X_scaled = X_imputed
        else:
            X_scaled = X_imputed
        
        return X_scaled
    
    def get_preprocessing_info(self) -> Dict:
        """Get information about the fitted preprocessing pipeline."""
        if not self.is_fitted_:
            return {"fitted": False}
        
        info = {
            "fitted": True,
            "imputation_method": self.imputation_method,
            "scaler_type": self.scaler_type,
            "imputed_columns": list(self.imputation_model_.keys()) if self.imputation_model_ else [],
            "scaler_fitted": self.scaler_ is not None
        }
        
        return info