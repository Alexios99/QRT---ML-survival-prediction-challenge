"""
Survival model validation and evaluation utilities.

This module provides comprehensive validation tools for survival models including
IPCW C-index computation, calibration assessment, and statistical testing.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import warnings
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# Survival analysis imports
from sksurv.metrics import concordance_index_ipcw, brier_score, integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index


class SurvivalValidator:
    """
    Comprehensive survival model validation and evaluation framework.
    
    Provides methods for computing IPCW C-index, calibration assessment,
    and statistical testing of survival model performance.
    """
    
    def __init__(self, tau: float = 7.0, random_state: int = 42):
        """
        Initialize the survival validator.
        
        Parameters
        ----------
        tau : float, default=7.0
            Time horizon for evaluation (in years)
        random_state : int, default=42
            Random state for reproducible bootstrap sampling
        """
        self.tau = tau
        self.random_state = random_state
        np.random.seed(random_state)
    
    def compute_ipcw_cindex(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        risk_scores: np.ndarray,
        tau: Optional[float] = None
    ) -> float:
        """
        Compute Inverse Probability of Censoring Weighted (IPCW) C-index.
        
        The IPCW C-index accounts for censoring by weighting observations
        based on the probability of being censored at each time point.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data as structured array with 'event' and 'time' fields
        y_test : np.ndarray
            Test survival data as structured array with 'event' and 'time' fields
        risk_scores : np.ndarray
            Predicted risk scores (higher values = higher risk)
        tau : float, optional
            Time horizon for evaluation. If None, uses self.tau
            
        Returns
        -------
        float
            IPCW C-index value between 0 and 1
            
        Raises
        ------
        ValueError
            If input arrays have mismatched lengths or invalid survival data
        """
        if tau is None:
            tau = self.tau
            
        # Validate inputs
        if len(y_test) != len(risk_scores):
            raise ValueError("y_test and risk_scores must have same length")
            
        if len(y_train) == 0 or len(y_test) == 0:
            raise ValueError("Training and test sets cannot be empty")
        
        # Handle edge cases
        if not np.any(y_test['event']):
            warnings.warn("No events in test set, C-index may be unreliable")
            return 0.5
            
        if np.all(y_test['event']):
            warnings.warn("All observations are events, using standard C-index")
            return concordance_index(y_test['time'], -risk_scores, y_test['event'])
        
        try:
            # Compute IPCW C-index using scikit-survival
            cindex, _, _, _, _ = concordance_index_ipcw(
                y_train, y_test, -risk_scores, tau=tau
            )
            return cindex
            
        except Exception as e:
            warnings.warn(f"IPCW C-index computation failed: {e}. Using standard C-index.")
            return concordance_index(y_test['time'], -risk_scores, y_test['event'])
    
    def bootstrap_cindex_ci(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        risk_scores: np.ndarray,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        tau: Optional[float] = None
    ) -> Tuple[float, float, float]:
        """
        Compute bootstrap confidence intervals for IPCW C-index.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data
        y_test : np.ndarray
            Test survival data
        risk_scores : np.ndarray
            Predicted risk scores
        n_bootstrap : int, default=1000
            Number of bootstrap samples
        confidence_level : float, default=0.95
            Confidence level for intervals
        tau : float, optional
            Time horizon for evaluation
            
        Returns
        -------
        Tuple[float, float, float]
            (point_estimate, lower_ci, upper_ci)
        """
        if tau is None:
            tau = self.tau
            
        # Compute point estimate
        point_estimate = self.compute_ipcw_cindex(y_train, y_test, risk_scores, tau)
        
        # Bootstrap sampling
        n_samples = len(y_test)
        bootstrap_cindices = []
        
        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            y_boot = y_test[indices]
            scores_boot = risk_scores[indices]
            
            try:
                cindex_boot = self.compute_ipcw_cindex(y_train, y_boot, scores_boot, tau)
                bootstrap_cindices.append(cindex_boot)
            except:
                # Skip failed bootstrap samples
                continue
        
        if len(bootstrap_cindices) == 0:
            warnings.warn("All bootstrap samples failed, returning point estimate only")
            return point_estimate, point_estimate, point_estimate
        
        # Compute confidence intervals
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_ci = np.percentile(bootstrap_cindices, lower_percentile)
        upper_ci = np.percentile(bootstrap_cindices, upper_percentile)
        
        return point_estimate, lower_ci, upper_ci
    
    def _validate_survival_data(self, y: np.ndarray) -> None:
        """Validate survival data format and content."""
        if not isinstance(y, np.ndarray):
            raise ValueError("Survival data must be numpy structured array")
            
        if not all(field in y.dtype.names for field in ['event', 'time']):
            raise ValueError("Survival data must have 'event' and 'time' fields")
            
        if np.any(y['time'] < 0):
            raise ValueError("Survival times cannot be negative")
            
        if not np.all(np.isin(y['event'], [0, 1])):
            raise ValueError("Event indicators must be 0 (censored) or 1 (event)")
    
    def compute_cindex_statistics(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        risk_scores: np.ndarray,
        n_bootstrap: int = 1000
    ) -> Dict[str, float]:
        """
        Compute comprehensive C-index statistics with confidence intervals.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data
        y_test : np.ndarray
            Test survival data
        risk_scores : np.ndarray
            Predicted risk scores
        n_bootstrap : int, default=1000
            Number of bootstrap samples
            
        Returns
        -------
        Dict[str, float]
            Dictionary containing C-index statistics
        """
        # Validate inputs
        self._validate_survival_data(y_train)
        self._validate_survival_data(y_test)
        
        # Compute IPCW C-index with confidence intervals
        cindex, lower_ci, upper_ci = self.bootstrap_cindex_ci(
            y_train, y_test, risk_scores, n_bootstrap
        )
        
        # Compute standard C-index for comparison
        standard_cindex = concordance_index(
            y_test['time'], -risk_scores, y_test['event']
        )
        
        # Compute event rate
        event_rate = np.mean(y_test['event'])
        
        # Compute median follow-up time
        median_followup = np.median(y_test['time'])
        
        return {
            'ipcw_cindex': cindex,
            'ipcw_cindex_lower_ci': lower_ci,
            'ipcw_cindex_upper_ci': upper_ci,
            'standard_cindex': standard_cindex,
            'event_rate': event_rate,
            'median_followup': median_followup,
            'n_samples': len(y_test),
            'tau': self.tau
        }
    
    def compute_brier_score(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        survival_probs: np.ndarray,
        time_points: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """
        Compute Brier score for survival probability predictions.
        
        The Brier score measures the accuracy of probabilistic predictions
        for survival at specific time points.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data for censoring distribution estimation
        y_test : np.ndarray
            Test survival data
        survival_probs : np.ndarray
            Predicted survival probabilities at time_points
        time_points : float or np.ndarray
            Time point(s) for evaluation
            
        Returns
        -------
        float or np.ndarray
            Brier score(s) at specified time point(s)
        """
        self._validate_survival_data(y_train)
        self._validate_survival_data(y_test)
        
        if isinstance(time_points, (int, float)):
            time_points = np.array([time_points])
        
        if len(survival_probs.shape) == 1:
            survival_probs = survival_probs.reshape(-1, 1)
        
        if survival_probs.shape[1] != len(time_points):
            raise ValueError("Number of survival probabilities must match number of time points")
        
        try:
            # Compute Brier score using scikit-survival
            brier_scores = brier_score(y_train, y_test, survival_probs, time_points)[1]
            return brier_scores[0] if len(brier_scores) == 1 else brier_scores
        except Exception as e:
            warnings.warn(f"Brier score computation failed: {e}")
            return np.nan
    
    def compute_integrated_brier_score(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        survival_functions: np.ndarray,
        time_points: np.ndarray
    ) -> float:
        """
        Compute Integrated Brier Score (IBS) over a range of time points.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data
        y_test : np.ndarray
            Test survival data
        survival_functions : np.ndarray
            Predicted survival functions (n_samples x n_time_points)
        time_points : np.ndarray
            Time points for integration
            
        Returns
        -------
        float
            Integrated Brier Score
        """
        try:
            ibs = integrated_brier_score(y_train, y_test, survival_functions, time_points)
            return ibs
        except Exception as e:
            warnings.warn(f"Integrated Brier score computation failed: {e}")
            return np.nan
    
    def calibration_plot(
        self,
        y_test: np.ndarray,
        predicted_probs: np.ndarray,
        time_point: float,
        n_bins: int = 10,
        strategy: str = 'quantile'
    ) -> Dict[str, np.ndarray]:
        """
        Generate calibration plot data for survival probability predictions.
        
        Parameters
        ----------
        y_test : np.ndarray
            Test survival data
        predicted_probs : np.ndarray
            Predicted survival probabilities at time_point
        time_point : float
            Time point for calibration assessment
        n_bins : int, default=10
            Number of bins for calibration plot
        strategy : str, default='quantile'
            Binning strategy ('quantile' or 'uniform')
            
        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing calibration plot data
        """
        self._validate_survival_data(y_test)
        
        if len(predicted_probs) != len(y_test):
            raise ValueError("Predicted probabilities and test data must have same length")
        
        # Create observed survival indicators at time_point
        observed_survival = (y_test['time'] > time_point) | (~y_test['event'])
        
        # Create bins
        if strategy == 'quantile':
            bin_edges = np.quantile(predicted_probs, np.linspace(0, 1, n_bins + 1))
        elif strategy == 'uniform':
            bin_edges = np.linspace(predicted_probs.min(), predicted_probs.max(), n_bins + 1)
        else:
            raise ValueError("Strategy must be 'quantile' or 'uniform'")
        
        # Ensure unique bin edges
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            warnings.warn("Cannot create meaningful bins, returning empty calibration data")
            return {
                'bin_centers': np.array([]),
                'observed_frequencies': np.array([]),
                'predicted_frequencies': np.array([]),
                'bin_counts': np.array([])
            }
        
        # Assign observations to bins
        bin_indices = np.digitize(predicted_probs, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_edges) - 2)
        
        # Compute calibration statistics for each bin
        bin_centers = []
        observed_frequencies = []
        predicted_frequencies = []
        bin_counts = []
        
        for i in range(len(bin_edges) - 1):
            mask = bin_indices == i
            if np.sum(mask) == 0:
                continue
                
            bin_counts.append(np.sum(mask))
            bin_centers.append(np.mean(predicted_probs[mask]))
            observed_frequencies.append(np.mean(observed_survival[mask]))
            predicted_frequencies.append(np.mean(predicted_probs[mask]))
        
        return {
            'bin_centers': np.array(bin_centers),
            'observed_frequencies': np.array(observed_frequencies),
            'predicted_frequencies': np.array(predicted_frequencies),
            'bin_counts': np.array(bin_counts)
        }
    
    def calibration_slope_intercept(
        self,
        y_test: np.ndarray,
        predicted_probs: np.ndarray,
        time_point: float
    ) -> Dict[str, float]:
        """
        Compute calibration slope and intercept using logistic regression.
        
        Perfect calibration has slope=1 and intercept=0.
        
        Parameters
        ----------
        y_test : np.ndarray
            Test survival data
        predicted_probs : np.ndarray
            Predicted survival probabilities
        time_point : float
            Time point for calibration assessment
            
        Returns
        -------
        Dict[str, float]
            Dictionary with slope, intercept, and p-values
        """
        from sklearn.linear_model import LogisticRegression
        from scipy.stats import chi2
        
        self._validate_survival_data(y_test)
        
        # Create binary outcome (survived beyond time_point)
        survived = (y_test['time'] > time_point) | (~y_test['event'])
        
        # Convert probabilities to logits (avoiding extreme values)
        epsilon = 1e-15
        predicted_probs_clipped = np.clip(predicted_probs, epsilon, 1 - epsilon)
        logits = np.log(predicted_probs_clipped / (1 - predicted_probs_clipped))
        
        # Fit logistic regression: logit(p) = intercept + slope * logit(predicted_p)
        try:
            lr = LogisticRegression(fit_intercept=True, penalty=None, max_iter=1000)
            lr.fit(logits.reshape(-1, 1), survived)
            
            slope = lr.coef_[0][0]
            intercept = lr.intercept_[0]
            
            # Compute p-values using likelihood ratio test approximation
            # This is a simplified approach - for rigorous testing, use proper statistical tests
            n_samples = len(survived)
            
            # Null model (intercept only)
            lr_null = LogisticRegression(fit_intercept=True, penalty=None, max_iter=1000)
            lr_null.fit(np.zeros((n_samples, 1)), survived)
            
            # Likelihood ratio test statistic
            log_likelihood_full = -lr.score(logits.reshape(-1, 1), survived) * n_samples
            log_likelihood_null = -lr_null.score(np.zeros((n_samples, 1)), survived) * n_samples
            
            lr_stat = 2 * (log_likelihood_full - log_likelihood_null)
            p_value_slope = 1 - chi2.cdf(lr_stat, df=1)
            
            # Test if slope significantly different from 1
            # This requires more complex computation - simplified here
            slope_test_stat = (slope - 1) ** 2  # Simplified
            p_value_slope_eq_1 = 1 - chi2.cdf(slope_test_stat, df=1)
            
            # Test if intercept significantly different from 0
            intercept_test_stat = intercept ** 2  # Simplified
            p_value_intercept_eq_0 = 1 - chi2.cdf(intercept_test_stat, df=1)
            
            return {
                'slope': slope,
                'intercept': intercept,
                'p_value_slope': p_value_slope,
                'p_value_slope_eq_1': p_value_slope_eq_1,
                'p_value_intercept_eq_0': p_value_intercept_eq_0
            }
            
        except Exception as e:
            warnings.warn(f"Calibration slope/intercept computation failed: {e}")
            return {
                'slope': np.nan,
                'intercept': np.nan,
                'p_value_slope': np.nan,
                'p_value_slope_eq_1': np.nan,
                'p_value_intercept_eq_0': np.nan
            }
    
    def comprehensive_calibration_assessment(
        self,
        y_train: np.ndarray,
        y_test: np.ndarray,
        predicted_probs: np.ndarray,
        time_point: Optional[float] = None,
        n_bins: int = 10
    ) -> Dict[str, Union[float, np.ndarray, Dict]]:
        """
        Perform comprehensive calibration assessment including Brier score,
        calibration plot, and slope/intercept analysis.
        
        Parameters
        ----------
        y_train : np.ndarray
            Training survival data
        y_test : np.ndarray
            Test survival data
        predicted_probs : np.ndarray
            Predicted survival probabilities
        time_point : float, optional
            Time point for assessment. If None, uses self.tau
        n_bins : int, default=10
            Number of bins for calibration plot
            
        Returns
        -------
        Dict
            Comprehensive calibration assessment results
        """
        if time_point is None:
            time_point = self.tau
        
        # Compute Brier score
        brier = self.compute_brier_score(y_train, y_test, predicted_probs, time_point)
        
        # Generate calibration plot data
        calibration_data = self.calibration_plot(y_test, predicted_probs, time_point, n_bins)
        
        # Compute calibration slope and intercept
        slope_intercept = self.calibration_slope_intercept(y_test, predicted_probs, time_point)
        
        # Compute calibration metrics
        if len(calibration_data['bin_centers']) > 0:
            # Mean absolute calibration error
            mace = np.mean(np.abs(
                calibration_data['observed_frequencies'] - 
                calibration_data['predicted_frequencies']
            ))
            
            # Maximum calibration error
            max_ce = np.max(np.abs(
                calibration_data['observed_frequencies'] - 
                calibration_data['predicted_frequencies']
            ))
        else:
            mace = np.nan
            max_ce = np.nan
        
        return {
            'brier_score': brier,
            'mean_absolute_calibration_error': mace,
            'max_calibration_error': max_ce,
            'calibration_slope': slope_intercept['slope'],
            'calibration_intercept': slope_intercept['intercept'],
            'calibration_plot_data': calibration_data,
            'slope_intercept_stats': slope_intercept,
            'time_point': time_point
        }