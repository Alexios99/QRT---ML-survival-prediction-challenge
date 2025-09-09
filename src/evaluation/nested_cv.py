"""
Nested cross-validation evaluation with statistical significance testing.

This module implements comprehensive nested cross-validation for survival models
with statistical significance testing, permutation tests, and bootstrap confidence intervals.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
import warnings
from scipy import stats
from scipy.stats import wilcoxon, ttest_rel, permutation_test
import logging
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import resample
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns

from src.evaluation.survival_validator import SurvivalValidator
from src.models.survival_trainer import SurvivalModelTrainer
from src.preprocessing.survival_preprocessor import SurvivalPreprocessor

logger = logging.getLogger(__name__)


class NestedCVEvaluator:
    """
    Nested cross-validation evaluator with statistical significance testing.
    
    Implements nested CV with outer loop for performance estimation and inner loop
    for hyperparameter tuning, along with comprehensive statistical testing.
    """
    
    def __init__(self, 
                 outer_cv_folds: int = 5,
                 inner_cv_folds: int = 3,
                 random_state: int = 42,
                 tau: float = 7.0,
                 n_bootstrap: int = 1000,
                 n_permutations: int = 1000):
        """
        Initialize nested CV evaluator.
        
        Parameters
        ----------
        outer_cv_folds : int, default=5
            Number of outer CV folds for performance estimation
        inner_cv_folds : int, default=3
            Number of inner CV folds for hyperparameter tuning
        random_state : int, default=42
            Random state for reproducibility
        tau : float, default=7.0
            Time horizon for survival evaluation
        n_bootstrap : int, default=1000
            Number of bootstrap samples for confidence intervals
        n_permutations : int, default=1000
            Number of permutations for significance testing
        """
        self.outer_cv_folds = outer_cv_folds
        self.inner_cv_folds = inner_cv_folds
        self.random_state = random_state
        self.tau = tau
        self.n_bootstrap = n_bootstrap
        self.n_permutations = n_permutations
        
        # Initialize components
        self.validator = SurvivalValidator(tau=tau, random_state=random_state)
        self.preprocessor = SurvivalPreprocessor(random_state=random_state)
        
        # Results storage
        self.cv_results = {}
        self.statistical_tests = {}
        self.feature_importance_tests = {}
        
        np.random.seed(random_state)
    
    def nested_cv_evaluation(self,
                           X: pd.DataFrame,
                           y: Union[pd.DataFrame, np.ndarray],
                           models: Dict[str, Dict[str, Any]],
                           stratify_cols: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Perform nested cross-validation evaluation of multiple models.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        y : pd.DataFrame or np.ndarray
            Survival data with time and event columns
        models : Dict[str, Dict[str, Any]]
            Dictionary of model configurations
            Format: {'model_name': {'type': 'cox'|'rsf'|'xgb', 'params': {...}}}
        stratify_cols : List[str], optional
            Columns to use for stratification
            
        Returns
        -------
        Dict[str, Any]
            Comprehensive evaluation results with statistical tests
        """
        logger.info(f"Starting nested CV evaluation with {self.outer_cv_folds} outer folds")
        
        # Prepare survival data
        if isinstance(y, pd.DataFrame):
            y_structured = np.array(
                [(row['OS_STATUS'], row['OS_YEARS']) for _, row in y.iterrows()],
                dtype=[('event', bool), ('time', float)]
            )
        else:
            y_structured = y
        
        # Create stratification labels
        stratify_labels = self._create_stratification_labels(y_structured, X, stratify_cols)
        
        # Initialize outer CV
        outer_cv = StratifiedKFold(
            n_splits=self.outer_cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        # Storage for fold results
        fold_results = {model_name: [] for model_name in models.keys()}
        fold_predictions = {model_name: [] for model_name in models.keys()}
        fold_true_values = []
        fold_train_data = []
        
        # Perform outer CV
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, stratify_labels)):
            logger.info(f"Processing outer fold {fold_idx + 1}/{self.outer_cv_folds}")
            
            # Split data
            X_train_outer, X_test_outer = X.iloc[train_idx], X.iloc[test_idx]
            y_train_outer, y_test_outer = y_structured[train_idx], y_structured[test_idx]
            
            # Store fold data for later analysis
            fold_true_values.append(y_test_outer)
            fold_train_data.append(y_train_outer)
            
            # Preprocess data
            X_train_processed = self.preprocessor.fit_transform(X_train_outer, y_train_outer)
            X_test_processed = self.preprocessor.transform(X_test_outer)
            
            # Train and evaluate each model
            for model_name, model_config in models.items():
                try:
                    # Initialize trainer for this fold
                    trainer = SurvivalModelTrainer()
                    trainer.n_inner_cv_folds = self.inner_cv_folds
                    trainer.random_state = self.random_state + fold_idx  # Different seed per fold
                    
                    # Train model with inner CV for hyperparameter tuning
                    model_type = model_config['type']
                    model_params = model_config.get('params', {})
                    
                    if model_type == 'cox':
                        model = trainer.train_cox_model(
                            X_train_processed, y_train_outer, 
                            cv_tune=True, **model_params
                        )
                    elif model_type == 'rsf':
                        model = trainer.train_rsf_model(
                            X_train_processed, y_train_outer,
                            cv_tune=True, **model_params
                        )
                    elif model_type == 'xgb':
                        model = trainer.train_xgb_cox(
                            X_train_processed, y_train_outer,
                            cv_tune=True, **model_params
                        )
                    else:
                        raise ValueError(f"Unknown model type: {model_type}")
                    
                    # Make predictions
                    risk_scores = trainer.predict_risk_scores(model_type, X_test_processed)
                    fold_predictions[model_name].append(risk_scores)
                    
                    # Evaluate performance
                    fold_metrics = self.validator.compute_cindex_statistics(
                        y_train_outer, y_test_outer, risk_scores, self.n_bootstrap
                    )
                    
                    # Add additional metrics
                    fold_metrics.update({
                        'fold': fold_idx,
                        'n_train': len(y_train_outer),
                        'n_test': len(y_test_outer),
                        'train_event_rate': np.mean(y_train_outer['event']),
                        'test_event_rate': np.mean(y_test_outer['event'])
                    })
                    
                    fold_results[model_name].append(fold_metrics)
                    
                    logger.info(f"Fold {fold_idx + 1} - {model_name}: "
                              f"C-index = {fold_metrics['ipcw_cindex']:.4f}")
                    
                except Exception as e:
                    logger.error(f"Error in fold {fold_idx + 1} for model {model_name}: {e}")
                    # Add placeholder results for failed fold
                    fold_results[model_name].append({
                        'fold': fold_idx,
                        'ipcw_cindex': np.nan,
                        'error': str(e)
                    })
                    fold_predictions[model_name].append(np.full(len(test_idx), np.nan))
        
        # Aggregate results across folds
        aggregated_results = self._aggregate_cv_results(fold_results)
        
        # Perform statistical significance testing
        statistical_tests = self._perform_statistical_tests(
            fold_results, fold_predictions, fold_true_values, fold_train_data
        )
        
        # Perform feature importance significance testing
        feature_importance_tests = self._test_feature_importance_significance(
            X, y_structured, models, stratify_labels
        )
        
        # Store results
        self.cv_results = {
            'fold_results': fold_results,
            'aggregated_results': aggregated_results,
            'statistical_tests': statistical_tests,
            'feature_importance_tests': feature_importance_tests,
            'cv_config': {
                'outer_cv_folds': self.outer_cv_folds,
                'inner_cv_folds': self.inner_cv_folds,
                'tau': self.tau,
                'n_bootstrap': self.n_bootstrap,
                'n_permutations': self.n_permutations
            }
        }
        
        return self.cv_results
    
    def _create_stratification_labels(self,
                                    y_structured: np.ndarray,
                                    X: pd.DataFrame,
                                    stratify_cols: Optional[List[str]] = None) -> np.ndarray:
        """
        Create stratification labels for survival data splitting.
        
        Parameters
        ----------
        y_structured : np.ndarray
            Structured survival array
        X : pd.DataFrame
            Feature matrix
        stratify_cols : List[str], optional
            Additional columns for stratification
            
        Returns
        -------
        np.ndarray
            Stratification labels
        """
        events = y_structured['event']
        times = y_structured['time']
        
        # Create time quartiles
        time_quartiles = pd.qcut(times, q=4, labels=False, duplicates='drop')
        
        # Base stratification: event status + time quartiles
        stratify_labels = events.astype(int) * 10 + time_quartiles
        
        # Add additional stratification columns if specified
        if stratify_cols:
            for col in stratify_cols:
                if col in X.columns:
                    # Convert to categorical and add to stratification
                    col_categories = pd.qcut(X[col], q=3, labels=False, duplicates='drop')
                    stratify_labels = stratify_labels * 10 + col_categories
        
        return stratify_labels
    
    def _aggregate_cv_results(self, fold_results: Dict[str, List[Dict]]) -> Dict[str, Dict]:
        """
        Aggregate cross-validation results across folds.
        
        Parameters
        ----------
        fold_results : Dict[str, List[Dict]]
            Results from each fold for each model
            
        Returns
        -------
        Dict[str, Dict]
            Aggregated statistics for each model
        """
        aggregated = {}
        
        for model_name, results in fold_results.items():
            # Extract metrics from successful folds
            valid_results = [r for r in results if not np.isnan(r.get('ipcw_cindex', np.nan))]
            
            if len(valid_results) == 0:
                logger.warning(f"No valid results for model {model_name}")
                aggregated[model_name] = {'n_valid_folds': 0}
                continue
            
            # Calculate statistics
            cindices = [r['ipcw_cindex'] for r in valid_results]
            
            aggregated[model_name] = {
                'mean_cindex': np.mean(cindices),
                'std_cindex': np.std(cindices),
                'median_cindex': np.median(cindices),
                'min_cindex': np.min(cindices),
                'max_cindex': np.max(cindices),
                'n_valid_folds': len(valid_results),
                'fold_cindices': cindices
            }
            
            # Add confidence intervals if available
            if 'ipcw_cindex_lower_ci' in valid_results[0]:
                lower_cis = [r['ipcw_cindex_lower_ci'] for r in valid_results]
                upper_cis = [r['ipcw_cindex_upper_ci'] for r in valid_results]
                
                aggregated[model_name].update({
                    'mean_lower_ci': np.mean(lower_cis),
                    'mean_upper_ci': np.mean(upper_cis)
                })
        
        return aggregated
    
    def _perform_statistical_tests(self,
                                 fold_results: Dict[str, List[Dict]],
                                 fold_predictions: Dict[str, List[np.ndarray]],
                                 fold_true_values: List[np.ndarray],
                                 fold_train_data: List[np.ndarray]) -> Dict[str, Any]:
        """
        Perform statistical significance tests comparing model performance.
        
        Parameters
        ----------
        fold_results : Dict[str, List[Dict]]
            Results from each fold for each model
        fold_predictions : Dict[str, List[np.ndarray]]
            Predictions from each fold for each model
        fold_true_values : List[np.ndarray]
            True survival data for each fold
        fold_train_data : List[np.ndarray]
            Training survival data for each fold
            
        Returns
        -------
        Dict[str, Any]
            Statistical test results
        """
        logger.info("Performing statistical significance tests")
        
        statistical_tests = {}
        model_names = list(fold_results.keys())
        
        # Pairwise comparisons between models
        pairwise_tests = {}
        
        for model1, model2 in combinations(model_names, 2):
            # Extract C-indices for comparison
            cindices1 = [r['ipcw_cindex'] for r in fold_results[model1] 
                        if not np.isnan(r.get('ipcw_cindex', np.nan))]
            cindices2 = [r['ipcw_cindex'] for r in fold_results[model2]
                        if not np.isnan(r.get('ipcw_cindex', np.nan))]
            
            if len(cindices1) != len(cindices2) or len(cindices1) < 3:
                logger.warning(f"Insufficient data for comparison between {model1} and {model2}")
                continue
            
            # Paired t-test
            try:
                t_stat, t_pvalue = ttest_rel(cindices1, cindices2)
                
                # Wilcoxon signed-rank test (non-parametric alternative)
                w_stat, w_pvalue = wilcoxon(cindices1, cindices2, alternative='two-sided')
                
                # Effect size (Cohen's d for paired samples)
                differences = np.array(cindices1) - np.array(cindices2)
                cohens_d = np.mean(differences) / np.std(differences) if np.std(differences) > 0 else 0
                
                # Bootstrap confidence interval for difference
                diff_ci = self._bootstrap_difference_ci(cindices1, cindices2)
                
                pairwise_tests[f"{model1}_vs_{model2}"] = {
                    'paired_t_test': {
                        'statistic': t_stat,
                        'p_value': t_pvalue,
                        'significant': t_pvalue < 0.05
                    },
                    'wilcoxon_test': {
                        'statistic': w_stat,
                        'p_value': w_pvalue,
                        'significant': w_pvalue < 0.05
                    },
                    'effect_size': {
                        'cohens_d': cohens_d,
                        'interpretation': self._interpret_cohens_d(cohens_d)
                    },
                    'difference_ci': diff_ci,
                    'mean_difference': np.mean(differences),
                    'std_difference': np.std(differences)
                }
                
            except Exception as e:
                logger.warning(f"Statistical test failed for {model1} vs {model2}: {e}")
                continue
        
        statistical_tests['pairwise_comparisons'] = pairwise_tests
        
        # Permutation tests for model performance
        permutation_tests = self._perform_permutation_tests(
            fold_predictions, fold_true_values, fold_train_data
        )
        statistical_tests['permutation_tests'] = permutation_tests
        
        # Bootstrap confidence intervals for individual models
        bootstrap_cis = {}
        for model_name in model_names:
            cindices = [r['ipcw_cindex'] for r in fold_results[model_name]
                       if not np.isnan(r.get('ipcw_cindex', np.nan))]
            
            if len(cindices) >= 3:
                ci = self._bootstrap_ci(cindices)
                bootstrap_cis[model_name] = ci
        
        statistical_tests['bootstrap_confidence_intervals'] = bootstrap_cis
        
        return statistical_tests
    
    def _bootstrap_difference_ci(self,
                               values1: List[float],
                               values2: List[float],
                               confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate bootstrap confidence interval for difference between two sets of values.
        
        Parameters
        ----------
        values1, values2 : List[float]
            Values to compare
        confidence_level : float, default=0.95
            Confidence level for interval
            
        Returns
        -------
        Dict[str, float]
            Confidence interval bounds
        """
        values1, values2 = np.array(values1), np.array(values2)
        n_samples = len(values1)
        
        bootstrap_diffs = []
        for _ in range(self.n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            boot_diff = np.mean(values1[indices]) - np.mean(values2[indices])
            bootstrap_diffs.append(boot_diff)
        
        # Calculate confidence interval
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        return {
            'lower': np.percentile(bootstrap_diffs, lower_percentile),
            'upper': np.percentile(bootstrap_diffs, upper_percentile),
            'mean': np.mean(bootstrap_diffs)
        }
    
    def _bootstrap_ci(self,
                     values: List[float],
                     confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate bootstrap confidence interval for a single set of values.
        
        Parameters
        ----------
        values : List[float]
            Values for CI calculation
        confidence_level : float, default=0.95
            Confidence level
            
        Returns
        -------
        Dict[str, float]
            Confidence interval bounds
        """
        values = np.array(values)
        n_samples = len(values)
        
        bootstrap_means = []
        for _ in range(self.n_bootstrap):
            boot_sample = resample(values, n_samples=n_samples, random_state=None)
            bootstrap_means.append(np.mean(boot_sample))
        
        # Calculate confidence interval
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        return {
            'lower': np.percentile(bootstrap_means, lower_percentile),
            'upper': np.percentile(bootstrap_means, upper_percentile),
            'mean': np.mean(bootstrap_means)
        }
    
    def _interpret_cohens_d(self, cohens_d: float) -> str:
        """
        Interpret Cohen's d effect size.
        
        Parameters
        ----------
        cohens_d : float
            Cohen's d value
            
        Returns
        -------
        str
            Interpretation of effect size
        """
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def _perform_permutation_tests(self,
                                 fold_predictions: Dict[str, List[np.ndarray]],
                                 fold_true_values: List[np.ndarray],
                                 fold_train_data: List[np.ndarray]) -> Dict[str, Any]:
        """
        Perform permutation tests to assess if model performance is significantly
        better than random.
        
        Parameters
        ----------
        fold_predictions : Dict[str, List[np.ndarray]]
            Model predictions for each fold
        fold_true_values : List[np.ndarray]
            True survival data for each fold
        fold_train_data : List[np.ndarray]
            Training data for each fold
            
        Returns
        -------
        Dict[str, Any]
            Permutation test results
        """
        logger.info("Performing permutation tests")
        
        permutation_results = {}
        
        for model_name, predictions_list in fold_predictions.items():
            try:
                # Calculate observed C-indices
                observed_cindices = []
                for fold_idx, (predictions, y_test, y_train) in enumerate(
                    zip(predictions_list, fold_true_values, fold_train_data)
                ):
                    if not np.any(np.isnan(predictions)):
                        c_index = self.validator.compute_ipcw_cindex(
                            y_train, y_test, predictions
                        )
                        observed_cindices.append(c_index)
                
                if len(observed_cindices) == 0:
                    continue
                
                observed_mean = np.mean(observed_cindices)
                
                # Perform permutation test
                def statistic_func(y_true_list, y_pred_list):
                    """Calculate mean C-index across folds."""
                    cindices = []
                    for y_test, y_train, predictions in zip(y_true_list, fold_train_data, y_pred_list):
                        try:
                            c_index = self.validator.compute_ipcw_cindex(
                                y_train, y_test, predictions
                            )
                            cindices.append(c_index)
                        except:
                            continue
                    return np.mean(cindices) if cindices else 0.5
                
                # Create permuted labels (shuffle survival times while keeping events)
                permuted_cindices = []
                for _ in range(self.n_permutations):
                    permuted_predictions = []
                    for predictions in predictions_list:
                        if not np.any(np.isnan(predictions)):
                            # Randomly permute predictions
                            perm_pred = np.random.permutation(predictions)
                            permuted_predictions.append(perm_pred)
                        else:
                            permuted_predictions.append(predictions)
                    
                    # Calculate C-index for permuted predictions
                    perm_cindices = []
                    for fold_idx, (perm_pred, y_test, y_train) in enumerate(
                        zip(permuted_predictions, fold_true_values, fold_train_data)
                    ):
                        if not np.any(np.isnan(perm_pred)):
                            c_index = self.validator.compute_ipcw_cindex(
                                y_train, y_test, perm_pred
                            )
                            perm_cindices.append(c_index)
                    
                    if perm_cindices:
                        permuted_cindices.append(np.mean(perm_cindices))
                
                # Calculate p-value
                if permuted_cindices:
                    p_value = np.mean(np.array(permuted_cindices) >= observed_mean)
                    
                    permutation_results[model_name] = {
                        'observed_mean_cindex': observed_mean,
                        'null_distribution_mean': np.mean(permuted_cindices),
                        'null_distribution_std': np.std(permuted_cindices),
                        'p_value': p_value,
                        'significant': p_value < 0.05,
                        'n_permutations': len(permuted_cindices)
                    }
                
            except Exception as e:
                logger.warning(f"Permutation test failed for {model_name}: {e}")
                continue
        
        return permutation_results
    
    def _test_feature_importance_significance(self,
                                            X: pd.DataFrame,
                                            y: np.ndarray,
                                            models: Dict[str, Dict[str, Any]],
                                            stratify_labels: np.ndarray) -> Dict[str, Any]:
        """
        Test statistical significance of feature importance using permutation tests.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        y : np.ndarray
            Survival data
        models : Dict[str, Dict[str, Any]]
            Model configurations
        stratify_labels : np.ndarray
            Stratification labels
            
        Returns
        -------
        Dict[str, Any]
            Feature importance significance test results
        """
        logger.info("Testing feature importance significance")
        
        feature_tests = {}
        
        # Use a single train/test split for feature importance testing
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=stratify_labels, random_state=self.random_state
        )
        
        # Preprocess data
        X_train_processed = self.preprocessor.fit_transform(X_train, y_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        for model_name, model_config in models.items():
            try:
                # Train model
                trainer = SurvivalModelTrainer()
                model_type = model_config['type']
                
                if model_type == 'cox':
                    model = trainer.train_cox_model(X_train_processed, y_train, cv_tune=False)
                elif model_type == 'rsf':
                    model = trainer.train_rsf_model(X_train_processed, y_train, cv_tune=False)
                else:
                    continue  # Skip XGBoost for feature importance testing
                
                # Get baseline performance
                baseline_predictions = trainer.predict_risk_scores(model_type, X_test_processed)
                baseline_cindex = self.validator.compute_ipcw_cindex(
                    y_train, y_test, baseline_predictions
                )
                
                # Test each feature's importance
                feature_importance_pvalues = []
                feature_names = X_train_processed.columns.tolist()
                
                for feature_idx, feature_name in enumerate(feature_names):
                    # Permute this feature and measure performance drop
                    permuted_cindices = []
                    
                    for _ in range(min(100, self.n_permutations)):  # Fewer permutations for speed
                        # Create permuted test data
                        X_test_permuted = X_test_processed.copy()
                        X_test_permuted.iloc[:, feature_idx] = np.random.permutation(
                            X_test_permuted.iloc[:, feature_idx]
                        )
                        
                        # Get predictions with permuted feature
                        perm_predictions = trainer.predict_risk_scores(model_type, X_test_permuted)
                        perm_cindex = self.validator.compute_ipcw_cindex(
                            y_train, y_test, perm_predictions
                        )
                        permuted_cindices.append(perm_cindex)
                    
                    # Calculate importance as performance drop
                    importance_scores = [baseline_cindex - perm_c for perm_c in permuted_cindices]
                    
                    # Test if importance is significantly greater than 0
                    if len(importance_scores) > 0:
                        t_stat, p_value = stats.ttest_1samp(importance_scores, 0, alternative='greater')
                        feature_importance_pvalues.append({
                            'feature': feature_name,
                            'importance_mean': np.mean(importance_scores),
                            'importance_std': np.std(importance_scores),
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'significant': p_value < 0.05
                        })
                
                # Apply multiple testing correction (Benjamini-Hochberg)
                if feature_importance_pvalues:
                    from statsmodels.stats.multitest import multipletests
                    
                    p_values = [f['p_value'] for f in feature_importance_pvalues]
                    rejected, p_adjusted, _, _ = multipletests(p_values, method='fdr_bh')
                    
                    for i, feature_result in enumerate(feature_importance_pvalues):
                        feature_result['p_value_adjusted'] = p_adjusted[i]
                        feature_result['significant_adjusted'] = rejected[i]
                
                feature_tests[model_name] = {
                    'baseline_cindex': baseline_cindex,
                    'feature_importance_tests': feature_importance_pvalues,
                    'n_significant_features': sum(f['significant_adjusted'] 
                                                for f in feature_importance_pvalues),
                    'n_features_tested': len(feature_importance_pvalues)
                }
                
            except Exception as e:
                logger.warning(f"Feature importance testing failed for {model_name}: {e}")
                continue
        
        return feature_tests
    
    def generate_statistical_report(self) -> str:
        """
        Generate a comprehensive statistical report of the nested CV evaluation.
        
        Returns
        -------
        str
            Formatted statistical report
        """
        if not self.cv_results:
            return "No evaluation results available. Run nested_cv_evaluation first."
        
        report = []
        report.append("=" * 80)
        report.append("NESTED CROSS-VALIDATION STATISTICAL REPORT")
        report.append("=" * 80)
        
        # Model performance summary
        report.append("\n1. MODEL PERFORMANCE SUMMARY")
        report.append("-" * 40)
        
        aggregated = self.cv_results['aggregated_results']
        for model_name, results in aggregated.items():
            if 'mean_cindex' in results:
                report.append(f"\n{model_name.upper()}:")
                report.append(f"  Mean C-index: {results['mean_cindex']:.4f} ± {results['std_cindex']:.4f}")
                report.append(f"  Median C-index: {results['median_cindex']:.4f}")
                report.append(f"  Range: [{results['min_cindex']:.4f}, {results['max_cindex']:.4f}]")
                report.append(f"  Valid folds: {results['n_valid_folds']}")
        
        # Statistical comparisons
        if 'statistical_tests' in self.cv_results:
            report.append("\n\n2. STATISTICAL COMPARISONS")
            report.append("-" * 40)
            
            pairwise = self.cv_results['statistical_tests'].get('pairwise_comparisons', {})
            for comparison, results in pairwise.items():
                report.append(f"\n{comparison.replace('_', ' ').upper()}:")
                
                # Paired t-test
                t_test = results['paired_t_test']
                report.append(f"  Paired t-test: t = {t_test['statistic']:.4f}, "
                            f"p = {t_test['p_value']:.4f} {'*' if t_test['significant'] else ''}")
                
                # Wilcoxon test
                w_test = results['wilcoxon_test']
                report.append(f"  Wilcoxon test: W = {w_test['statistic']:.4f}, "
                            f"p = {w_test['p_value']:.4f} {'*' if w_test['significant'] else ''}")
                
                # Effect size
                effect = results['effect_size']
                report.append(f"  Effect size (Cohen's d): {effect['cohens_d']:.4f} ({effect['interpretation']})")
                
                # Confidence interval for difference
                diff_ci = results['difference_ci']
                report.append(f"  Mean difference: {results['mean_difference']:.4f}")
                report.append(f"  95% CI for difference: [{diff_ci['lower']:.4f}, {diff_ci['upper']:.4f}]")
        
        # Permutation tests
        if 'permutation_tests' in self.cv_results['statistical_tests']:
            report.append("\n\n3. PERMUTATION TESTS (vs. Random)")
            report.append("-" * 40)
            
            perm_tests = self.cv_results['statistical_tests']['permutation_tests']
            for model_name, results in perm_tests.items():
                report.append(f"\n{model_name.upper()}:")
                report.append(f"  Observed C-index: {results['observed_mean_cindex']:.4f}")
                report.append(f"  Null distribution: {results['null_distribution_mean']:.4f} ± "
                            f"{results['null_distribution_std']:.4f}")
                report.append(f"  p-value: {results['p_value']:.4f} {'*' if results['significant'] else ''}")
        
        # Feature importance tests
        if 'feature_importance_tests' in self.cv_results:
            report.append("\n\n4. FEATURE IMPORTANCE SIGNIFICANCE")
            report.append("-" * 40)
            
            feat_tests = self.cv_results['feature_importance_tests']
            for model_name, results in feat_tests.items():
                report.append(f"\n{model_name.upper()}:")
                report.append(f"  Baseline C-index: {results['baseline_cindex']:.4f}")
                report.append(f"  Significant features: {results['n_significant_features']}"
                            f"/{results['n_features_tested']}")
                
                # Show top significant features
                sig_features = [f for f in results['feature_importance_tests'] 
                              if f['significant_adjusted']]
                sig_features.sort(key=lambda x: x['p_value_adjusted'])
                
                if sig_features:
                    report.append("  Top significant features:")
                    for feat in sig_features[:5]:  # Show top 5
                        report.append(f"    {feat['feature']}: importance = {feat['importance_mean']:.4f}, "
                                    f"p = {feat['p_value_adjusted']:.4f}")
        
        report.append("\n\n" + "=" * 80)
        report.append("* indicates statistical significance (p < 0.05)")
        
        return "\n".join(report)