"""
Model validation and reporting module for AML survival prediction.

This module provides comprehensive reporting capabilities including performance
metrics, calibration assessment, feature importance analysis, and visualization
generation for final model validation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from pathlib import Path
import json
from datetime import datetime
import warnings

from sklearn.metrics import roc_auc_score, roc_curve
from sksurv.metrics import concordance_index_ipcw, integrated_brier_score, brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
import matplotlib.patches as mpatches

from src.evaluation.survival_validator import SurvivalValidator

logger = logging.getLogger(__name__)


class ModelReporter:
    """
    Comprehensive model validation and reporting for survival models.
    
    Generates performance reports, calibration plots, survival curves,
    and feature importance visualizations for final model validation.
    """
    
    def __init__(self, 
                 output_dir: str,
                 tau: float = 7.0,
                 figsize: Tuple[int, int] = (12, 8),
                 dpi: int = 300):
        """
        Initialize the model reporter.
        
        Args:
            output_dir: Directory to save reports and plots
            tau: Time horizon for evaluation (years)
            figsize: Default figure size for plots
            dpi: Resolution for saved figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.tau = tau
        self.figsize = figsize
        self.dpi = dpi
        
        # Initialize validator
        self.validator = SurvivalValidator(tau=tau)
        
        # Set plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Store results
        self.performance_results = {}
        self.calibration_results = {}
        self.feature_importance = {}
    
    def generate_comprehensive_report(self,
                                    models: Dict[str, Any],
                                    X_test: np.ndarray,
                                    y_test: np.ndarray,
                                    X_train: Optional[np.ndarray] = None,
                                    y_train: Optional[np.ndarray] = None,
                                    feature_names: Optional[List[str]] = None,
                                    cv_results: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate comprehensive model validation report.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test survival data (structured array)
            X_train: Training features (optional, for calibration)
            y_train: Training survival data (optional, for calibration)
            feature_names: Names of features
            cv_results: Cross-validation results
            
        Returns:
            Dictionary containing all report results
        """
        logger.info("Generating comprehensive model validation report...")
        
        report_results = {
            'generation_time': datetime.now().isoformat(),
            'evaluation_horizon': self.tau,
            'n_test_samples': len(X_test),
            'n_features': X_test.shape[1] if X_test.ndim > 1 else 1
        }
        
        # 1. Performance evaluation
        logger.info("Evaluating model performance...")
        performance_results = self._evaluate_model_performance(models, X_test, y_test)
        report_results['performance'] = performance_results
        
        # 2. Calibration assessment
        logger.info("Assessing model calibration...")
        calibration_results = self._assess_calibration(models, X_test, y_test, X_train, y_train)
        report_results['calibration'] = calibration_results
        
        # 3. Feature importance analysis
        if feature_names is not None:
            logger.info("Analyzing feature importance...")
            importance_results = self._analyze_feature_importance(models, feature_names)
            report_results['feature_importance'] = importance_results
        
        # 4. Survival curve analysis
        logger.info("Generating survival curve analysis...")
        survival_results = self._analyze_survival_curves(models, X_test, y_test)
        report_results['survival_analysis'] = survival_results
        
        # 5. Cross-validation summary
        if cv_results is not None:
            logger.info("Summarizing cross-validation results...")
            cv_summary = self._summarize_cv_results(cv_results)
            report_results['cross_validation'] = cv_summary
        
        # 6. Generate visualizations
        logger.info("Creating visualizations...")
        self._create_all_visualizations(models, X_test, y_test, feature_names, cv_results)
        
        # 7. Save comprehensive report
        report_path = self.output_dir / "comprehensive_model_report.json"
        with open(report_path, 'w') as f:
            json.dump(report_results, f, indent=2, default=str)
        
        # 8. Generate summary report
        summary_path = self.output_dir / "model_validation_summary.txt"
        self._generate_text_summary(report_results, summary_path)
        
        logger.info(f"Comprehensive report saved to: {report_path}")
        logger.info(f"Summary report saved to: {summary_path}")
        
        return report_results
    
    def _evaluate_model_performance(self, 
                                  models: Dict[str, Any], 
                                  X_test: np.ndarray, 
                                  y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate performance metrics for all models."""
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"Evaluating {model_name} model...")
            
            try:
                # Get risk scores
                if hasattr(model, 'predict_risk_scores'):
                    risk_scores = model.predict_risk_scores(X_test)
                elif hasattr(model, 'predict'):
                    risk_scores = model.predict(X_test)
                else:
                    logger.warning(f"Cannot get predictions from {model_name} model")
                    continue
                
                # Calculate C-index
                try:
                    c_index = self.validator.compute_ipcw_cindex(y_test, risk_scores, self.tau)
                except Exception as e:
                    logger.warning(f"Could not compute C-index for {model_name}: {e}")
                    c_index = None
                
                # Calculate Brier score
                try:
                    if hasattr(model, 'predict_survival_function'):
                        surv_funcs = model.predict_survival_function(X_test)
                        # Extract survival probabilities at tau
                        surv_probs = np.array([fn(self.tau) for fn in surv_funcs])
                        brier = brier_score(y_test, y_test, surv_probs, self.tau)[1]
                    else:
                        brier = None
                except Exception as e:
                    logger.warning(f"Could not compute Brier score for {model_name}: {e}")
                    brier = None
                
                results[model_name] = {
                    'c_index': c_index,
                    'brier_score': brier,
                    'risk_score_stats': {
                        'mean': float(np.mean(risk_scores)),
                        'std': float(np.std(risk_scores)),
                        'min': float(np.min(risk_scores)),
                        'max': float(np.max(risk_scores)),
                        'median': float(np.median(risk_scores))
                    }
                }
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def _assess_calibration(self, 
                          models: Dict[str, Any], 
                          X_test: np.ndarray, 
                          y_test: np.ndarray,
                          X_train: Optional[np.ndarray] = None,
                          y_train: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Assess model calibration at the evaluation time horizon."""
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"Assessing calibration for {model_name}...")
            
            try:
                # Use training data if available for better calibration assessment
                X_cal = X_train if X_train is not None else X_test
                y_cal = y_train if y_train is not None else y_test
                
                calibration_result = self.validator.calibration_plot(
                    model, X_cal, y_cal, time_point=self.tau
                )
                
                results[model_name] = calibration_result
                
            except Exception as e:
                logger.error(f"Error assessing calibration for {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def _analyze_feature_importance(self, 
                                  models: Dict[str, Any], 
                                  feature_names: List[str]) -> Dict[str, Any]:
        """Analyze feature importance for models that support it."""
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"Analyzing feature importance for {model_name}...")
            
            try:
                importance_scores = None
                
                # Extract feature importance based on model type
                if hasattr(model, 'feature_importances_'):
                    importance_scores = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    importance_scores = np.abs(model.coef_)
                elif model_name == 'ensemble' and hasattr(model, 'models_'):
                    # For ensemble, average importance across models
                    importances = []
                    for sub_model in model.models_:
                        if hasattr(sub_model, 'feature_importances_'):
                            importances.append(sub_model.feature_importances_)
                        elif hasattr(sub_model, 'coef_'):
                            importances.append(np.abs(sub_model.coef_))
                    
                    if importances:
                        importance_scores = np.mean(importances, axis=0)
                
                if importance_scores is not None:
                    # Create feature importance dataframe
                    importance_df = pd.DataFrame({
                        'feature': feature_names,
                        'importance': importance_scores
                    }).sort_values('importance', ascending=False)
                    
                    results[model_name] = {
                        'top_10_features': importance_df.head(10).to_dict('records'),
                        'all_features': importance_df.to_dict('records'),
                        'importance_stats': {
                            'mean': float(np.mean(importance_scores)),
                            'std': float(np.std(importance_scores)),
                            'max': float(np.max(importance_scores)),
                            'min': float(np.min(importance_scores))
                        }
                    }
                else:
                    results[model_name] = {'message': 'Feature importance not available'}
                    
            except Exception as e:
                logger.error(f"Error analyzing feature importance for {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def _analyze_survival_curves(self, 
                               models: Dict[str, Any], 
                               X_test: np.ndarray, 
                               y_test: np.ndarray) -> Dict[str, Any]:
        """Analyze survival curves and risk stratification."""
        results = {}
        
        # Extract survival times and events
        times = y_test['OS_YEARS']
        events = y_test['OS_STATUS']
        
        # Overall survival statistics
        results['overall_survival'] = {
            'median_followup': float(np.median(times)),
            'max_followup': float(np.max(times)),
            'event_rate': float(np.mean(events)),
            'n_events': int(np.sum(events)),
            'n_censored': int(np.sum(~events))
        }
        
        # Risk stratification analysis for each model
        for model_name, model in models.items():
            logger.info(f"Analyzing survival curves for {model_name}...")
            
            try:
                # Get risk scores
                if hasattr(model, 'predict_risk_scores'):
                    risk_scores = model.predict_risk_scores(X_test)
                elif hasattr(model, 'predict'):
                    risk_scores = model.predict(X_test)
                else:
                    continue
                
                # Stratify into risk groups
                risk_tertiles = np.percentile(risk_scores, [33.33, 66.67])
                risk_groups = np.digitize(risk_scores, risk_tertiles)
                
                # Calculate survival statistics by risk group
                group_stats = {}
                for group in [0, 1, 2]:
                    mask = risk_groups == group
                    if np.sum(mask) > 0:
                        group_times = times[mask]
                        group_events = events[mask]
                        
                        group_stats[f'risk_group_{group}'] = {
                            'n_patients': int(np.sum(mask)),
                            'event_rate': float(np.mean(group_events)),
                            'median_time': float(np.median(group_times)),
                            'mean_risk_score': float(np.mean(risk_scores[mask]))
                        }
                
                results[model_name] = {
                    'risk_stratification': group_stats,
                    'risk_score_range': {
                        'min': float(np.min(risk_scores)),
                        'max': float(np.max(risk_scores)),
                        'tertiles': [float(x) for x in risk_tertiles]
                    }
                }
                
            except Exception as e:
                logger.error(f"Error analyzing survival curves for {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def _summarize_cv_results(self, cv_results: Dict) -> Dict[str, Any]:
        """Summarize cross-validation results."""
        summary = {}
        
        for model_name, results in cv_results.items():
            if isinstance(results, dict) and 'cv_scores' in results:
                scores = results['cv_scores']
                summary[model_name] = {
                    'mean_cv_score': float(np.mean(scores)),
                    'std_cv_score': float(np.std(scores)),
                    'min_cv_score': float(np.min(scores)),
                    'max_cv_score': float(np.max(scores)),
                    'cv_scores': [float(x) for x in scores],
                    'n_folds': len(scores)
                }
                
                # Add confidence interval if available
                if 'confidence_interval' in results:
                    summary[model_name]['confidence_interval'] = results['confidence_interval']
        
        return summary
    
    def _create_all_visualizations(self,
                                 models: Dict[str, Any],
                                 X_test: np.ndarray,
                                 y_test: np.ndarray,
                                 feature_names: Optional[List[str]] = None,
                                 cv_results: Optional[Dict] = None) -> None:
        """Create all visualization plots."""
        
        # 1. Performance comparison plot
        self._plot_performance_comparison(models, X_test, y_test)
        
        # 2. Calibration plots
        self._plot_calibration_curves(models, X_test, y_test)
        
        # 3. Survival curves by risk groups
        self._plot_survival_curves_by_risk(models, X_test, y_test)
        
        # 4. Feature importance plots
        if feature_names is not None:
            self._plot_feature_importance(models, feature_names)
        
        # 5. Cross-validation results
        if cv_results is not None:
            self._plot_cv_results(cv_results)
        
        # 6. Risk score distributions
        self._plot_risk_score_distributions(models, X_test)
    
    def _plot_performance_comparison(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Plot performance comparison across models."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        model_names = []
        c_indices = []
        brier_scores = []
        
        for model_name, model in models.items():
            try:
                # Get predictions
                if hasattr(model, 'predict_risk_scores'):
                    risk_scores = model.predict_risk_scores(X_test)
                elif hasattr(model, 'predict'):
                    risk_scores = model.predict(X_test)
                else:
                    continue
                
                # Calculate metrics
                c_index = self.validator.compute_ipcw_cindex(y_test, risk_scores, self.tau)
                
                model_names.append(model_name)
                c_indices.append(c_index)
                
                # Try to calculate Brier score
                try:
                    if hasattr(model, 'predict_survival_function'):
                        surv_funcs = model.predict_survival_function(X_test)
                        surv_probs = np.array([fn(self.tau) for fn in surv_funcs])
                        brier = brier_score(y_test, y_test, surv_probs, self.tau)[1]
                        brier_scores.append(brier)
                    else:
                        brier_scores.append(None)
                except:
                    brier_scores.append(None)
                    
            except Exception as e:
                logger.warning(f"Could not evaluate {model_name}: {e}")
        
        # Plot C-index comparison
        bars1 = ax1.bar(model_names, c_indices, alpha=0.7)
        ax1.set_ylabel('C-index')
        ax1.set_title(f'Model Performance Comparison (C-index at {self.tau} years)')
        ax1.set_ylim(0.5, 1.0)
        ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random')
        
        # Add value labels on bars
        for bar, c_idx in zip(bars1, c_indices):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{c_idx:.3f}', ha='center', va='bottom')
        
        # Plot Brier scores if available
        valid_brier = [b for b in brier_scores if b is not None]
        valid_names = [n for n, b in zip(model_names, brier_scores) if b is not None]
        
        if valid_brier:
            bars2 = ax2.bar(valid_names, valid_brier, alpha=0.7, color='orange')
            ax2.set_ylabel('Brier Score')
            ax2.set_title(f'Model Calibration (Brier Score at {self.tau} years)')
            
            # Add value labels
            for bar, brier in zip(bars2, valid_brier):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{brier:.3f}', ha='center', va='bottom')
        else:
            ax2.text(0.5, 0.5, 'Brier scores not available', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Brier Score Comparison')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_comparison.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _plot_calibration_curves(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Plot calibration curves for models."""
        n_models = len(models)
        fig, axes = plt.subplots(1, min(n_models, 4), figsize=(4*min(n_models, 4), 5))
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, model) in enumerate(models.items()):
            if idx >= 4:  # Limit to 4 plots
                break
                
            ax = axes[idx] if n_models > 1 else axes[0]
            
            try:
                calibration_result = self.validator.calibration_plot(
                    model, X_test, y_test, time_point=self.tau
                )
                
                if 'predicted_probs' in calibration_result and 'observed_probs' in calibration_result:
                    pred_probs = calibration_result['predicted_probs']
                    obs_probs = calibration_result['observed_probs']
                    
                    ax.plot(pred_probs, obs_probs, 'o-', label=f'{model_name}')
                    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
                    ax.set_xlabel('Predicted Survival Probability')
                    ax.set_ylabel('Observed Survival Probability')
                    ax.set_title(f'{model_name} Calibration')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, 'Calibration data\nnot available', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{model_name} Calibration')
                    
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{model_name} Calibration')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'calibration_curves.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _plot_survival_curves_by_risk(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Plot Kaplan-Meier curves stratified by risk groups."""
        times = y_test['OS_YEARS']
        events = y_test['OS_STATUS']
        
        n_models = len(models)
        fig, axes = plt.subplots(1, min(n_models, 4), figsize=(5*min(n_models, 4), 5))
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, model) in enumerate(models.items()):
            if idx >= 4:  # Limit to 4 plots
                break
                
            ax = axes[idx] if n_models > 1 else axes[0]
            
            try:
                # Get risk scores
                if hasattr(model, 'predict_risk_scores'):
                    risk_scores = model.predict_risk_scores(X_test)
                elif hasattr(model, 'predict'):
                    risk_scores = model.predict(X_test)
                else:
                    continue
                
                # Stratify into tertiles
                risk_tertiles = np.percentile(risk_scores, [33.33, 66.67])
                risk_groups = np.digitize(risk_scores, risk_tertiles)
                
                # Plot KM curves for each risk group
                colors = ['green', 'orange', 'red']
                labels = ['Low Risk', 'Intermediate Risk', 'High Risk']
                
                for group in [0, 1, 2]:
                    mask = risk_groups == group
                    if np.sum(mask) > 5:  # Only plot if enough samples
                        group_times = times[mask]
                        group_events = events[mask]
                        
                        # Fit Kaplan-Meier
                        kmf = KaplanMeierFitter()
                        kmf.fit(group_times, group_events, label=labels[group])
                        kmf.plot_survival_function(ax=ax, color=colors[group])
                
                ax.set_xlabel('Time (years)')
                ax.set_ylabel('Survival Probability')
                ax.set_title(f'{model_name} - Risk Stratification')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{model_name} - Risk Stratification')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'survival_curves_by_risk.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_importance(self, models: Dict[str, Any], feature_names: List[str]) -> None:
        """Plot feature importance for models that support it."""
        importance_data = {}
        
        for model_name, model in models.items():
            try:
                importance_scores = None
                
                if hasattr(model, 'feature_importances_'):
                    importance_scores = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    importance_scores = np.abs(model.coef_)
                
                if importance_scores is not None:
                    importance_data[model_name] = importance_scores
                    
            except Exception as e:
                logger.warning(f"Could not extract feature importance for {model_name}: {e}")
        
        if not importance_data:
            logger.warning("No feature importance data available for plotting")
            return
        
        # Create subplot for each model
        n_models = len(importance_data)
        fig, axes = plt.subplots(n_models, 1, figsize=(12, 4*n_models))
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, importance_scores) in enumerate(importance_data.items()):
            ax = axes[idx]
            
            # Get top 15 features
            top_indices = np.argsort(importance_scores)[-15:]
            top_scores = importance_scores[top_indices]
            top_names = [feature_names[i] for i in top_indices]
            
            # Create horizontal bar plot
            bars = ax.barh(range(len(top_scores)), top_scores)
            ax.set_yticks(range(len(top_scores)))
            ax.set_yticklabels(top_names)
            ax.set_xlabel('Feature Importance')
            ax.set_title(f'{model_name} - Top 15 Features')
            
            # Add value labels
            for i, (bar, score) in enumerate(zip(bars, top_scores)):
                width = bar.get_width()
                ax.text(width + 0.01*max(top_scores), bar.get_y() + bar.get_height()/2,
                       f'{score:.3f}', ha='left', va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _plot_cv_results(self, cv_results: Dict) -> None:
        """Plot cross-validation results."""
        model_names = []
        cv_scores_list = []
        
        for model_name, results in cv_results.items():
            if isinstance(results, dict) and 'cv_scores' in results:
                model_names.append(model_name)
                cv_scores_list.append(results['cv_scores'])
        
        if not cv_scores_list:
            logger.warning("No CV results available for plotting")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Box plot of CV scores
        ax1.boxplot(cv_scores_list, labels=model_names)
        ax1.set_ylabel('C-index')
        ax1.set_title('Cross-Validation Performance Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Mean CV scores with error bars
        means = [np.mean(scores) for scores in cv_scores_list]
        stds = [np.std(scores) for scores in cv_scores_list]
        
        bars = ax2.bar(model_names, means, yerr=stds, capsize=5, alpha=0.7)
        ax2.set_ylabel('C-index')
        ax2.set_title('Mean Cross-Validation Performance')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                    f'{mean:.3f}±{std:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'cv_results.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _plot_risk_score_distributions(self, models: Dict[str, Any], X_test: np.ndarray) -> None:
        """Plot risk score distributions for all models."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, (model_name, model) in enumerate(models.items()):
            if idx >= 4:  # Limit to 4 plots
                break
                
            ax = axes[idx]
            
            try:
                # Get risk scores
                if hasattr(model, 'predict_risk_scores'):
                    risk_scores = model.predict_risk_scores(X_test)
                elif hasattr(model, 'predict'):
                    risk_scores = model.predict(X_test)
                else:
                    continue
                
                # Plot histogram
                ax.hist(risk_scores, bins=30, alpha=0.7, edgecolor='black')
                ax.set_xlabel('Risk Score')
                ax.set_ylabel('Frequency')
                ax.set_title(f'{model_name} - Risk Score Distribution')
                ax.grid(True, alpha=0.3)
                
                # Add statistics
                mean_score = np.mean(risk_scores)
                std_score = np.std(risk_scores)
                ax.axvline(mean_score, color='red', linestyle='--', 
                          label=f'Mean: {mean_score:.3f}')
                ax.legend()
                
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:50]}...', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{model_name} - Risk Scores')
        
        # Hide unused subplots
        for idx in range(len(models), 4):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'risk_score_distributions.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
    
    def _generate_text_summary(self, report_results: Dict[str, Any], output_path: Path) -> None:
        """Generate human-readable text summary of results."""
        lines = []
        lines.append("=" * 80)
        lines.append("AML SURVIVAL PREDICTION - MODEL VALIDATION SUMMARY")
        lines.append("=" * 80)
        lines.append(f"Report Generated: {report_results['generation_time']}")
        lines.append(f"Evaluation Horizon: {report_results['evaluation_horizon']} years")
        lines.append(f"Test Set Size: {report_results['n_test_samples']} patients")
        lines.append(f"Number of Features: {report_results['n_features']}")
        lines.append("")
        
        # Performance Summary
        lines.append("PERFORMANCE SUMMARY")
        lines.append("-" * 40)
        if 'performance' in report_results:
            for model_name, perf in report_results['performance'].items():
                if 'c_index' in perf and perf['c_index'] is not None:
                    lines.append(f"{model_name:15s}: C-index = {perf['c_index']:.4f}")
                    if 'brier_score' in perf and perf['brier_score'] is not None:
                        lines.append(f"{'':<15s}  Brier Score = {perf['brier_score']:.4f}")
        lines.append("")
        
        # Cross-Validation Summary
        if 'cross_validation' in report_results:
            lines.append("CROSS-VALIDATION SUMMARY")
            lines.append("-" * 40)
            for model_name, cv_data in report_results['cross_validation'].items():
                mean_cv = cv_data['mean_cv_score']
                std_cv = cv_data['std_cv_score']
                lines.append(f"{model_name:15s}: {mean_cv:.4f} ± {std_cv:.4f}")
            lines.append("")
        
        # Feature Importance Summary
        if 'feature_importance' in report_results:
            lines.append("TOP FEATURES SUMMARY")
            lines.append("-" * 40)
            for model_name, feat_data in report_results['feature_importance'].items():
                if 'top_10_features' in feat_data:
                    lines.append(f"{model_name} - Top 5 Features:")
                    for i, feat in enumerate(feat_data['top_10_features'][:5]):
                        lines.append(f"  {i+1}. {feat['feature']}: {feat['importance']:.4f}")
                    lines.append("")
        
        # Survival Analysis Summary
        if 'survival_analysis' in report_results:
            lines.append("SURVIVAL ANALYSIS SUMMARY")
            lines.append("-" * 40)
            overall = report_results['survival_analysis']['overall_survival']
            lines.append(f"Overall Event Rate: {overall['event_rate']:.1%}")
            lines.append(f"Median Follow-up: {overall['median_followup']:.1f} years")
            lines.append(f"Events/Censored: {overall['n_events']}/{overall['n_censored']}")
            lines.append("")
        
        lines.append("=" * 80)
        lines.append("END OF REPORT")
        lines.append("=" * 80)
        
        # Save to file
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))