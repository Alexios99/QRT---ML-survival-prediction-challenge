# Statistical Significance Testing in Nested Cross-Validation

This document describes the statistical significance testing functionality implemented in the `NestedCVEvaluator` class for comparing survival models.

## Overview

The nested cross-validation framework includes comprehensive statistical testing to:

1. **Compare model performance** with proper statistical rigor
2. **Test feature importance significance** using permutation tests
3. **Provide confidence intervals** for performance metrics
4. **Control for multiple testing** using appropriate corrections

## Statistical Tests Implemented

### 1. Pairwise Model Comparisons

For each pair of models, the following tests are performed:

#### Paired t-test
- **Purpose**: Test if the difference in C-index between models is statistically significant
- **Assumptions**: Normality of differences (robust with n≥5 folds)
- **Output**: t-statistic, p-value, significance flag

#### Wilcoxon Signed-Rank Test
- **Purpose**: Non-parametric alternative to paired t-test
- **Assumptions**: None (distribution-free)
- **Output**: W-statistic, p-value, significance flag

#### Effect Size (Cohen's d)
- **Purpose**: Quantify the magnitude of difference between models
- **Calculation**: `d = mean_difference / std_difference`
- **Interpretation**:
  - |d| < 0.2: negligible
  - 0.2 ≤ |d| < 0.5: small
  - 0.5 ≤ |d| < 0.8: medium
  - |d| ≥ 0.8: large

#### Bootstrap Confidence Intervals
- **Purpose**: Provide uncertainty estimates for performance differences
- **Method**: Bootstrap resampling of CV fold results
- **Output**: 95% confidence interval for mean difference

### 2. Permutation Tests

#### Model vs. Random Performance
- **Purpose**: Test if model performance is significantly better than random
- **Method**: Permute predictions and compare to observed C-index
- **Null Hypothesis**: Model performs no better than random
- **Output**: p-value for rejecting null hypothesis

#### Feature Importance Significance
- **Purpose**: Test if individual features contribute significantly to model performance
- **Method**: Permute each feature and measure performance drop
- **Multiple Testing Correction**: Benjamini-Hochberg FDR control
- **Output**: Adjusted p-values for each feature

### 3. Bootstrap Confidence Intervals

#### Individual Model Performance
- **Purpose**: Provide uncertainty estimates for each model's performance
- **Method**: Bootstrap resampling of CV fold C-indices
- **Output**: 95% confidence interval for mean C-index

## Usage Example

```python
from src.evaluation.nested_cv import NestedCVEvaluator

# Initialize evaluator
evaluator = NestedCVEvaluator(
    outer_cv_folds=5,
    inner_cv_folds=3,
    n_bootstrap=1000,
    n_permutations=1000,
    random_state=42
)

# Define models to compare
models = {
    'cox': {'type': 'cox', 'params': {}},
    'rsf': {'type': 'rsf', 'params': {'n_estimators': 100}}
}

# Run evaluation with statistical testing
results = evaluator.nested_cv_evaluation(X, y, models)

# Access statistical test results
pairwise_tests = results['statistical_tests']['pairwise_comparisons']
permutation_tests = results['statistical_tests']['permutation_tests']
feature_tests = results['feature_importance_tests']

# Generate comprehensive report
report = evaluator.generate_statistical_report()
print(report)
```

## Interpreting Results

### Model Comparison Results

```python
# Example pairwise comparison result
{
    'cox_vs_rsf': {
        'paired_t_test': {
            'statistic': 2.45,
            'p_value': 0.032,
            'significant': True
        },
        'wilcoxon_test': {
            'statistic': 15.0,
            'p_value': 0.041,
            'significant': True
        },
        'effect_size': {
            'cohens_d': 0.65,
            'interpretation': 'medium'
        },
        'difference_ci': {
            'lower': 0.005,
            'upper': 0.045,
            'mean': 0.025
        }
    }
}
```

**Interpretation**: RSF significantly outperforms Cox PH (p=0.032) with a medium effect size (d=0.65). The 95% CI for the difference is [0.005, 0.045], indicating RSF has 0.5-4.5 percentage points higher C-index.

### Permutation Test Results

```python
# Example permutation test result
{
    'cox': {
        'observed_mean_cindex': 0.68,
        'null_distribution_mean': 0.50,
        'null_distribution_std': 0.03,
        'p_value': 0.001,
        'significant': True
    }
}
```

**Interpretation**: Cox model significantly outperforms random predictions (p=0.001) with observed C-index of 0.68 vs. expected random performance of 0.50.

### Feature Importance Results

```python
# Example feature importance test
{
    'cox': {
        'baseline_cindex': 0.68,
        'n_significant_features': 3,
        'n_features_tested': 10,
        'feature_importance_tests': [
            {
                'feature': 'age',
                'importance_mean': 0.05,
                'p_value_adjusted': 0.01,
                'significant_adjusted': True
            }
        ]
    }
}
```

**Interpretation**: Age is a statistically significant feature (adjusted p=0.01) with mean importance of 0.05 (5 percentage point drop in C-index when permuted).

## Statistical Considerations

### Multiple Testing Correction
- **Problem**: Testing multiple features increases Type I error rate
- **Solution**: Benjamini-Hochberg FDR control at α=0.05
- **Result**: Controls expected proportion of false discoveries

### Sample Size Effects
- **Small samples** (n<30): Bootstrap CIs may be wide, use non-parametric tests
- **Large samples** (n>100): Parametric tests are robust, CIs are narrow
- **Very large samples**: Even small differences may be statistically significant

### Effect Size Interpretation
- **Statistical significance** ≠ **practical significance**
- Always report effect sizes alongside p-values
- Consider clinical relevance of observed differences

### Cross-Validation Considerations
- **Dependent samples**: CV folds are not independent
- **Conservative approach**: Use paired tests that account for dependence
- **Interpretation**: Results generalize to similar datasets and CV procedures

## Best Practices

1. **Always report confidence intervals** alongside point estimates
2. **Use both parametric and non-parametric tests** for robustness
3. **Correct for multiple testing** when testing many features/models
4. **Consider effect sizes** not just p-values
5. **Validate assumptions** of statistical tests when possible
6. **Use adequate sample sizes** (≥5 CV folds, ≥100 bootstrap samples)

## Limitations

1. **CV fold dependence**: Folds share training data, violating independence
2. **Multiple testing burden**: Many comparisons reduce power
3. **Bootstrap assumptions**: Assumes CV folds represent population sampling
4. **Computational cost**: Permutation tests can be expensive
5. **Model selection bias**: Nested CV helps but doesn't eliminate all bias

## References

1. Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms.
2. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets.
3. Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms.
4. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing.