# Milestone 2: Distribution Modelling & Shape Analysis

## Overview
This project deepens statistical intuition by analyzing distribution shapes, fitting theoretical models to real user behaviour data, and empirically demonstrating the Central Limit Theorem. The analysis transforms historical user engagement data into actionable insights for product decisions and experiment design.

## What This Project Does

### 1. Moments & Shape Analysis
Analyzes the statistical characteristics of user session duration:
- **Mean & Variance**: First and second central moments to understand central tendency and spread
- **Skewness**: Third standardized moment revealing right-skew in user behaviour (most users have short sessions, power users stay longer)
- **Excess Kurtosis**: Fourth standardized moment identifying heavy tails and extreme outliers
- **Business Interpretation**: Translates statistical findings into actionable product recommendations

### 2. Distribution Fitting
Tests whether theoretical distributions fit real user behaviour:
- **Poisson Distribution**: Fitted to score_views data using Maximum Likelihood Estimation (MLE)
- **Normal Distribution**: Fitted to session_minutes data using MLE
- **Kolmogorov-Smirnov Tests**: Goodness-of-fit validation (p < 0.05 indicates poor fit)
- **Recommendations**: Guides selection of appropriate distributions for simulation models

### 3. Central Limit Theorem (CLT) Simulation
Empirically demonstrates that sampling distributions become Normal even when population data is skewed:
- **Simulation**: 10,000 samples for each sample size (n ∈ {10, 30, 100})
- **Convergence Analysis**: Tracking how sampling distribution skewness decreases with larger n
- **Standard Error Validation**: Comparing empirical SE to theoretical SE (σ/√n) with ≤10% tolerance
- **Minimum Sample Size**: Determines minimum n for |skewness| < 0.5 (approximate Normality)

## Dataset
`data/finflow_users.csv` contains 1,000 user records with:
- `user_id`: Unique user identifier
- `session_minutes`: Duration of user session (right-skewed distribution)
- `score_views`: Count of score views (discrete count data)

## Running the Analysis

```bash
python milestone_02.py
```

The script executes from the repository root and produces:
1. **Session Duration Moments** table with statistical metrics and business interpretation
2. **Distribution Fitting Results** showing KS test statistics and p-values
3. **CLT Convergence Results** demonstrating sampling distribution convergence to Normality
4. **Business Recommendations** for sample sizes in A/B testing

## Key Findings (Sample Output)

### Shape Analysis
- Session duration is **right-skewed (1.87)** with **heavy tails (5.25 excess kurtosis)**
- Reveals two user segments: casual users (brief sessions) and power users (extended engagement)

### Distribution Fit
- Both Poisson and Normal distributions show poor fit (p < 0.05)
- Recommendation: Use empirical bootstrap resampling to preserve true data characteristics

### CLT Results
- Minimum sample size for approximate Normality: **n = 30**
- At n=30, sampling distribution skewness drops below 0.5, enabling valid statistical inference
- **Business implication**: A/B tests require minimum 30 users per group for reliable results

## Validation
- ✅ All assertions pass (positive parameters, SE accuracy within 10%, proper simulation)
- ✅ Moments computed with correct bias corrections (bias=False)
- ✅ 10,000 simulation replications ensure stable sampling distributions

## Requirements
- Python 3.7+
- pandas
- numpy
- scipy
- matplotlib

## Author
Statistical analysis of user behaviour distributions for product decision-making.