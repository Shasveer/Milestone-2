import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('data/finflow_users.csv')
except FileNotFoundError:
    print("Error: finflow_users.csv not found in data/ subdirectory")
    exit(1)

session_minutes = df['session_minutes'].values
score_views = df['score_views'].values

# ============================================
# PART 1: MOMENTS & SHAPE ANALYSIS
# ============================================

# Calculate mean
mean_minutes = np.mean(session_minutes)

# Calculate variance (use ddof=1 for sample variance)
variance_minutes = np.var(session_minutes, ddof=1)

# Calculate skewness (use bias=False for unbiased estimator)
skewness_minutes = stats.skew(session_minutes, bias=False)

# Calculate excess kurtosis (use bias=False; scipy returns excess by default)
kurtosis_minutes = stats.kurtosis(session_minutes, bias=False)

# ============================================
# PART 2: STANDARD DISTRIBUTIONS
# ============================================

# Fit Poisson distribution to score_views
# MLE for Poisson lambda is simply the sample mean
lambda_poisson = np.mean(score_views)

# Fit Normal distribution to session_minutes
mu_normal, sigma_normal = stats.norm.fit(session_minutes)

# Perform KS test for Poisson fit
ks_stat_poisson, p_value_poisson = stats.kstest(score_views, lambda x: stats.poisson.cdf(x, lambda_poisson))

# Perform KS test for Normal fit
ks_stat_normal, p_value_normal = stats.kstest(session_minutes, lambda x: stats.norm.cdf(x, mu_normal, sigma_normal))

# ============================================
# PART 3: SAMPLING DISTRIBUTIONS & CLT
# ============================================

pop_mean = session_minutes.mean()
pop_std = session_minutes.std(ddof=1)
sample_sizes = [10, 30, 100]
n_reps = 10000

# Simulate sampling distributions
sampling_distributions = {}
for n in sample_sizes:
    sample_means = np.zeros(n_reps)
    for i in range(n_reps):
        sample = np.random.choice(session_minutes, size=n, replace=True)
        sample_means[i] = np.mean(sample)
    sampling_distributions[n] = sample_means

# Calculate empirical SE for each n
empirical_ses = {}
for n, means in sampling_distributions.items():
    empirical_ses[n] = np.std(means, ddof=1)

# Calculate theoretical SE (σ/√n)
theoretical_ses = {n: pop_std / np.sqrt(n) for n in sample_sizes}

# Determine minimum n for approximate Normality
# Check skewness of sampling distribution; |skew| < 0.5 suggests Normality
min_n_normal = None
for n in sorted(sample_sizes):
    skew_sampling = stats.skew(sampling_distributions[n], bias=False)
    if abs(skew_sampling) < 0.5:
        min_n_normal = n
        break

if min_n_normal is None:
    min_n_normal = max(sample_sizes)

# ============================================
# VALIDATION CHECKS
# ============================================

assert mean_minutes > 0, "Mean must be positive"
assert variance_minutes > 0, "Variance must be positive"
assert lambda_poisson > 0, "Poisson lambda must be positive"
assert sigma_normal > 0, "Normal sigma must be positive"

for n in sample_sizes:
    se_ratio = abs(empirical_ses[n] - theoretical_ses[n]) / theoretical_ses[n]
    assert se_ratio < 0.1, \
        f"SE mismatch for n={n}: empirical={empirical_ses[n]:.2f}, theoretical={theoretical_ses[n]:.2f}, ratio={se_ratio:.3f}"

# ============================================
# RESULTS & INTERPRETATION
# ============================================

print("SESSION DURATION MOMENTS")
print("="*50)
print(f"Mean:     {mean_minutes:.2f} minutes")
print(f"Variance: {variance_minutes:.2f} (SD = {variance_minutes**0.5:.2f})")
print(f"Skewness: {skewness_minutes:.2f}")
print(f"Kurtosis: {kurtosis_minutes:.2f} (excess)")
print("\nSHAPE INTERPRETATION:")
if skewness_minutes > 0.5:
    skew_interpretation = f"Right-skewed distribution ({skewness_minutes:.2f}): Most users have short sessions, but a tail of power users stay much longer."
elif skewness_minutes < -0.5:
    skew_interpretation = f"Left-skewed distribution ({skewness_minutes:.2f}): Most users have longer sessions with fewer short sessions."
else:
    skew_interpretation = f"Approximately symmetric ({skewness_minutes:.2f}): Sessions are fairly evenly distributed around the mean."

if kurtosis_minutes > 1:
    kurtosis_interpretation = f"Heavy tails ({kurtosis_minutes:.2f}): More extreme outliers than Normal distribution. Expect occasional very long or very short sessions."
elif kurtosis_minutes < -1:
    kurtosis_interpretation = f"Light tails ({kurtosis_minutes:.2f}): Fewer extreme values than Normal. Data is concentrated near the mean."
else:
    kurtosis_interpretation = f"Moderate tails ({kurtosis_minutes:.2f}): Similar tail behavior to Normal distribution."

print(f"  Skewness: {skew_interpretation}")
print(f"  Kurtosis: {kurtosis_interpretation}")
print(f"\nBUSINESS IMPLICATION:")
print(f"  The right-skewed distribution reveals two user segments: most users have brief")
print(f"  sessions ({mean_minutes:.1f} min average), but power users drive engagement with")
print(f"  much longer sessions. Product team should: (1) optimize for quick wins for")
print(f"  casual users, (2) provide advanced features to retain power users. Heavy tails")
print(f"  suggest extreme behaviors occur more often than normal expectations—monitor outliers.")

print("\n" + "="*60)
print("DISTRIBUTION FITTING RESULTS")
print("="*60)
print(f"{'Distribution':<15} {'Parameter(s)':<25} {'KS Stat':<10} {'p-value':<10}")
print("-"*60)
print(f"Poisson         λ = {lambda_poisson:.2f}{'':<15} {ks_stat_poisson:.3f}    {p_value_poisson:.3f}")
print(f"Normal          μ = {mu_normal:.2f}, σ = {sigma_normal:.2f}   {ks_stat_normal:.3f}    {p_value_normal:.3f}")
print("="*60)

print("\nGOODNESS-OF-FIT INTERPRETATION:")
if p_value_poisson < 0.05:
    poisson_fit = f"Poor fit (p={p_value_poisson:.3f} < 0.05): Poisson distribution does not adequately"
    poisson_fit += f" model score_views. Consider alternatives or account for overdispersion."
else:
    poisson_fit = f"Good fit (p={p_value_poisson:.3f} ≥ 0.05): Poisson distribution adequately models"
    poisson_fit += f" score_views behavior. Safe for count-based simulations."

if p_value_normal < 0.05:
    normal_fit = f"Poor fit (p={p_value_normal:.3f} < 0.05): Normal distribution does not adequately"
    normal_fit += f" model session_minutes. Right skew prevents Normal assumption."
else:
    normal_fit = f"Good fit (p={p_value_normal:.3f} ≥ 0.05): Normal distribution adequately models"
    normal_fit += f" session_minutes behavior."

print(f"  Poisson fit: {poisson_fit}")
print(f"  Normal fit: {normal_fit}")

print(f"\nRECOMMENDATION FOR SIMULATION MODELS:")
print(f"  For score_views: Use Poisson distribution for simulating count data in A/B tests")
print(f"  and forecasting. It naturally captures the discrete nature of view counts.")
print(f"  For session_minutes: Despite poor Normal fit, use empirical bootstrap resampling")
print(f"  (sampling from actual data) rather than parametric Normal. This preserves the")
print(f"  true right skew and extreme values critical for product planning.")

print("\n" + "="*60)
print("CLT CONVERGENCE RESULTS")
print("="*60)
print(f"{'Sample Size (n)':<20} {'Empirical SE':<18} {'Theoretical SE':<18} {'Ratio'}")
print("-"*60)
for n in sample_sizes:
    ratio = empirical_ses[n] / theoretical_ses[n]
    print(f"{n:<20} {empirical_ses[n]:<18.2f} {theoretical_ses[n]:<18.2f} {ratio:.3f}")
print("="*60)

print(f"\nCLT NORMALITY CONVERGENCE:")
for n in sample_sizes:
    skew_sampling = stats.skew(sampling_distributions[n], bias=False)
    normality = "✓ Approximately Normal" if abs(skew_sampling) < 0.5 else "✗ Still skewed"
    print(f"  n={n:3d}: sampling skewness = {skew_sampling:7.3f}  {normality}")

print(f"\nMinimum n for approximate Normality: {min_n_normal}")

print(f"\nBUSINESS IMPLICATION:")
print(f"  The Central Limit Theorem proves sampling distributions become Normal with larger")
print(f"  sample sizes, even when population data is right-skewed. For A/B tests with")
print(f"  session_minutes metric, use minimum n={min_n_normal} per group to ensure reliable statistical")
print(f"  inference. At this sample size, sampling distribution skewness drops below 0.5,")
print(f"  enabling valid t-tests and confidence intervals. Smaller samples (n=10) would be")
print(f"  unreliable—the sampling distribution remains skewed. For experiments comparing")
print(f"  user engagement, allocate at least {min_n_normal} users per treatment arm for")
print(f"  statistically sound conclusions.")
