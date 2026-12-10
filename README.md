# A/B test with CUPED variance reduction

`ab_test_cuped.ipynb` simulates an A/B test on revenue and shows how CUPED (Controlled-experiment Using Pre-Experiment Data) cuts variance by using pre-period revenue as a covariate. It then tests 6 metrics with multiple-testing correction. Every number below comes from the executed notebook (seed 42).

## Requirements and how to run

Python 3 with numpy, scipy (≥ 1.11, for `confidence_interval`), statsmodels, pandas, matplotlib.

```bash
pip install numpy scipy statsmodels pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

The notebook was executed with scipy 1.18.1 and statsmodels 0.15.0.

## Simulation design

| Item | Setting |
|---|---|
| Sample size | n = 10,000 per arm |
| Covariate X | Pre-period revenue, LogNormal(μ=3, σ=1) |
| Metric Y | Same LogNormal(3, 1) marginal, Gaussian copula with X |
| Treatment effect | Treatment Y = control-process Y × 1.05 (+5% lift). True difference = 0.05·e^{3.5} ≈ 1.656 |
| Null metrics | null_1 … null_5, same construction as Y, no effect |
| Seed | `np.random.default_rng(42)` |

**Copula calibration.** For two LogNormal(μ, σ) variables whose latent normals have correlation r, Pearson corr = (e^{rσ²} − 1)/(e^{σ²} − 1). A latent r = 0.6 would give only 0.478. The notebook solves for r so that Pearson corr = 0.6: r = ln(1 + 0.6·(e − 1)) = **0.7085**.

Realized Pearson correlations with X:

| Metric | Control | Treatment |
|---|---|---|
| Y | 0.6076 | 0.5947 |
| null_1 | 0.5888 | 0.5948 |
| null_2 | 0.5885 | 0.6061 |
| null_3 | 0.6170 | 0.5870 |
| null_4 | 0.5937 | 0.6335 |
| null_5 | 0.5915 | 0.5514 |

## Method

1. **Naive test.** Welch t-test (`scipy.stats.ttest_ind`, `equal_var=False`) on Y: difference, 95% CI, p-value.
2. **CUPED.** θ = Cov(Y, X)/Var(X) pooled across both arms; Y_adj = Y − θ·(X − mean(X)), using the pooled mean of X. Welch t-test re-run on Y_adj.
3. **Variance comparison.** Variance, SE and CI width, naive vs CUPED, compared with the theoretical ratio 1 − ρ² = 0.64.
4. **Multiple metrics.** Naive and CUPED t-tests on all 6 metrics. Bonferroni and Benjamini–Hochberg (`statsmodels.stats.multitest.multipletests`, α = 0.05) are applied to the **CUPED** p-values.
5. **Power.** `statsmodels` `TTestIndPower` with effect size d = 0.05·mean(Y_control)/SD, where SD is the control-arm SD of Y (naive) or of Y_adj (CUPED).

## Results

### Naive vs CUPED on Y

| | Naive | CUPED |
|---|---|---|
| Difference | 1.0767 | 1.2065 |
| 95% CI | [−0.181, 2.334] | [0.201, 2.212] |
| p-value | 0.0934 | 0.0186 |
| SE | 0.6417 | 0.5128 |

θ = 0.6187.

### Variance reduction vs theory (ρ = 0.6)

| Quantity | Naive | CUPED | Ratio | Theory |
|---|---|---|---|---|
| Variance, control | 2033.88 | 1283.03 | 0.631 | 0.64 (−36%) |
| Variance, treatment | 2083.46 | 1346.61 | 0.646 | 0.64 (−36%) |
| SE of difference | 0.6417 | 0.5128 | 0.799 | 0.80 (−20%) |
| CI width | 2.515 | 2.010 | 0.799 | 0.80 (−20%) |
| n per arm for 80% power | 11,361 | 7,167 | 0.631 | 0.64 (−36%) |

Power-curve effect sizes: d = 0.0372 (naive), 0.0468 (CUPED).

### All 6 metrics (final table)

| Metric | True effect | Naive p | CUPED p | Bonferroni reject | BH reject |
|---|---|---|---|---|---|
| Y | +5% | 0.0934 | 0.0186 | False | False |
| null_1 | 0 | 0.2274 | 0.2111 | False | False |
| null_2 | 0 | 0.7437 | 0.5103 | False | False |
| null_3 | 0 | 0.5604 | 0.3257 | False | False |
| null_4 | 0 | 0.8430 | 0.6082 | False | False |
| null_5 | 0 | 0.5632 | 0.3515 | False | False |

### Plots

- **(a)** Histograms of control Y vs Y_adj: Y_adj is narrower and shifted, and can be negative.
- **(b)** Sorted naive and CUPED p-values on a log scale, with the Bonferroni line α/m = 0.0083 and the BH line i/m·α.
- **(c)** Power vs n per arm for naive and CUPED, with a reference line at 80% power.

## Asserts

| Check | Result |
|---|---|
| Realized corr(X, metric) within 0.05 of 0.6, all 6 metrics × 2 arms | Passed (range 0.5514–0.6335) |
| CUPED variance ratio within 0.05 of 0.64, both arms | Passed (0.631, 0.646) |

## Interpretation and caveats

- The CUPED variance, SE and sample-size reductions match the theoretical 36% / 20% / 36% to within about 0.01.
- CUPED makes Y significant on its own (p = 0.019 vs 0.093 naive). It does not survive correction: Bonferroni and BH both need p ≤ 0.0083 for the smallest of 6 p-values. The estimate (1.21) is below the true 1.66, so this seed gives a low draw.
- No null metric is rejected under either correction.
- The correlation margin is tight for null_5 in treatment (0.5514, vs the 0.55 limit). Heavy LogNormal tails make sample Pearson correlations noisy, so other seeds may fail this assert.
- The data are simulated. In practice, X must be measured before randomization and must not be affected by treatment.
