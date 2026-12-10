# A/B test with CUPED

`ab_test_cuped.ipynb` simulates an A/B test on revenue and shows how CUPED cuts variance by adjusting each metric for pre-period revenue. It then tests 6 metrics with multiple-testing correction. Every line of code has a comment, and every number below comes from the executed notebook (seed 42).

## Run

```bash
pip install numpy scipy statsmodels pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

This needs scipy 1.11 or later. It was run with scipy 1.18.1 and statsmodels 0.15.0.

## What it does

1. **Simulate** 10,000 users per arm:
   - X is pre-period revenue, drawn from LogNormal(3, 1).
   - Six metrics have the same LogNormal(3, 1) shape and a correlation of about 0.6 with X.
   - Y gets a 5% lift in treatment. The 5 null metrics have no effect.
2. **Check correlations.** Each realized correlation must be within 0.05 of 0.6. The notebook links X and the metrics through a hidden normal correlation of ln(1 + 0.6(e − 1)) = 0.7085, because 0.6 on that scale would give only 0.48 for LogNormal data.
3. **Naive test.** Welch t-test on Y.
4. **CUPED.** θ = Cov(Y, X)/Var(X), pooled over both arms. Then Y_adj = Y − θ(X − mean X), and the Welch t-test is re-run on Y_adj.
5. **Precision.** Variance, SE and CI width for naive vs CUPED, compared with the theory 1 − 0.6² = 0.64.
6. **All 6 metrics.** Naive and CUPED p-values for each metric. Bonferroni and BH corrections (α = 0.05) are applied to the CUPED p-values.
7. **Plots.** (a) Y vs Y_adj histograms. (b) Sorted p-values with the Bonferroni and BH lines. (c) Power vs n per arm, with effect size = 5% of mean / SD.

## Results

| Test on Y | Difference | 95% CI | p |
|---|---|---|---|
| Naive | 1.077 | [−0.181, 2.334] | 0.0934 |
| CUPED | 1.207 | [0.201, 2.212] | 0.0186 |

| CUPED vs naive | Naive | CUPED | Ratio | Theory |
|---|---|---|---|---|
| Variance (control) | 2034 | 1283 | 0.631 | 0.64 |
| SE | 0.642 | 0.513 | 0.799 | 0.80 |
| CI width | 2.515 | 2.010 | 0.799 | 0.80 |
| Sample size needed | | | 0.631 | 0.64 |

| Metric | True effect | Naive p | CUPED p | Bonferroni reject | BH reject |
|---|---|---|---|---|---|
| Y | +5% | 0.0934 | 0.0186 | False | False |
| null_1 | 0 | 0.2274 | 0.2111 | False | False |
| null_2 | 0 | 0.7437 | 0.5103 | False | False |
| null_3 | 0 | 0.5604 | 0.3257 | False | False |
| null_4 | 0 | 0.8430 | 0.6082 | False | False |
| null_5 | 0 | 0.5632 | 0.3515 | False | False |

**Asserts passed:**
- All 12 correlations are within 0.05 of 0.6. They range from 0.551 to 0.634.
- The CUPED variance ratio is 0.631, within 0.05 of 0.64.

## Takeaways

- CUPED cut the variance by 37%, the SE by 20% and the needed sample size by 37%, close to the theory of 36%, 20% and 36%.
- CUPED made Y significant on its own (p = 0.019 vs 0.093). It does not pass Bonferroni or BH, which both need p ≤ 0.0083 for the smallest of 6 p-values. The true difference is 0.05·e^3.5 ≈ 1.66, so this seed gives a low estimate.
- No null metric is rejected.
- The correlation for null_5 in treatment (0.551) is close to the 0.55 limit. Other seeds may fail that assert because LogNormal data make sample correlations noisy.
