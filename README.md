# Evaluating an AI agent change with CUPED, on real SWE-bench data

`ab_test_cuped.ipynb` asks a real agent-eval question: **does switching GPT-5.2 to high reasoning effort make a coding agent better, and what does it cost?** It answers with an A/B test with and without CUPED. Every line of code has a comment, and every number below comes from the executed notebook (seed 42).

## Data

The data are the official per-task results from SWE-bench Verified: 500 real GitHub issues, each graded by running the repository's tests. The source is [github.com/swe-bench/experiments](https://github.com/swe-bench/experiments), pinned to commit `40f164d`. The notebook downloads the `per_instance_details.json` files at run time and keeps no copy in this repo. The source repo has no license file, so cite it if you reuse the results.

| Role | Run | Resolve rate | Mean cost | Mean API calls |
|---|---|---|---|---|
| v1 (control) | mini-SWE-agent v1.17.2 + GPT-5.2, default effort | 69.0% | $0.27 | 16.3 |
| v2 (treatment) | same agent + GPT-5.2, high effort | 71.8% | $0.52 | 19.8 |
| Covariate | 12 mini-SWE-agent runs from Aug–Nov 2025, all before the Dec 2025 test | | | |

These averages are over all 500 tasks. v2 − v1 = +0.028 resolve rate, +$0.251 cost and +3.49 API calls, which match the true effects in the notebook.

**Metrics per task:**
- `resolved` (0/1) is the primary metric.
- `cost` (USD) and `api_calls` (agent steps) are guardrails.

**CUPED covariate:** the task's average of the same metric over the 12 earlier runs. This captures task difficulty and size, and v2 cannot affect it.

**Ground truth:** both v1 and v2 ran all 500 tasks, so the true effect on this task pool is known exactly. That lets the notebook check its estimates against the truth.

## Design

The tasks are randomly split in half. v1's results are used for 250 tasks and v2's for the other 250, which mimics an A/B test where each task is run once. The notebook then:

1. Runs a Welch t-test on `resolved` (naive), then CUPED: θ = Cov(Y, X)/Var(X) pooled over both groups, and Y_adj = Y − θ(X − mean X).
2. Compares variance, SE and CI width with the theory 1 − ρ², where ρ is the realized correlation.
3. Repeats the split 2,000 times to check that CUPED is unbiased and that its spread shrinks as the theory predicts.
4. Tests all 3 metrics and applies Bonferroni and BH (α = 0.05) to the CUPED p-values.
5. Draws three plots: (a) naive vs CUPED estimates over the 2,000 splits, (b) sorted p-values with the Bonferroni and BH lines, (c) power to detect the true gain vs tasks per version.

## Run

```bash
pip install numpy scipy statsmodels pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

This needs internet access to download the data, and scipy 1.11 or later. It was run with scipy 1.18.1 and statsmodels 0.15.0.

## Results

Correlation with the pre-period covariate in the A/B sample: resolved 0.723, cost 0.552, api_calls 0.571.

**Resolve rate, v2 − v1, from one A/B split** (true effect +0.028)

| | Estimate | 95% CI | p |
|---|---|---|---|
| Naive | 0.044 | [−0.037, 0.125] | 0.288 |
| CUPED | 0.037 | [−0.020, 0.093] | 0.200 |

**Precision**

| | Naive | CUPED | Ratio | Theory |
|---|---|---|---|---|
| Variance (this split) | | | 0.478 | 1 − 0.723² = 0.478 |
| SE | 0.0414 | 0.0286 | 0.691 | 0.691 |
| CI width | 0.162 | 0.112 | 0.69 | |
| SD of estimates over 2,000 splits | 0.0389 | 0.0247 | 0.635 | 0.684 |
| Mean estimate over 2,000 splits (truth 0.0280) | 0.0273 | 0.0277 | | |
| Tasks per version for 80% power | 4,292 | 2,051 | 0.48 | |

**All metrics** (Bonferroni and BH applied to the CUPED p-values)

| Metric | True effect | Naive est | CUPED est | Naive p | CUPED p | Bonferroni reject | BH reject |
|---|---|---|---|---|---|---|---|
| resolved | +0.028 | +0.044 | +0.037 | 0.288 | 0.200 | False | False |
| cost ($) | +0.251 | +0.240 | +0.276 | 1.9e-09 | 5.9e-17 | True | True |
| api_calls | +3.49 | +3.17 | +4.06 | 1.7e-04 | 3.4e-09 | True | True |

**Asserts passed:**
- The single-split variance ratio matches 1 − ρ² within 0.05. This holds almost by construction, because θ is the least-squares slope.
- The CUPED mean over 2,000 splits is within 0.005 of the truth.
- The CUPED/naive SD ratio over 2,000 splits is within 0.05 of √(1 − ρ²), at 0.635 vs 0.684.

## Takeaways

- **CUPED roughly halves the eval budget.** The pre-period difficulty score explains about half the task-to-task variance in success (ρ = 0.72). The CI shrinks by 31%, and 80% power needs about 2,050 tasks per version instead of about 4,300.
- **The quality gain is real but too small for this benchmark.** High effort solves 2.8 points more tasks on the full pool. A 250-vs-250 A/B can't detect that, with or without CUPED, and even all 500 Verified tasks are far below the roughly 2,050 per version needed.
- **The cost is clear.** High effort roughly doubles cost per task (+$0.25) and adds about 3.5 steps, and both are significant after Bonferroni and BH.

## Caveats

- **Assert margin:** the SD ratio over many splits (0.635) is smaller than the infinite-population theory (0.684), and the gap of 0.049 is just inside the 0.05 limit. With only 500 tasks, finite-population effects make CUPED do slightly better than the formula, so other seeds or task pools could fail this assert.
- **Paired design:** in a real offline eval you would usually run both versions on every task. A paired comparison is more precise still. The A/B split is used here because it is the setting CUPED is designed for, such as online tests on live user tasks.
- **Covariate runs:** the pre-period covariate mixes different models. It works because task difficulty is shared across agents.
