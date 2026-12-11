# Evaluating a new AI agent version with CUPED

`ab_test_cuped.ipynb` uses a simulated agent eval to show how CUPED gives a sharper answer to the question "is agent v2 better than v1?" from the same number of eval tasks. Every line of code has a comment, and every number below comes from the executed notebook (seed 42).

## The scenario

| Item | In this eval |
|---|---|
| Unit | One eval task, randomly assigned to v1 (control) or v2 (treatment) and run once. There are 10,000 tasks per version. |
| Main metric | **reward**: points the agent earns on a task. It is skewed, LogNormal(3, 1), because some tasks are worth far more than others. |
| Change tested | v2 earns 5% more reward than v1. |
| Covariate (X) | **Baseline reward**: the reward v1 got on the same task in last month's eval run. It is measured before the test, so v2 can't affect it. It mostly captures task size and difficulty, and correlates 0.6 with this run's metrics. |
| Guardrails | tokens, tool_calls, steps, latency, cost. They have the same shape and correlation, and no true change. |

**Why CUPED helps.** Most of the spread in reward comes from the tasks themselves, since big tasks score high whichever agent runs them. Subtracting θ·(baseline − mean baseline) removes that task-difficulty noise, so the v1 vs v2 difference is measured more precisely.

## Run

```bash
pip install numpy scipy statsmodels pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

This needs scipy 1.11 or later. It was run with scipy 1.18.1 and statsmodels 0.15.0.

## Steps in the notebook

1. **Simulate the tasks and metrics.** The metrics are tied to the baseline through a hidden normal correlation of ln(1 + 0.6(e − 1)) = 0.7085, which gives a Pearson correlation of 0.6 on the LogNormal scale. A hidden correlation of 0.6 would give only 0.48.
2. **Check correlations.** Assert that each metric's correlation with the baseline is within 0.05 of 0.6.
3. **Naive test.** Welch t-test on reward, v2 vs v1.
4. **CUPED test.** θ = Cov(reward, baseline)/Var(baseline), pooled over both versions. Then reward_adj = reward − θ(baseline − mean baseline), and the Welch t-test is re-run.
5. **Precision.** Variance, SE and CI width for naive vs CUPED, compared with the theory 1 − 0.6² = 0.64. Assert that the variance ratio is within 0.05 of 0.64.
6. **All 6 metrics.** Naive and CUPED p-values for each metric. Bonferroni and BH corrections (α = 0.05) are applied to the CUPED p-values.
7. **Plots.** (a) Reward vs CUPED reward. (b) Sorted p-values with the Bonferroni and BH lines. (c) Power vs eval tasks per version.

## Results

| Reward, v2 − v1 | Difference | 95% CI | p |
|---|---|---|---|
| Naive | 1.077 | [−0.181, 2.334] | 0.0934 |
| CUPED | 1.207 | [0.201, 2.212] | 0.0186 |

| CUPED vs naive | Naive | CUPED | Ratio | Theory |
|---|---|---|---|---|
| Variance (v1 tasks) | 2034 | 1283 | 0.631 | 0.64 |
| SE | 0.642 | 0.513 | 0.799 | 0.80 |
| CI width | 2.515 | 2.010 | 0.799 | 0.80 |
| Eval tasks needed | | | 0.631 | 0.64 |

| Metric | True effect | Naive p | CUPED p | Bonferroni reject | BH reject |
|---|---|---|---|---|---|
| reward | +5% | 0.0934 | 0.0186 | False | False |
| tokens | 0 | 0.2274 | 0.2111 | False | False |
| tool_calls | 0 | 0.7437 | 0.5103 | False | False |
| steps | 0 | 0.5604 | 0.3257 | False | False |
| latency | 0 | 0.8430 | 0.6082 | False | False |
| cost | 0 | 0.5632 | 0.3515 | False | False |

**Asserts passed:**
- All 12 correlations are within 0.05 of 0.6. They range from 0.551 to 0.634.
- The CUPED variance ratio is 0.631, within 0.05 of 0.64.

## What it means for the agent eval

- **Fewer tasks for the same confidence.** CUPED cut the variance by 37% and the SE by 20%. A test of the same strength needs about 37% fewer eval tasks, close to the theory of 36%.
- **Reward alone.** Naive testing misses v2's gain (p = 0.093). CUPED detects it (p = 0.019).
- **With multiple testing.** Reward is checked together with 5 guardrails, and it does not pass Bonferroni or BH. Both need p ≤ 0.0083 for the smallest of 6 p-values. The true gain is 0.05·e^3.5 ≈ 1.66 points and this seed's estimate is 1.21, so the run drew a low estimate. If reward is the pre-registered primary metric, testing it alone at α = 0.05 is also defensible.
- **Guardrails.** No guardrail changes significantly, as designed.
- **Caveats:**
  - The covariate must come from before the test, here last month's v1 run.
  - If each task can be run on both versions, a paired comparison on the same tasks is even more precise.
  - cost in the v2 group has a correlation of 0.551, close to the 0.55 limit, so other seeds may fail that assert.
