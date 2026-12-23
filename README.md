# Counterfactual evaluation of an AI agent change, with CUPED and CUPAC, on real SWE-bench data

`ab_test_cuped.ipynb` asks a real agent-eval question: **does switching GPT-5.2 to high reasoning effort make a coding agent better, and what does it cost?**

Both agent configurations ran every task, so the data give **both potential outcomes for every task**. That means each task's own effect, the realized average effect (ATE), and how well an A/B test would recover it can all be measured.

**What "realized ATE" means.** Each version ran once per task, and agent runs are random. The realized ATE is therefore the exact average effect for these two sets of runs on these 500 tasks. It is not the expected effect over many repeated runs, which would need several runs per task and version. Every number below comes from the executed notebook.

## Data

The data are the official per-task results from SWE-bench Verified: 500 real GitHub issues, each graded by running the repository's tests. The source is [github.com/swe-bench/experiments](https://github.com/swe-bench/experiments), pinned to commit `40f164d`. The notebook downloads the files at run time and keeps no copy in this repo. The source repo has no license file.

| Role | Run | Resolve rate | Mean cost | Mean API calls |
|---|---|---|---|---|
| v1, Y(v1) | mini-SWE-agent v1.17.2 + GPT-5.2, default effort | 69.0% | $0.27 | 16.3 |
| v2, Y(v2) | same agent + GPT-5.2, high effort | 71.8% | $0.52 | 19.8 |
| CUPED covariate | per-task average of the same metric over 12 auxiliary runs: other models and configs (including other GPT models) run with mini-SWE-agent on the same 500 tasks | | | |
| CUPAC covariate | a model's per-task prediction of the metric, trained only on those auxiliary runs (see below) | | | |

The metrics are `resolved` (0/1, primary), `cost` (USD) and `api_calls` (agent steps).

**Why the auxiliary runs are a valid covariate.** All 14 runs are separate attempts at the same fixed tasks, and nothing carries over from one run to the next, so there is no pre vs post period and the order of the runs does not matter. A covariate X needs two things: it must be **unaffected by treatment**, and it must **correlate with Y**. The other models' runs cannot be affected by GPT-5.2's effort setting, and they correlate with Y because task difficulty is shared across models. In classic CUPED, X is a user's behavior before the experiment; there timing matters, because treatment can change the same user's later behavior.

## Notebook steps

1. **Potential outcomes.** Compute τ_i = Y_i(v2) − Y_i(v1) for every task, and the realized ATE = mean τ. Assert that all files contain exactly the same 500 task IDs and that there are 12 auxiliary runs.
2. **Per-task effects.** Count which tasks v2 helps or hurts, and plot the distribution of the cost effect.
3. **Heterogeneity.** Compute the effect within four task-difficulty groups (CATE). The groups use quartile cut points of the auxiliary-run solve rate, and tasks with tied solve rates stay in the same group.
4. **One simulated A/B test.** Randomly give 250 tasks to v1 and 250 to v2, so each task reveals only one potential outcome. Estimate the effect two ways:
   - **Naive:** a Welch t-test.
   - **CUPED:** θ = Cov(Y, X)/Var(X), pooled over both groups. Then Y_adj = Y − θ(X − mean X), followed by the same Welch t-test.
   - **CUPAC:** the same adjustment, but X is a model's prediction of the outcome instead of the simple auxiliary-run average.
   - **ANCOVA:** OLS of Y on [1, D, X] with the CUPED covariate and robust (HC2) SEs.
5. **Randomization check.** Repeat step 4 for 2,000 random splits, drawn once and reused by every estimator. Measure each estimator's bias, SD, 95% CI coverage and power against the realized ATE.
6. **Theory check.** Compare the simulated SDs with the Neyman randomization variance, S₀²/n₀ + S₁²/n₁ − S_τ²/N, which needs both potential outcomes. For the adjusted estimators this is an **oracle benchmark**: it is exact for a fixed θ taken from all 500 tasks, while the estimators re-estimate θ in each split.
7. **CUPED as regression.** Fit CUPED, ANCOVA and Lin (2013) on the same split and over 2,000 splits, and compare them with theory.
8. **Multiple testing.** Apply Bonferroni and BH (α = 0.05) to the CUPED p-values from the single A/B test.

## Theory: CUPED is regression adjustment

A plain A/B test estimates the treatment effect τ from

  Yᵢ = β₀ + τDᵢ + εᵢ,  where τ̂ = ΔY = Ȳ_T − Ȳ_C.

Adding a covariate X that predicts Y and is unaffected by treatment gives ANCOVA:

  Yᵢ = β₀ + τDᵢ + βXᵢ + εᵢ,  where τ̂_ANCOVA = ΔY − β̂ΔX.

CUPED makes the same adjustment with a slope θ that ignores treatment:

  Yᵢᶜᵘᴾᴱᴰ = Yᵢ − θ(Xᵢ − X̄),  θ = Cov(Y, X)/Var(X),  τ̂_CUPED = ΔY − θΔX.

Here ΔX = X̄_T − X̄_C is the chance imbalance in the covariate.

- **Same estimator, two slopes.** CUPED and ANCOVA differ only in the slope. CUPED pools θ over both groups, while ANCOVA's β̂ is the within-group slope, controlling for D. With θ = β̂ they are identical. In finite samples the two slopes differ slightly. Under randomization ΔX → 0 and θ − β̂ → 0, so the two estimators are asymptotically equivalent.
- **Why precision improves.** With the optimal θ, Var(Y_adj) = Var(Y)(1 − ρ²_XY). For example, ρ = 0.6 leaves 64% of the variance. Randomization makes ΔY unbiased on its own, so the adjustment only removes noise and does not fix bias. X must be unaffected by treatment. Measuring it before treatment is the usual way to guarantee that; here, using other models' runs guarantees it.
- **Slope heterogeneity.** If the slope of Y on X differs between groups, CUPED and ANCOVA stay consistent but can lose efficiency. With unequal group sizes, ANCOVA can even be less precise than ΔY (Freedman 2008). Lin (2013) fixes this by adding the interaction D × (X − X̄) and using robust (HC) standard errors. That estimator is never less efficient than ΔY asymptotically.
- **Observational data.** The same regression adjusts for pre-treatment confounders. There, a causal reading needs extra assumptions: conditional exchangeability, overlap and a correct model. In a randomized experiment the role of regression adjustment is precision.

## CUPAC model

CUPAC (Control Using Predictions As Covariates) replaces CUPED's single covariate with a machine-learning prediction of the outcome from features that treatment cannot affect. The model must never see experiment outcomes. If it did, the adjustment could absorb part of the treatment effect.

- **Features:** the task's metric in each of 9 auxiliary runs (the first 9 in the notebook's list).
- **Training target:** the task's average metric in the other 3 auxiliary runs.
- **Models (statsmodels):** a logistic GLM for `resolved`, and OLS on log(1 + y) for `cost` and `api_calls`, back-transformed.
- **Use:** the fitted prediction for each task is the CUPAC covariate. The model never sees v1 or v2 outcomes, so the prediction is unaffected by treatment and needs no cross-fitting.

Correlation of each covariate with the outcome, over both potential outcomes:

| Metric | CUPED (auxiliary-run mean) | CUPAC (model prediction) |
|---|---|---|
| resolved | 0.729 | 0.744 |
| cost | 0.594 | 0.604 |
| api_calls | 0.574 | 0.623 |

## Files

- `ab_test_cuped.ipynb`: the executed notebook. Every line of code has a comment.
- `figures/plot_a.png` … `figures/plot_d.png`: the notebook's four plots, saved by the notebook at 200 dpi.
- `requirements.txt`: pinned package versions.

## Run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

This needs internet access. `requirements.txt` pins the versions used for the run (Python 3.13): numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, pandas 3.0.5 and matplotlib 3.11.2. The run takes about 30 seconds.

## Results

### Per-task effects (realized ATE: +0.028 solve rate, +$0.251, +3.49 calls)

| | v2 fails | v2 solves |
|---|---|---|
| **v1 fails** | 121 | **34** (v2 helps) |
| **v1 solves** | **20** (v2 hurts) | 325 |

High effort flips 54 tasks in total, 34 to solved and 20 to failed. The net gain is 14 tasks out of 500 (+2.8 points), so most of the change in which tasks get solved cancels out. v2 costs more on 84% of tasks, with a median extra cost of $0.115 per task.

### Heterogeneity by task difficulty

The groups use quartile cut points of the auxiliary-run solve rate, with ties kept together, so group sizes are unequal.

| Group (auxiliary-run solve rate) | Tasks | v1 solve rate | Effect on solve rate (± 95% CI) | Extra cost | Extra calls |
|---|---|---|---|---|---|
| hardest (≤ 0.25) | 136 | 0.140 | +0.029 ± 0.061 | $0.393 | 5.21 |
| hard (0.25–0.67] | 117 | 0.786 | +0.043 ± 0.073 | $0.295 | 3.77 |
| easy (0.67–0.92] | 196 | 0.959 | +0.005 ± 0.036 | $0.169 | 2.79 |
| easiest (> 0.92) | 51 | 0.902 | +0.078 ± 0.075 | $0.085 | 0.98 |

The extra cost rises clearly with difficulty.

The solve-rate CI for "easiest" just excludes zero (unadjusted p ≈ 0.04), but it rests on 51 tasks. Across 4 groups it is not significant after Bonferroni (0.04 × 4 ≈ 0.16). Treat it as exploratory, not as evidence of heterogeneity.

The CIs treat tasks as a sample, and each task's effect includes run-to-run noise.

### 2,000 simulated A/B tests (250 vs 250) against the realized ATE

| Metric | Estimator | Bias | SD | 95% CI coverage | Power (α = 0.05) |
|---|---|---|---|---|---|
| resolved | naive | −0.0007 | 0.0389 | 95.8% | 9.0% |
| resolved | CUPED | −0.0003 | 0.0247 | 97.0% | 13.2% |
| resolved | CUPAC | −0.0004 | 0.0240 | 97.5% | 14.5% |
| resolved | ANCOVA | −0.0002 | 0.0247 | 96.9% | 13.3% |
| cost | naive | +0.0012 | 0.0340 | 97.1% | 100% |
| cost | CUPED | −0.0001 | 0.0245 | 98.0% | 100% |
| cost | CUPAC | −0.0001 | 0.0237 | 98.3% | 100% |
| cost | ANCOVA | +0.0004 | 0.0245 | 98.2% | 100% |
| api_calls | naive | +0.032 | 0.766 | 96.9% | 99.3% |
| api_calls | CUPED | +0.019 | 0.586 | 97.9% | 100% |
| api_calls | CUPAC | +0.017 | 0.550 | 97.6% | 100% |
| api_calls | ANCOVA | +0.026 | 0.587 | 97.9% | 100% |

Oracle Neyman SD (fixed θ) vs simulated SD:

| Metric | Naive: simulated / theory | CUPED: simulated / theory | CUPAC: simulated / theory | ANCOVA: simulated / theory |
|---|---|---|---|---|
| resolved | 0.0389 / 0.0381 | 0.0247 / 0.0238 | 0.0240 / 0.0230 | 0.0247 / 0.0238 |
| cost | 0.0340 / 0.0340 | 0.0245 / 0.0243 | 0.0237 / 0.0240 | 0.0245 / 0.0243 |
| api_calls | 0.766 / 0.766 | 0.586 / 0.585 | 0.550 / 0.547 | 0.587 / 0.585 |

### The single simulated A/B test (split 0)

| Metric | Realized ATE | Naive est [95% CI] | CUPED est [95% CI] | CUPAC est [95% CI] | ANCOVA est [95% CI] | Naive p | CUPED p | CUPAC p | ANCOVA p | Bonferroni | BH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resolved | 0.028 | 0.044 [−0.037, 0.125] | 0.037 [−0.020, 0.093] | 0.041 [−0.015, 0.096] | 0.037 [−0.019, 0.093] | 0.288 | 0.200 | 0.151 | 0.200 | No | No |
| cost | 0.251 | 0.240 [0.163, 0.317] | 0.276 [0.214, 0.338] | 0.276 [0.215, 0.337] | 0.277 [0.214, 0.340] | 1.9e-09 | 5.9e-17 | 2.3e-17 | 5.6e-18 | Yes | Yes |
| api_calls | 3.49 | 3.17 [1.53, 4.81] | 4.06 [2.73, 5.38] | 4.16 [2.89, 5.43] | 4.08 [2.74, 5.42] | 1.7e-04 | 3.4e-09 | 3.2e-10 | 2.5e-09 | Yes | Yes |

The Bonferroni and BH columns are computed on the CUPED p-values. The CUPAC p-values give the same decisions.

### CUPED vs ANCOVA vs Lin (CUPED covariate)

On the single split, θ and the ANCOVA slope β̂ differ slightly in finite samples. ANCOVA and Lin both use robust (HC2) SEs:

| Metric | θ (CUPED) | β̂ (ANCOVA) | τ̂ CUPED | τ̂ ANCOVA | τ̂ Lin | SE CUPED | SE ANCOVA (HC2) | SE Lin (HC2) |
|---|---|---|---|---|---|---|---|---|
| resolved | 0.9540 | 0.9535 | 0.0367 | 0.0367 | 0.0367 | 0.0286 | 0.0286 | 0.0286 |
| cost | 0.9874 | 1.0268 | 0.2758 | 0.2772 | 0.2779 | 0.0314 | 0.0321 | 0.0319 |
| api_calls | 0.3709 | 0.3825 | 4.055 | 4.083 | 4.094 | 0.672 | 0.685 | 0.690 |

Over the same 2,000 splits as above, compared with the oracle Neyman SD:

| Metric | Estimator | Bias | SD (sim) | SD (oracle) |
|---|---|---|---|---|
| resolved | CUPED | −0.0003 | 0.0247 | 0.0238 |
| resolved | ANCOVA | −0.0002 | 0.0247 | 0.0238 |
| resolved | Lin | −0.0002 | 0.0248 | 0.0238 |
| cost | CUPED | −0.0001 | 0.0245 | 0.0243 |
| cost | ANCOVA | +0.0004 | 0.0245 | 0.0243 |
| cost | Lin | +0.0010 | 0.0246 | 0.0243 |
| api_calls | CUPED | +0.019 | 0.586 | 0.585 |
| api_calls | ANCOVA | +0.026 | 0.587 | 0.585 |
| api_calls | Lin | +0.029 | 0.588 | 0.585 |

CUPED and ANCOVA estimates correlate at 0.9996 or more across splits, so in practice they are the same estimator.

Lin's theoretical SD equals CUPED's to 4 decimals. The v1 and v2 slopes are almost equal here, so the interaction has nothing to fix. It would matter if high effort changed how strongly a task's auxiliary-run average predicts its outcome.

**Asserts passed:**
- Net solved flips equal ATE × 500.
- On the single split, both identities hold exactly: τ̂_CUPED = ΔY − θΔX and τ̂_ANCOVA = ΔY − β̂ΔX.
- All files have the same 500 task IDs, and there are 12 auxiliary runs.
- For CUPED, ANCOVA and Lin, the simulated SD is within 5% of the oracle Neyman SD, all three are unbiased, and CUPED and ANCOVA correlate above 0.99 across splits. The largest gap is 4.2%, for Lin on resolved.
- The simulated SDs match the oracle Neyman SDs within 5% for all 4 estimators and all 3 metrics. The largest gap is 4.3%, for resolved with CUPAC, which is close to the limit.
- All estimators are unbiased, within 3 Monte Carlo SEs.

## Plots

<p align="center">
  <img src="figures/plot_a.png" width="100%" alt="(a) Per-task effect on cost (USD)">
</p>
<p align="center"><b>(a)</b> Per-task effect of high effort on cost, with the realized ATE marked.</p>

<p align="center">
  <img src="figures/plot_b.png" width="100%" alt="(b) Effect on solve rate by task difficulty">
</p>
<p align="center"><b>(b)</b> Effect on solve rate in each difficulty group, with 95% CIs, against the overall realized ATE.</p>

<p align="center">
  <img src="figures/plot_c.png" width="100%" alt="(c) Solve-rate estimates over 2,000 A/B splits">
</p>
<p align="center"><b>(c)</b> Naive, CUPED, CUPAC and ANCOVA solve-rate estimates over the 2,000 simulated A/B tests, with the realized ATE marked. ANCOVA (dashed) almost exactly overlaps CUPED.</p>

<p align="center">
  <img src="figures/plot_d.png" width="100%" alt="(d) Power vs tasks per version">
</p>
<p align="center"><b>(d)</b> Power of naive, CUPED, CUPAC and ANCOVA to detect the +2.8-point gain vs tasks per version. This is a <b>superpopulation approximation</b>: the benchmark has only 500 tasks, so the curve beyond 250 per version assumes new tasks drawn from the same distribution.</p>

## Takeaways

- **CUPED is unbiased and much tighter.** Across 2,000 simulated A/B tests, all estimators center on the realized ATE. CUPED's SD is 24–37% smaller than naive.
- **CUPAC adds a little.** Its SD is a further 3–6% smaller than CUPED's: 0.0240 vs 0.0247 for resolved, and 0.550 vs 0.586 for api_calls. Power for resolved rises from 13.2% to 14.5%. The gain is small because the auxiliary-run average already captures most of the predictable task difficulty. CUPAC pays off more with richer features, such as issue text, repository or patch size, which this data does not include.
- **The Welch CI is conservative.** Coverage runs 96–98%, not 95%. Welch's SE ignores the −S_τ²/N term, the variance of the per-task effects, and that term can only be estimated when both potential outcomes are observed, as they are here.
- **The quality gain is small relative to noise.** Even with CUPED, a 250-vs-250 test detects the +2.8-point gain only 13% of the time. Most of the gain is cancelled by tasks that high effort breaks (20 of the 54 flips).
- **The cost effect is unambiguous.** It is detected in 100% of the simulated tests.
- **For a real eval, use the paired design.** When both versions can run on every task, compare them on the same tasks. That is exactly what removes the task-difficulty noise that CUPED only partly removes.

## Caveats

- **Realized vs expected effect.** There is one run per task per version and agent runs are stochastic, so the realized ATE and the 2×2 flips include run-to-run noise. The expected effect of high effort would need repeated runs per task.
- **Simulated assignment.** The A/B tests are simulated random assignments on the fixed 500-task benchmark, not a live deployment experiment.
- The covariates average runs from different models. They work because task difficulty is shared across agents, and they stay valid because GPT-5.2's effort setting cannot affect other models' runs.
- The CUPAC model is deliberately simple, using GLM and OLS from statsmodels in line with this project's library rules. A gradient-boosted model with richer features could do better.
- **Power curve.** Panel (d) is a superpopulation approximation. It uses the per-task SD implied by each simulated SD.
