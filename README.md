# Counterfactual evaluation of AI agents with ANCOVA, CUPED and CUPAC, on real SWE-bench data

`ab_test_cuped.ipynb` asks a real agent-eval question: **does switching GPT-5.2 to high reasoning effort make a coding agent better, and what does it cost?**

Both agent configurations ran every task, so the data give **both potential outcomes for every task**. That means each task's own effect, the realized average effect (ATE), and how well an A/B test would recover it can all be measured.

**What "realized ATE" means.** Each version ran once per task, and agent runs are random. The realized ATE is therefore the exact average effect for these two sets of runs on these 500 tasks. It is not the expected effect over many repeated runs, which would need several runs per task and version. Every number below comes from the executed notebook.

## Data

The data are the official per-task results from SWE-bench Verified: 500 real GitHub issues, each graded by running the repository's tests. The source is [github.com/swe-bench/experiments](https://github.com/swe-bench/experiments), pinned to commit `40f164d`. The notebook downloads the files at run time and keeps no copy in this repo. The source repo has no license file.

| Role | Run | Resolve rate | Mean cost | Mean API calls |
|---|---|---|---|---|
| v1, Y(v1) | mini-SWE-agent v1.17.2 + GPT-5.2, default effort | 69.0% | $0.27 | 16.3 |
| v2, Y(v2) | same agent + GPT-5.2, high effort | 71.8% | $0.52 | 19.8 |
| Covariates | the same metric in 12 auxiliary runs: other models and configs (including other GPT models) run with mini-SWE-agent on the same 500 tasks. "-1" methods use their per-task average; "-12" methods use all 12 as separate columns | | | |
| CUPAC covariate | a model's per-task prediction of the metric from the 12 runs, cross-fitted on the A/B test's own data (see below) | | | |

The metrics are `resolved` (0/1, primary), `cost` (USD), `api_calls` (agent steps) and `cost_per_solved` (USD per solved issue).

**Cost per solved issue** is a ratio: an arm's total cost divided by its number of solved issues ($0.391 for v1, $0.725 for v2, so the realized effect is +$0.334, and each extra solved issue costs $8.95 net). It has no per-task value, because unsolved tasks have no "cost per solve", and dropping them would ignore money spent on failures and condition on an outcome the treatment affects. So each task gets its **delta-method (linearized) value**

  Uᵢ = R + (costᵢ − R · solvedᵢ) / s̄,

where R is the arm's cost-per-solved ratio and s̄ its solve rate. Within each arm the mean of Uᵢ is exactly R, and Var(U)/n is the delta-method variance of R. So every estimator runs on U unchanged: the difference in arm means is R(v2) − R(v1), and the usual SEs are delta-method SEs. A simpler score, costᵢ / s̄, has the same mean R, but it treats the solve rate as fixed, so its SEs are too small and its CIs too narrow; the full score accounts for the noise in the solve rate. In each simulated A/B test, U is computed within each arm from that arm's own sample R and s̄. The truth is R(v2) − R(v1) over all 500 tasks, not the mean of a per-task effect.

For covariates, each auxiliary run gets the same linearization with its own ratio, so X for this metric is the 12 runs' linearized cost per solve (or their average for "-1" methods). The CATE table and figures (a)–(d) do not include this metric.

**Why the auxiliary runs are a valid covariate.** All 14 runs are separate attempts at the same fixed tasks, and nothing carries over from one run to the next, so there is no pre vs post period and the order of the runs does not matter. A covariate X needs two things: it must be **unaffected by treatment**, and it must **correlate with Y**. The other models' runs cannot be affected by GPT-5.2's effort setting, and they correlate with Y because task difficulty is shared across models. In classic CUPED, X is a user's behavior before the experiment; there timing matters, because treatment can change the same user's later behavior.

## Experimental design

```mermaid
flowchart TD
    subgraph DATA["Real data: 500 SWE-bench Verified tasks"]
        AUX["12 auxiliary runs<br/>(other models, same tasks)<br/>→ covariates X"]
        Y0["v1 run: GPT-5.2, default effort<br/>→ Y(v1) for every task"]
        Y1["v2 run: GPT-5.2, high effort<br/>→ Y(v2) for every task"]
    end
    Y0 --> TRUTH["Truth: τᵢ = Yᵢ(v2) − Yᵢ(v1)<br/>realized ATE = mean τᵢ"]
    Y1 --> TRUTH
    DATA --> SPLIT["Random split of the 500 tasks<br/>250 to v1, 250 to v2"]
    SPLIT --> OBS["Observed A/B data<br/>one outcome per task: Y(v1) if in v1, Y(v2) if in v2<br/>+ X and D (arm)"]
    OBS --> EST["10 estimators of the ATE<br/>naive · ANCOVA-1/12 · CUPED-1/12 · Lin-1/12<br/>CUPAC-GLM/XGB/RF (cross-fitted)"]
    EST --> REP{"Repeat for 2,000<br/>random splits<br/>(same splits for all)"}
    REP -->|next split| SPLIT
    REP --> CMP["Compare with the truth<br/>bias · SD · 95% CI coverage · power"]
    TRUTH --> CMP
    TRUTH --> NEY["Oracle Neyman SD<br/>(needs both outcomes)"]
    NEY --> CMP
```

Each task has both potential outcomes, so the true effect is known (for cost per solved issue, the truth is the difference of the two arms' ratios over all 500 tasks). Each simulated A/B test hides one outcome per task, as a real test would, and every estimator is scored against that truth on the same 2,000 splits. Split 0 is also reported on its own as "the single A/B test".

## Notebook steps

1. **Potential outcomes.** Compute τ_i = Y_i(v2) − Y_i(v1) for every task, and the realized ATE = mean τ. Assert that all files contain exactly the same 500 task IDs and that there are 12 auxiliary runs.
2. **Covariate strength.** Compare how well the averaged X and the best linear combination of the 12 runs track Y.
3. **Per-task effects.** Count which tasks v2 helps or hurts, and plot the distribution of the cost effect.
4. **Heterogeneity.** Compute the effect within four task-difficulty groups (CATE). The groups use quartile cut points of the auxiliary-run solve rate, and tasks with tied solve rates stay in the same group.
5. **One simulated A/B test.** Randomly give 250 tasks to v1 and 250 to v2, so each task reveals only one potential outcome. Estimate the effect with 10 methods:

   | Method | What it does |
   |---|---|
   | naive | Welch t-test on Y |
   | ANCOVA-1, ANCOVA-12 | OLS of Y on [1, D, X] with robust (HC2) SEs; X = the average, or the 12 runs |
   | CUPED-1, CUPED-12 | Y_adj = Y − (X − X̄)ᵀθ, θ from OLS of Y on X pooled over both arms (ignores D), then Welch |
   | Lin-1, Lin-12 | OLS of Y on [1, D, Xc, D·Xc] with HC2 SEs, so each arm gets its own slopes |
   | CUPAC-GLM | prediction from the 12 runs: logistic regression for `resolved`, log-scale linear model for `cost` and `api_calls`, linear regression for `cost_per_solved` (its linearized values can be negative); then CUPED on the prediction |
   | CUPAC-XGB | the same with XGBoost (100 trees, depth 3) |
   | CUPAC-RF | the same with a random forest (100 trees, 1/3 of features per split, leaves ≥ 5) |

6. **Randomization check.** Repeat step 5 for 2,000 random splits, drawn once and reused by every method. Measure bias, SD, 95% CI coverage and power against the realized ATE.
7. **Theory check.** Compare the simulated SDs with the oracle Neyman SD, S₀²/n₀ + S₁²/n₁ − S_τ²/N, computed from both potential outcomes with slopes fixed at their population values. CUPAC has no fixed covariate, so it has no oracle. For cost per solved issue the oracle uses the linearized potential outcomes, so it is the delta-method Neyman SD.
8. **Regression identities.** On the single split, check τ̂_CUPED = ΔY − ΔXᵀθ and τ̂_ANCOVA = ΔY − ΔXᵀβ̂, for 1 and 12 covariates.
9. **A/A test.** Put GPT-5.2 default effort in both arms, so every task's true effect is exactly 0, and rerun all 10 methods on the same 2,000 splits. Report each method's false-positive rate at α = 0.05 and check that its p-values are uniform.
10. **Multiple testing.** For each method, apply Bonferroni and BH (α = 0.05) across the 4 metrics on the single A/B test.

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
- **Slope heterogeneity.** If the slope of Y on X differs between groups, CUPED and ANCOVA stay consistent but can lose efficiency. With unequal group sizes, ANCOVA can even be less precise than ΔY (Freedman 2008). Lin (2013) fixes this by adding the interaction D × (X − X̄) and using robust (HC) standard errors:

  Yᵢ = α + τDᵢ + βᵀ(Xᵢ − X̄) + Dᵢ δᵀ(Xᵢ − X̄) + εᵢ.

  That estimator is never less efficient than ΔY asymptotically.
- **Many covariates.** X can be a vector. With the 12 auxiliary runs, θ, β and δ become 12-vectors, and each run gets its own slope instead of being forced into one average. That removes more variance, but it costs degrees of freedom: Lin-12 fits 26 coefficients, about 19 tasks per coefficient in each arm.
- **CUPED-k bias.** CUPED fits θ without D, so part of the treatment effect leaks into θ through chance imbalance in X. The bias is roughly −ATE · k/(N − 1) for a constant effect. It is negligible with one covariate but visible with 12. ANCOVA and Lin avoid it because D is in the regression.
- **Observational data.** The same regression adjusts for pre-treatment confounders. There, a causal reading needs extra assumptions: conditional exchangeability, overlap and a correct model. In a randomized experiment the role of regression adjustment is precision.

## CUPAC model

CUPAC (Control Using Predictions As Covariates) replaces CUPED's covariate with a machine-learning prediction of the outcome. Best practice:

1. **Features** must be unaffected by treatment: here, the 12 auxiliary runs.
2. **Training data** can come from outside the experiment (classic CUPAC), or from the experiment's own outcomes with **cross-fitting** (MLRATE, Guo et al. 2021). With all 12 runs used as features, no auxiliary run is left as a training target, so this notebook cross-fits.
3. **Cross-fitting:** tasks are split into 2 fixed folds by position. Each task's prediction comes from a model trained on the other fold's observed Y. The model never sees D, and no task's prediction uses its own outcome.
4. **Adjustment:** the prediction is used as a single covariate with an estimated slope (CUPED), so a poor prediction gets a small weight.
5. **Comparison:** always against plain CUPED or ANCOVA. ML models pay off with many informative or nonlinear features.

Correlation of the covariates with the outcome, over both potential outcomes:

| Metric | Averaged X | Best linear combination of the 12 runs (in-sample) |
|---|---|---|
| resolved | 0.729 | 0.778 |
| cost | 0.594 | 0.649 |
| api_calls | 0.574 | 0.673 |
| cost_per_solved | 0.677 | 0.732 |

## Files

- `ab_test_cuped.ipynb`: the executed notebook. Every line of code has a comment.
- `figures/plot_a.png` … `figures/plot_l.png`: the notebook's twelve plots, saved by the notebook at 200 dpi.
- `requirements.txt`: pinned package versions.

## Run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace ab_test_cuped.ipynb
```

This needs internet access. `requirements.txt` pins the versions used for the run (Python 3.13): numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, pandas 3.0.5, matplotlib 3.11.2, scikit-learn 1.10.0 and xgboost 3.5.0. The run takes about 20 minutes on 4 CPU cores, mostly for the CUPAC models in the 2,000 simulated A/B tests and the 2,000 A/A tests.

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

SD is the spread of the estimate across splits (lower is better). The oracle is the Neyman SD with fixed population slopes. "Bias / MC SE" is the bias in Monte Carlo standard errors: beyond ±3 the bias is real, not noise.

**resolved** (ATE +0.028)

| Method | Bias | Bias / MC SE | SD | Oracle SD | 95% CI coverage | Power |
|---|---|---|---|---|---|---|
| naive | −0.0007 | −0.8 | 0.0389 | 0.0381 | 95.8% | 9.0% |
| ANCOVA-1 | −0.0002 | −0.4 | 0.0247 | 0.0238 | 96.9% | 13.3% |
| ANCOVA-12 | −0.0002 | −0.3 | 0.0224 | 0.0211 | 97.7% | 14.6% |
| CUPED-1 | −0.0003 | −0.5 | 0.0247 | 0.0238 | 97.0% | 13.2% |
| CUPED-12 | −0.0008 | −1.7 | **0.0218** | 0.0211 | 97.7% | 14.4% |
| Lin-1 | −0.0002 | −0.4 | 0.0248 | 0.0238 | 96.9% | 13.2% |
| Lin-12 | +0.0002 | +0.4 | 0.0224 | 0.0211 | 97.6% | 14.8% |
| CUPAC-GLM | −0.0003 | −0.7 | 0.0233 | – | 97.5% | 13.4% |
| CUPAC-XGB | −0.0003 | −0.6 | 0.0246 | – | 96.9% | 12.5% |
| CUPAC-RF | −0.0002 | −0.5 | 0.0224 | – | 97.4% | 14.0% |

**cost** (ATE +$0.251; power is 100% for every method)

| Method | Bias | Bias / MC SE | SD | Oracle SD | 95% CI coverage |
|---|---|---|---|---|---|
| naive | +0.0012 | +1.6 | 0.0340 | 0.0340 | 97.1% |
| ANCOVA-1 | +0.0004 | +0.8 | 0.0245 | 0.0243 | 98.2% |
| ANCOVA-12 | −0.0029 | **−5.7** | 0.0228 | 0.0220 | 98.4% |
| CUPED-1 | −0.0001 | −0.1 | 0.0245 | 0.0243 | 98.0% |
| CUPED-12 | −0.0088 | **−17.6** | 0.0225 | 0.0220 | 97.5% |
| Lin-1 | +0.0010 | +1.8 | 0.0246 | 0.0243 | 97.7% |
| Lin-12 | +0.0013 | +2.5 | 0.0235 | 0.0220 | 97.8% |
| CUPAC-GLM | +0.0008 | +1.4 | 0.0237 | – | 98.3% |
| CUPAC-XGB | +0.0009 | +1.6 | 0.0257 | – | 98.0% |
| CUPAC-RF | +0.0013 | +2.4 | 0.0238 | – | 98.3% |

**api_calls** (ATE +3.49; power is 99.3% for naive and 100% for the rest)

| Method | Bias | Bias / MC SE | SD | Oracle SD | 95% CI coverage |
|---|---|---|---|---|---|
| naive | +0.032 | +1.8 | 0.766 | 0.766 | 96.9% |
| ANCOVA-1 | +0.026 | +2.0 | 0.587 | 0.585 | 97.9% |
| ANCOVA-12 | −0.009 | −0.8 | 0.524 | 0.500 | 98.4% |
| CUPED-1 | +0.019 | +1.5 | 0.586 | 0.585 | 97.9% |
| CUPED-12 | −0.093 | **−8.1** | **0.513** | 0.500 | 98.3% |
| Lin-1 | +0.029 | +2.2 | 0.588 | 0.585 | 97.8% |
| Lin-12 | +0.016 | +1.4 | 0.531 | 0.500 | 98.0% |
| CUPAC-GLM | +0.027 | +2.2 | 0.542 | – | 98.1% |
| CUPAC-XGB | +0.020 | +1.6 | 0.577 | – | 97.7% |
| CUPAC-RF | +0.030 | +2.4 | 0.543 | – | 98.1% |

**cost_per_solved** (ATE +$0.334 per solved issue; power is 99.9% for naive and 100% for the rest)

| Method | Bias | Bias / MC SE | SD | Oracle SD | 95% CI coverage |
|---|---|---|---|---|---|
| naive | +0.0027 | +1.9 | 0.0644 | 0.0641 | 97.5% |
| ANCOVA-1 | +0.0009 | +0.9 | 0.0415 | 0.0414 | 98.3% |
| ANCOVA-12 | −0.0033 | **−4.0** | 0.0373 | 0.0361 | 98.8% |
| CUPED-1 | +0.0002 | +0.2 | 0.0415 | 0.0414 | 98.4% |
| CUPED-12 | −0.0113 | **−13.8** | **0.0366** | 0.0361 | 98.0% |
| Lin-1 | +0.0014 | +1.5 | 0.0416 | 0.0414 | 98.0% |
| Lin-12 | +0.0019 | +2.3 | 0.0380 | 0.0361 | 97.9% |
| CUPAC-GLM | +0.0018 | +2.0 | 0.0400 | – | 98.2% |
| CUPAC-XGB | +0.0011 | +1.1 | 0.0427 | – | 98.2% |
| CUPAC-RF | +0.0017 | +1.9 | 0.0391 | – | 98.3% |

**Does the arm-dependent U bias anything?** U uses each arm's own ratio, so it depends on the arm, while CUPED's θ and the CUPAC models are fit without D. The simulations show no extra bias from this: naive, CUPED-1, the three CUPACs and the 1-covariate regressions are all within 2 Monte Carlo SEs of the truth, and the delta-method oracle matches the simulated naive SD within 0.5%. The only clear biases are the same ones seen for the other metrics: CUPED-12 (−$0.011, from θ ignoring D) and a small one for ANCOVA-12 (−$0.003, 9% of its SD).

**How close is theory?** For the 1-covariate methods, the simulated SD is within 5% of the oracle (largest gap 4.1%, Lin-1 on resolved; under 0.5% for cost per solved issue). For the 12-covariate methods the gap is 2–7% (largest 7.0%, Lin-12 on cost): the oracle fixes 12 slopes at their population values, while each split must estimate them, so the oracle is only a lower bound there.

**CUPED-12's bias** matches the theory in the Theory section: −0.0927 for api_calls against the constant-effect approximation −ATE · 12/499 = −0.0840, −0.0088 for cost against −0.0060, and −0.0113 for cost per solved issue against −0.0080 (these effects vary more across tasks). ANCOVA-12 also has a small finite-sample bias for cost (−$0.003, 13% of its SD) and cost per solved issue (−$0.003, 9% of its SD). Lin-12 and all 1-covariate methods show no detectable bias.

### A/A test: false-positive rates (true effect = 0)

GPT-5.2 default effort is in both arms, on the same 2,000 splits. The coverage check above cannot show an SE that is too small, because effect heterogeneity makes the SEs conservative there. In an A/A test every task's effect is exactly 0, so that cushion is gone. A valid method rejects 5% of the time; the Monte Carlo SE of that rate is 0.49 percentage points.

Share of A/A tests with p < 0.05:

| Method | resolved | cost | api_calls | cost_per_solved |
|---|---|---|---|---|
| naive | 5.4% | 5.0% | 5.0% | 4.4% |
| ANCOVA-1 | 5.4% | 5.3% | 5.2% | 4.5% |
| ANCOVA-12 | 5.7% | 4.9% | 5.0% | 4.5% |
| CUPED-1 | 5.3% | 5.3% | 5.2% | 4.2% |
| CUPED-12 | 5.6% | 4.8% | 5.4% | 4.5% |
| Lin-1 | 5.4% | 5.4% | 5.2% | 4.6% |
| Lin-12 | 5.8% | 4.9% | 5.1% | 5.1% |
| CUPAC-GLM | 5.7% | 5.0% | 5.0% | 4.4% |
| CUPAC-XGB | 5.9% | 4.8% | 5.5% | 4.8% |
| CUPAC-RF | 5.5% | 4.8% | 5.1% | 4.8% |

**Every method holds its 5% size.** All 40 rates are within 2 Monte Carlo SEs of 5% (range 4.2–5.9%), including CUPAC and the 12-covariate methods, so their narrower CIs are not bought with false positives. Every method's average estimate is within 2 Monte Carlo SEs of 0. CUPED-12 is unbiased here: its bias in the A/B test comes from the treatment effect leaking into θ, and in an A/A test there is no effect to leak. The p-values are also close to uniform (figure l). For `resolved`, naive p-values come in discrete steps because the outcome is 0/1, so a uniformity test on them is not meaningful.

### The single simulated A/B test (split 0)

| Method | resolved est [95% CI] | p | cost est [95% CI] | p | api_calls est [95% CI] | p |
|---|---|---|---|---|---|---|
| truth (realized ATE) | 0.028 | | 0.251 | | 3.49 | |
| naive | 0.044 [−0.037, 0.125] | 0.288 | 0.240 [0.163, 0.317] | 1.9e-09 | 3.17 [1.53, 4.81] | 1.7e-04 |
| ANCOVA-1 | 0.037 [−0.019, 0.093] | 0.200 | 0.277 [0.214, 0.340] | 5.6e-18 | 4.08 [2.74, 5.42] | 2.5e-09 |
| ANCOVA-12 | 0.043 [−0.012, 0.098] | 0.127 | 0.271 [0.212, 0.331] | 3.2e-19 | 4.19 [2.96, 5.41] | 2.4e-11 |
| CUPED-1 | 0.037 [−0.020, 0.093] | 0.200 | 0.276 [0.214, 0.338] | 5.9e-17 | 4.06 [2.73, 5.38] | 3.4e-09 |
| CUPED-12 | 0.042 [−0.011, 0.095] | 0.119 | 0.264 [0.206, 0.322] | 1.3e-17 | 4.11 [2.92, 5.30] | 3.4e-11 |
| Lin-1 | 0.037 [−0.019, 0.093] | 0.200 | 0.278 [0.215, 0.340] | 2.7e-18 | 4.09 [2.74, 5.45] | 2.9e-09 |
| Lin-12 | 0.046 [−0.009, 0.101] | 0.104 | 0.277 [0.216, 0.338] | 5.5e-19 | 4.17 [2.91, 5.44] | 1.0e-10 |
| CUPAC-GLM | 0.040 [−0.017, 0.096] | 0.166 | 0.276 [0.215, 0.336] | 1.1e-17 | 4.11 [2.86, 5.35] | 2.4e-10 |
| CUPAC-XGB | 0.028 [−0.031, 0.086] | 0.351 | 0.260 [0.194, 0.326] | 7.7e-14 | 3.89 [2.61, 5.18] | 5.3e-09 |
| CUPAC-RF | 0.036 [−0.019, 0.090] | 0.199 | 0.285 [0.226, 0.345] | 4.8e-19 | 3.96 [2.72, 5.21] | 9.7e-10 |

Cost per solved issue on the same split (truth +$0.334):

| Method | est [95% CI] | p |
|---|---|---|
| naive | 0.311 [0.165, 0.458] | 3.6e-05 |
| ANCOVA-1 | 0.365 [0.256, 0.474] | 5.5e-11 |
| ANCOVA-12 | 0.364 [0.262, 0.465] | 2.3e-12 |
| CUPED-1 | 0.364 [0.256, 0.472] | 1.3e-10 |
| CUPED-12 | 0.355 [0.256, 0.454] | 9.1e-12 |
| Lin-1 | 0.366 [0.259, 0.473] | 2.2e-11 |
| Lin-12 | 0.366 [0.266, 0.466] | 7.2e-13 |
| CUPAC-GLM | 0.357 [0.253, 0.461] | 5.8e-11 |
| CUPAC-XGB | 0.360 [0.250, 0.471] | 4.2e-10 |
| CUPAC-RF | 0.362 [0.258, 0.466] | 2.6e-11 |

For every method, Bonferroni and BH across the 4 metrics reject for cost, api_calls and cost per solved issue, and not for resolved.

**Asserts passed:**
- All files have the same 500 task IDs, and there are 12 auxiliary runs.
- Net solved flips equal ATE × 500.
- The cost-per-solved truth (mean of the linearized outcomes) equals R(v2) − R(v1) computed directly from totals.
- Naive and all 1-covariate methods (including the three CUPACs): unbiased within 3 Monte Carlo SEs. Where an oracle exists, the simulated SD is within 5% of it.
- 12-covariate methods: the simulated SD is above the oracle, as it must be with estimated slopes. Their gaps and biases are reported above, not asserted away.
- CUPED-k and ANCOVA-k estimates correlate above 0.99 across splits, for k = 1 and 12.
- A/A test: every method's average estimate is within 3 Monte Carlo SEs of 0 (swapping the arms flips every estimate, so all are centered on 0), and the naive Welch test's false-positive rate is within 3 Monte Carlo SEs of 5% for all 4 metrics.
- On the single split, τ̂_CUPED = ΔY − ΔXᵀθ and τ̂_ANCOVA = ΔY − ΔXᵀβ̂ hold exactly for 1 and 12 covariates.

## Plots

<p align="center">
  <img src="figures/plot_a.png" width="100%" alt="(a) Per-task effect on cost (USD)">
</p>
<p align="center"><b>(a)</b> Per-task effect of high effort on cost, with the realized ATE marked.</p>
</br></br>
<p align="center">
  <img src="figures/plot_b.png" width="100%" alt="(b) Effect on solve rate by task difficulty">
</p>
<p align="center"><b>(b)</b> Effect on solve rate in each difficulty group, with 95% CIs, against the overall realized ATE.</p>
</br></br>
<p align="center">
  <img src="figures/plot_c.png" width="100%" alt="(c) Spread of solve-rate estimates over 2,000 A/B splits">
</p>
<p align="center"><b>(c)</b> SD of the solve-rate estimate for each of the 10 methods over the 2,000 simulated A/B tests, with the oracle Neyman SD marked where one exists.</p>
</br></br>
<p align="center">
  <img src="figures/plot_d.png" width="100%" alt="(d) Power vs tasks per version">
</p>
<p align="center"><b>(d)</b> Power of the 10 methods (12-covariate versions dashed) to detect the +2.8-point gain vs tasks per version. Power is P(95% CI excludes 0), computed from each method's simulated SD and its average CI half-width, both scaled by 1/√(tasks). At 250 tasks it matches the simulated power within Monte Carlo error (asserted). This is a <b>superpopulation approximation</b>: the benchmark has only 500 tasks, so the curve beyond 250 per version assumes new tasks drawn from the same distribution.</p>
</br></br>

<p align="center">
  <img src="figures/plot_e.png" width="100%" alt="(e) Distribution of the estimate over 2,000 A/B splits">
</p>
<p align="center"><b>(e)</b> Distribution of each method's estimate over the 2,000 simulated tests, with the realized ATE dashed. Adjustment narrows every box. CUPED-12's median sits visibly left of the truth for cost, api_calls and cost per solved issue.</p>
</br></br>
<p align="center">
  <img src="figures/plot_f.png" width="100%" alt="(f) Precision gain over naive">
</p>
<p align="center"><b>(f)</b> Variance removed relative to naive, and the same gain read as a sample-size multiplier (right axis): for resolved, naive needs about 3 times as many tasks to match ANCOVA-12.</p>
</br></br>
<p align="center">
  <img src="figures/plot_g.png" width="100%" alt="(g) Bias with 3 Monte Carlo SE">
</p>
<p align="center"><b>(g)</b> Bias ± 3 Monte Carlo SEs, the threshold used in the asserts. Only CUPED-12 (cost, api_calls, cost per solved issue) and ANCOVA-12 (cost, cost per solved issue) clearly miss zero.</p>
</br></br>
<p align="center">
  <img src="figures/plot_h.png" width="100%" alt="(h) CI coverage vs CI width">
</p>
<p align="center"><b>(h)</b> 95% CI coverage against average CI width. Every method is at or above the nominal band (Welch and HC2 SEs are conservative here), and the 12-covariate methods give the narrowest intervals.</p>
</br></br>
<p align="center">
  <img src="figures/plot_i.png" width="100%" alt="(i) 1 vs 12 covariates">
</p>
<p align="center"><b>(i)</b> SD relative to naive when going from the averaged covariate to all 12 runs, for ANCOVA, CUPED and Lin. Dotted lines show the three CUPACs, which always use all 12 runs.</p>
</br></br>
<p align="center">
  <img src="figures/plot_j.png" width="100%" alt="(j) Covariate strength">
</p>
<p align="center"><b>(j)</b> Correlation with Y of each auxiliary run alone, their average, and their best linear combination (in-sample). Single runs range from about 0.1 to 0.7; combining them is what makes the covariates strong.</p>
</br></br>
<p align="center">
  <img src="figures/plot_k.png" width="100%" alt="(k) A/A false-positive rates">
</p>
<p align="center"><b>(k)</b> A/A test: each method's false-positive rate at α = 0.05, with the nominal 5% and a ±3 Monte Carlo SE band. Every method is inside the band for all four metrics.</p>
</br></br>
<p align="center">
  <img src="figures/plot_l.png" width="100%" alt="(l) A/A p-value calibration">
</p>
<p align="center"><b>(l)</b> A/A test: share of tests with p < α against α. Lines on the diagonal mean exactly calibrated p-values. The naive line for resolved is a staircase because that outcome is 0/1.</p>
</br></br>
## Takeaways

- **Adjustment pays.** Every method except CUPED-12 centers on or very near the realized ATE, and every adjusted method is much tighter than naive: CUPED-1's SD is 24–37% smaller.
- **12 covariates beat 1.** Giving each auxiliary run its own slope cuts ANCOVA's SD a further 7–11% (resolved 0.0224 vs 0.0247, api_calls 0.524 vs 0.587).
- **Use regression, not CUPED, with many covariates.** CUPED-12 has the smallest SD but a real bias (−0.093 calls, −$0.009 cost, −$0.011 per solved issue), because its θ ignores D. ANCOVA-12 gets almost the same precision without that bias. Lin-12 is slightly noisier than ANCOVA-12 here: with a 50/50 split and similar slopes in both arms, its 12 extra slopes only add noise.
- **CUPAC does not beat linear regression here.** The best CUPAC (random forest) matches ANCOVA-12 on resolved and is about 4–5% noisier on cost, api_calls and cost per solved issue. XGBoost is the weakest: about as noisy as CUPED-1, and worse for cost and cost per solved issue. With 500 tasks and 12 similar, roughly linear features, there is little nonlinearity for trees to find, and cross-fitting trains each model on only 250 tasks.
- **No method trades validity for precision.** In the A/A test every method, including CUPAC and the 12-covariate methods, rejects 4.2–5.9% of the time at α = 0.05.
- **The Welch CI is conservative.** Coverage runs 96–99%, not 95%. Welch's SE ignores the −S_τ²/N term, which can only be estimated when both potential outcomes are observed, as they are here.
- **The quality gain is small relative to noise.** Even the best method detects the +2.8-point gain only about 15% of the time with 250 tasks per arm. The cost and cost-per-solved effects are detected in 100% of tests.
- **High effort nearly doubles the cost per solved issue** ($0.39 → $0.72). Each extra solved issue costs $8.95 net, and every method detects the increase.
- **For a real eval, use the paired design.** When both versions can run on every task, compare them on the same tasks. That removes the task-difficulty noise that covariates only partly remove.

## Caveats

- **Realized vs expected effect.** There is one run per task per version and agent runs are stochastic, so the realized ATE and the 2×2 flips include run-to-run noise. The expected effect of high effort would need repeated runs per task.
- **Simulated assignment.** The A/B tests are simulated random assignments on the fixed 500-task benchmark, not a live deployment experiment.
- The covariates average runs from different models. They work because task difficulty is shared across agents, and they stay valid because GPT-5.2's effort setting cannot affect other models' runs.
- The CUPAC models use default-like settings with no tuning, and only the 12 runs as features. Richer features, such as issue text, repository or patch size, could change the ranking.
- **Cost per solved issue** relies on the delta-method linearization, which is a first-order approximation; with 250 tasks per arm and solve rates near 70% it is accurate here (simulated and oracle SDs agree within 0.5% for naive).
- **12-covariate theory.** The fixed-slope oracle is only a lower bound for the 12-covariate methods, so their SD check is one-sided.
- **Power curve.** Panel (d) is a superpopulation approximation. An earlier version plugged the simulated SD into a standard t-test power formula, which assumes the test's SE equals that SD. Here the SE is larger (the Welch and HC2 SEs ignore the −S_τ²/N term, so the CIs are conservative), which overstated power at 250 tasks (11–25% vs the simulated 9–15%). The curve now uses each method's own CI cutoff, so it matches the simulations.
