# Panel Data — A PhD-Level Deep Dive (Scaffold)

> **Scaffold / outline version (v0.1.0).** A planned PhD-depth
> treatment of panel-data methods. Sections marked `⟳ TBD` are
> to-be-developed in v0.2.0+.
>
> Standalone deep-dive of the panel-data half of Stage 4 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum. (The IV / DiD / RDD / PSM / DML half is in
> [`causal-inference`](https://github.com/Pouyasharp/causal-inference).)

---

## §0 — Meta, learning outcomes, and tool stack

### 0.1 What you should be able to do at the end

By the end, you can:

1. **Choose between pooled OLS, fixed effects, and random effects**
   for a panel dataset, and defend the choice with a Hausman test.
2. **Estimate a two-way fixed effects** model (entity + time) and
   cluster-robust standard errors at the entity level.
3. **Handle unbalanced panels** with missing observations and
   panel attrition.
4. **Estimate dynamic panel models** with the Arellano-Bond GMM
   estimator for autoregressive terms.
5. **Use the Hausman-Taylor estimator** for panels with
   time-varying and time-invariant endogenous regressors.
6. **Apply the Mundlak correction** as a bridge between FE and RE.

### 0.2 Tool stack

| Layer | Python | R | Stata |
|---|---|---|---|
| Pooled OLS | `statsmodels` (with entity dummies) | `plm::plm` | `regress` |
| Fixed effects | `linearmodels.panel.PanelOLS(entity_effects=True)` | `plm::plm(model="within")` | `xtreg, fe` |
| Random effects | `linearmodels.panel.RandomEffects` | `plm::plm(model="random")` | `xtreg, re` |
| Hausman test | `linearmodels` (manual) or `scipy.stats.chi2` | `plm::phtest` | `hausman` |
| Two-way FE | `PanelOLS(entity_effects=True, time_effects=True)` | `plm::plm(effect="twoways")` | `xtreg, fe i.entity i.time` |
| Cluster-robust SE | `cov_type="clustered", cluster_entity=True` | `plm::coeftest(vcov=vcovHC)` | `xtreg, fe vce(cluster id)` |
| Arellano-Bond | `linearmodels.panel.ArellanoBond` | `plm::pgmm` | `xtabond` |
| Hausman-Taylor | (manual with `linearmodels`) | `plm::plm(model="ht")` | `xthdidregress` |
| Mundlak | (add group means to RE) | `plm::plm(model="random", effect="individual")` with `mundlak` | `xtreg, re` + means |

---

## §1 — Why panel data is special ⟳ TBD

Cross-sectional data: one observation per unit. Time-series data:
one observation per period. **Panel data:** both dimensions, N units
× T periods.

**Why panel:**
1. **More variation** — within-unit (over time) AND between-unit.
2. **Control for unobserved heterogeneity** — entity FE sweeps out
   time-invariant unit characteristics.
3. **Dynamic relationships** — lagged dependent variables are
   identified within entity.
4. **Larger N, smaller T** typical — different asymptotics than TS.

**To be developed:** the bias-variance tradeoff of FE vs RE, with
worked examples.

---

## §2 — Fixed effects ⟳ TBD

The within-transformation: `ỹ_it = y_it − ȳ_i` where `ȳ_i` is the
entity mean. The resulting regression is the within estimator.

**Key properties:**
- Consistent for the structural parameters even if `α_i` is
  correlated with `x_it` (the famous FE-as-control-for-unobservables
  argument).
- **Cannot estimate the effect of time-invariant regressors** — they
  are absorbed by the demeaning.
- **Nickell bias** for dynamic panels (y_{i,t-1} on the right) —
  the within-transformation creates correlation between the
  transformed regressor and the transformed error.
- Cluster-robust SE at the entity level is the default.

**To be developed:** the two-way FE estimator (entity + time FEs)
and the Goodman-Bacon decomposition (see causal-inference §2.2).

---

## §3 — Random effects ⟳ TBD

The GLS estimator that treats the unit effect as random:
`y_it = x'_it β + α_i + ε_it`, with `α_i ~ iid(0, σ²_α)`,
`ε_it ~ iid(0, σ²_ε)`.

**Key properties:**
- More efficient than FE *if* `α_i` is uncorrelated with `x_it`
  (the "RE assumption").
- Can estimate the effect of time-invariant regressors.
- Biased if the RE assumption fails.

**To be developed:** the GLS transformation, the σ²_α / σ²_ε
tradeoff, and when RE is preferred over FE.

---

## §4 — Hausman test ⟳ TBD

`H_0: RE is consistent (no correlation between α_i and x_it)`
`H_1: RE is inconsistent (FE is the only consistent estimator)`

The Hausman (1978) test statistic:
`H = (β̂_FE − β̂_RE)' [V̂_FE − V̂_RE]⁻¹ (β̂_FE − β̂_RE)  ~  χ²(K)`

Reject H_0 → use FE. Fail to reject → RE is fine (more efficient).

**Caveats:**
- The test has low power against many alternatives.
- A robust version (Mundlak 1978, Wooldridge 2010) uses the
  difference between the within and between estimators.

**To be developed:** a demo on synthetic panel data.

---

## §5 — Two-way fixed effects ⟳ TBD

Add time FEs to the entity FEs:
`y_it = x'_it β + α_i + γ_t + ε_it`

`γ_t` controls for shocks that affect all units equally at time t
(common macro shocks, seasonal effects). With time FEs, the
cluster-robust SE should also cluster on time (two-way clustering)
if the time-series correlation is non-trivial.

---

## §6 — Dynamic panels and Arellano-Bond ⟳ TBD

The within transformation of `y_{i,t-1}` is biased (Nickell 1981):
`ỹ_{i,t-1} = y_{i,t-1} − ȳ_{i,-1}` where `ȳ_{i,-1}` is the
time-mean of `y`. This induces correlation between the transformed
regressor and the transformed error.

**Arellano-Bond (1991) GMM:**
- First-difference the equation: `Δy_it = Δx'_it β + Δα_i + Δε_it`,
  eliminating `α_i`.
- Use lagged levels as instruments for the first-differenced
  equation: `y_{i,t-2}, y_{i,t-3}, ...` are valid instruments
  (uncorrelated with `Δε_it` under the no-autocorrelation
  assumption).
- Stack the moment conditions and GMM-estimate.

**Arellano-Bover / Blundell-Bond (1998):** add the level equation
to the system, using lagged differences as instruments for the
levels. More efficient when the AR coefficient is close to 1.

**To be developed:** the GMM moment conditions, the Sargan-Hansen
J-test for instrument validity, and the AR(1)/AR(2) test for
residual autocorrelation.

---

## §7 — Hausman-Taylor and Mundlak ⟳ TBD

**Hausman-Taylor (1981):** the RE estimator extended to allow some
time-invariant regressors to be endogenous (correlated with
`α_i`). The model:
- `y_it = X1'_it β1 + X2'_it β2 + Z1_i γ1 + Z2_i γ2 + α_i + ε_it`
- Where `X1, Z1` are exogenous (uncorrelated with `α_i`) and
  `X2, Z2` are endogenous.
- HT uses the *within* transformation of the endogenous variables
  as instruments for `Z2_i`.

**Mundlak (1978) correction:** add the entity-means of the
time-varying regressors to a RE model. The coefficient on the
entity-mean is a test of the RE assumption. If it's significant,
use FE.

**To be developed:** worked examples.

---

## §8 — Self-assessment rubric (8 items) ⟳ TBD

1. You can write down the within-transformation and explain why it
   identifies β even when α_i is correlated with x_it.
2. You can run a Hausman test and report the result.
3. You can estimate a two-way FE model with cluster-robust SE.
4. You can explain Nickell bias and when Arellano-Bond is needed.
5. You can run an Arellano-Bond GMM estimator and report the
   Sargan test.
6. You can run a Mundlak-corrected RE and interpret the test.
7. You can defend the choice of FE vs RE vs Arellano-Bond for a
   given panel.
8. You can handle unbalanced panels and panel attrition.

---

## §9 — Reading list (planned)

1. Wooldridge (2010), *Econometric Analysis of Cross-Section and
   Panel Data*, 2nd ed. — chapters 10, 11 — the canonical text
2. Arellano (2003), *Panel Data Econometrics* — the modern text
3. Mundlak (1978), "On the pooling of time series and cross
   section data", *Econometrica* — the Mundlak correction
4. Hausman & Taylor (1981), "Panel data and unobservable
   individual effects", *Econometrica* — the HT estimator
5. Arellano & Bond (1991), "Some tests of specification for panel
   data: Monte Carlo evidence and an application to employment
   equations", *Review of Economic Studies*
6. Blundell & Bond (1998), "Initial conditions and moment
   restrictions in dynamic panel data models", *Journal of
   Econometrics* — the system GMM
7. Nickell (1981), "Biases in dynamic models with fixed effects",
   *Econometrica* — the original Nickell bias paper
8. Roodman (2009), "How to do xtabond2: An introduction to
   difference and system GMM in Stata", *Stata Journal* — the
   practical guide
9. Cameron & Trivedi (2005), *Microeconometrics* — chapter 21 on
   panel data

---

## §10 — Refinement log

- v0.1.0 (2026-06-15): SCAFFOLD. 1 working demo
  (`demo_01_fe_re_hausman.py`) shipped. Sections 1-7 are outlines
  with `⟳ TBD` markers. 9-paper reading list (subject to expansion).

---

*Last updated: 2026-06-15 · v0.1.0 (scaffold)*
