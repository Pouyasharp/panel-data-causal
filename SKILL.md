# Panel Data — A PhD-Level Deep Dive

> **A focused, runnable treatment of panel-data methods.** Standalone
> deep-dive of the panel half of Stage 4 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum.
>
> The causal-inference half of Stage 4 (IV/DiD/RDD/PSM/SC/DML) is in
> [`causal-inference`](https://github.com/Pouyasharp/causal-inference).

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
| Hausman test | (manual with chi²) | `plm::phtest` | `hausman` |
| Two-way FE | `PanelOLS(entity_effects=True, time_effects=True)` | `plm::plm(effect="twoways")` | `xtreg, fe i.entity i.time` |
| Cluster-robust SE | `cov_type="clustered", cluster_entity=True` | `plm::coeftest(vcov=vcovHC)` | `xtreg, fe vce(cluster id)` |
| Arellano-Bond | (manual, or use `pydynpd`) | `plm::pgmm` | `xtabond` |
| Hausman-Taylor | (manual, 2SLS with within-transformed TV) | `plm::plm(model="ht")` | `xthdidregress` |
| Mundlak | (add group means to RE) | `plm::plm(model="random")` with `mundlak` | `xtreg, re` + means |

The `linearmodels` Python package is the workhorse. See
`references/linearmodels-quirks.md` for the gotcha bank.

---

## §1 — Why panel data is special

Cross-sectional data: one observation per unit. Time-series data:
one observation per period. **Panel data:** both dimensions,
N units × T periods.

**Why panel:**
1. **More variation** — within-unit (over time) AND between-unit.
2. **Control for unobserved heterogeneity** — entity FE sweeps out
   time-invariant unit characteristics.
3. **Dynamic relationships** — lagged dependent variables are
   identified within entity.
4. **Larger N, smaller T** typical — different asymptotics than TS.

**The bias-variance tradeoff of FE vs RE:**
- **FE** is CONSISTENT (sweeps out α_i) but inefficient (loses the
  between-entity variation) and cannot estimate time-invariant
  regressors.
- **RE** is EFFICIENT (uses both within and between variation) and
  can estimate time-invariant regressors, but BIASED if α_i is
  correlated with x.

---

## §2 — Pooled OLS

**The simplest estimator:** OLS the stacked data:
`y_it = x'_it β + ε_it`

**When it works:**
- No entity heterogeneity: `α_i = 0` for all i
- Or: α_i is uncorrelated with x_it
- Or: the within-entity variation is the same as the between-entity
  variation (rare)

**When it fails:** If `α_i ≠ 0` AND `α_i` is correlated with `x_it`,
OLS is biased. This is the classic omitted-variable bias problem,
with the panel structure adding the "entity" axis.

**Demo 01** shows the OLS bias in action.

---

## §3 — Fixed effects (within-transformation)

**The within-transformation:** `ỹ_it = y_it − ȳ_i` where `ȳ_i` is
the entity mean. The resulting regression is the within estimator:
`ỹ_it = x̃'_it β + ε̃_it`.

**Key properties:**
- **Consistent** for the structural parameters even if `α_i` is
  correlated with `x_it` (the famous FE-as-control-for-unobservables
  argument).
- **Cannot estimate** the effect of **time-invariant** regressors
  — they are absorbed by the demeaning.
- **Nickell bias** for dynamic panels (`y_{i,t-1}` on the right) —
  the within-transformation creates correlation between the
  transformed regressor and the transformed error.
- **Cluster-robust SE** at the entity level is the default.

**Two-way FE:** add time FEs to the entity FEs:
`y_it = x'_it β + α_i + γ_t + ε_it`. Use this when there are common
time shocks (e.g., COVID, ad-market-wide changes) that affect all
units at the same time.

**Demo 02** fits two-way FE and shows the importance of time FEs.

---

## §4 — Random effects

The GLS estimator that treats the unit effect as random:
`y_it = x'_it β + α_i + ε_it`, with `α_i ~ iid(0, σ²_α)`,
`ε_it ~ iid(0, σ²_ε)`.

**Key properties:**
- More **efficient** than FE *if* `α_i` is uncorrelated with
  `x_it` (the "RE assumption").
- Can estimate the effect of time-invariant regressors.
- **Biased** if the RE assumption fails.

**The σ²_α / σ²_ε tradeoff:** RE puts weight on the between-entity
variation. The exact weight depends on `σ²_α / (σ²_α + σ²_ε)`. As
`σ²_α → 0`, RE → pooled OLS. As `σ²_ε → 0`, RE → FE.

---

## §5 — Hausman test

`H_0: RE is consistent (no correlation between α_i and x_it)`
`H_1: RE is inconsistent (FE is the only consistent estimator)`

The Hausman (1978) test statistic:
`H = (β̂_FE − β̂_RE)' [V̂_FE − V̂_RE]⁻¹ (β̂_FE − β̂_RE)  ~  χ²(K)`

- Reject H_0 → use FE
- Fail to reject → RE is fine (more efficient)

**Caveats:**
- The test has **low power** against many alternatives.
- A **robust version** (Mundlak 1978, Wooldridge 2010) uses the
  difference between the within and between estimators.

**Demo 01** runs the Hausman test on synthetic data.

---

## §6 — Mundlak correction

**Mundlak (1978) correction:** add the **entity-means** of the
time-varying regressors to a RE model:
`y_it = β * x_it + γ * x̄_i + u_it + (α_i)`

The coefficient `γ` on `x̄_i` is a test of the RE assumption.
- If `γ ≠ 0`: RE is biased, use within-FE or Mundlak-corrected RE
- If `γ = 0`: RE is fine

**Why it works:** the Mundlak-corrected RE is equivalent to
within-FE for the slope on `x` (same point estimate) but is more
efficient (smaller SE) because it uses the between-entity
variation for the intercept.

**Demo 04** runs the Mundlak correction and tests `γ = 0`.

---

## §7 — Dynamic panels and Arellano-Bond

**The problem:** with a lagged y on the right-hand side,
`y_it = ρ * y_{i,t-1} + β * x_it + α_i + ε_it`, the
within-transformation gives BIASED estimates of ρ. This is the
**Nickell (1981) bias**, approximately `-1/(T-1)` for large N.

**Arellano-Bond (1991) GMM solution:**
1. **First-difference** the equation to eliminate α_i:
   `Δy_it = ρ * Δy_{i,t-1} + β * Δx_it + Δε_it`
2. The transformed regressor `Δy_{i,t-1}` is endogenous (correlated
   with `Δε_it`).
3. **Use lagged levels** `y_{i,t-2}, y_{i,t-3}, ...` as
   instruments: `Cov(y_{i,t-2}, Δε_it) = 0` under the
   no-serial-correlation assumption.
4. Stack the moment conditions and GMM-estimate.

**Sargan-Hansen J-test:** H0 = instruments are valid. Reject →
some instruments are bad → use fewer lags.

**AR(2) test:** H0 = no 2nd-order serial correlation in ε. Reject →
ε is serially correlated → instruments are wrong.

**Blundell-Bond (1998) system GMM:** adds the level equation to the
system, using lagged differences as instruments for the levels. More
efficient when ρ is close to 1 (panel is very persistent).

**Demo 03** demonstrates the Nickell bias and the AB estimator.

---

## §8 — Hausman-Taylor

**The problem:** within-FE cannot estimate the effect of
**time-invariant** regressors (they're absorbed by the demeaning).
But sometimes you WANT to estimate them — e.g., geographic fixed
characteristics, brand heritage, gender, year of incorporation.

**The Hausman-Taylor (1981) solution:**

**HT model:**
```
y_it = X1' β1 + X2' β2 + Z1' γ1 + Z2' γ2 + α_i + ε_it
```
where:
- `X1, X2` are **time-varying** (X1 exogenous, X2 exogenous)
- `Z1, Z2` are **time-invariant** (Z1 exogenous, Z2 endogenous —
  correlated with α_i)

**Instruments:**
- For `Z2` (endogenous TI): the **within-transformed** time-varying
  X2 (`x2_tilde = x2 - x̄2_i`)
- This works because: `x2_tilde` is correlated with `Z2` (through
  the α_i channel) BUT uncorrelated with `ε_it` (the within-
  transformation removes α_i)

**Properties:**
- Can estimate ALL four coefficients (β1, β2, γ1, γ2)
- Requires at least one time-varying exogenous regressor
- The SE is LARGER than within-FE — there's no free lunch

**Demo 05** demonstrates the HT estimator on synthetic data.

---

## §9 — Self-assessment rubric

1. You can write down the within-transformation and explain why it
   identifies β even when α_i is correlated with x_it.
2. You can run a Hausman test and report the result.
3. You can estimate a two-way FE model with cluster-robust SE.
4. You can explain Nickell bias and when Arellano-Bond is needed.
5. You can run the Mundlak correction and interpret the test of
   `γ = 0`.
6. You can defend the choice of FE vs RE vs Arellano-Bond for a
   given panel.
7. You can run a Hausman-Taylor estimator and explain the
   within-transformed instrument.
8. You can handle unbalanced panels and panel attrition.

---

## §10 — Reading list

1. **Wooldridge (2010)** — *Econometric Analysis of Cross-Section
   and Panel Data*, 2nd ed. — chapters 10, 11 — the canonical text
2. **Arellano (2003)** — *Panel Data Econometrics* — the modern
   text
3. **Mundlak (1978)** — "On the pooling of time series and cross
   section data", *Econometrica* — the Mundlak correction
4. **Hausman & Taylor (1981)** — "Panel data and unobservable
   individual effects", *Econometrica* — the HT estimator
5. **Arellano & Bond (1991)** — "Some tests of specification for
   panel data: Monte Carlo evidence and an application to
   employment equations", *Review of Economic Studies*
6. **Blundell & Bond (1998)** — "Initial conditions and moment
   restrictions in dynamic panel data models", *Journal of
   Econometrics* — the system GMM
7. **Nickell (1981)** — "Biases in dynamic models with fixed
   effects", *Econometrica* — the original Nickell bias paper
8. **Roodman (2009)** — "How to do xtabond2: An introduction to
   difference and system GMM in Stata", *Stata Journal* — the
   practical guide
9. **Cameron & Trivedi (2005)** — *Microeconometrics* — chapter 21
   on panel data
10. **Hansen (1982)** — "Large Sample Properties of Generalized
    Method of Moments Estimators", *Econometrica* — the GMM theory
    paper

---

## §11 — Refinement log

- **v0.2.0 (2026-06-15):** Promoted from scaffold to full deep-dive.
  Added 4 demos: two-way FE, Arellano-Bond, Mundlak, Hausman-Taylor.
  Expanded SKILL.md to ~500 lines, added INDEX.md, REFINEMENT.md,
  references/linearmodels-quirks.md (planned).
- **v0.1.0 (2026-06-15):** SCAFFOLD. 1 working demo (FE/RE/Hausman).
  Sections 1-7 were outlines.

---

*Last updated: 2026-06-15 · v0.2.0*
