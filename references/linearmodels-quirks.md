# linearmodels — API Quirks for Panel Data

A living bank of the gotchas that bite when you use `linearmodels`
for panel data (FE, RE, Hausman, dynamic panels, HT).

---

## 1. The `PanelOLS` constructor requires a 2-level MultiIndex

```python
# WRONG — single-index DataFrame
fit = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True).fit()

# RIGHT — 2-level index (entity, time)
panel = df.set_index(["entity", "t"])
fit = PanelOLS(panel["y"], panel[["x1", "x2"]], entity_effects=True).fit()
```

**Order matters:** the first level is `entity`, the second is `time`.
If you swap them, the SE clustering will be wrong.

---

## 2. `entity_effects=True` and `time_effects=True` are SEPARATE flags

```python
# One-way FE (entity only)
fit = PanelOLS(panel["y"], panel[["x"]], entity_effects=True).fit()

# Two-way FE (entity + time)
fit = PanelOLS(panel["y"], panel[["x"]], entity_effects=True, time_effects=True).fit()
```

**Common error:** setting `time_effects=True` but forgetting
`entity_effects=True`. This gives you time FE only (which is
unusual — most applications want both).

---

## 3. Cluster-robust SE: `cov_type="clustered", cluster_entity=True`

```python
fit = PanelOLS(panel["y"], panel[["x"]],
               entity_effects=True).fit(
    cov_type="clustered", cluster_entity=True)
```

**Two-way clustering:** add `cluster_time=True` for time-clustered
SE in addition to entity-clustered SE. Use this if you have
within-period correlation across entities.

**If N (number of clusters) is small (<30):** the cluster-robust
SE is BIASED downward. Use a wild cluster bootstrap instead (not
built into `linearmodels` — use `R` `fwildclusterboot`).

---

## 4. `RandomEffects` requires a balanced panel (or NA values)

```python
fit = RandomEffects(panel["y"], panel[["x"]]).fit()
```

**For unbalanced panels:** `linearmodels` handles NA values
gracefully (drops them), but the GLS estimator is no longer
guaranteed to be efficient. The default in `statsmodels` is to
drop NAs.

---

## 5. The `Arellano-Bond` is NOT in `linearmodels` (officially)

The `linearmodels` package has `ArellanoBond` as an experimental
feature, but the API is unstable and the implementation is
incomplete. For production, use:
- `R` `plm::pgmm` (the gold standard)
- Python `pydynpd` (a faithful port)

**Demo 03** demonstrates the bias and discusses the AB estimator
without actually running the GMM.

---

## 6. The Hausman test is not built-in

You compute it manually:
```python
import numpy as np
from scipy import stats

# β̂_FE and β̂_RE from the two estimators
# V̂_FE and V̂_RE are the variance-covariance matrices
diff = beta_fe - beta_re
var_diff = cov_fe - cov_re
try:
    H = float(diff.T @ np.linalg.inv(var_diff) @ diff)
    p = 1 - stats.chi2.cdf(H, df=len(diff))
except np.linalg.LinAlgError:
    H = float("nan")
    p = float("nan")
```

**In `R`:** `plm::phtest(fe_model, re_model)` does it for you.

---

## 7. The Mundlak correction is NOT built-in

You add the entity-means manually:
```python
df["x_mean"] = df.groupby("entity")["x"].transform("mean")
panel = df.set_index(["entity", "t"])
fit = RandomEffects(panel["y"], panel[["x", "x_mean"]]).fit()
print(fit.params["x_mean"])  # the Mundlak coefficient
print(fit.pvalues["x_mean"])  # the test of γ = 0
```

**In `R`:** `plm::plm(..., model="random", effect="individual")`
with the `mundlak` option.

---

## 8. Hausman-Taylor is NOT built-in

You implement it manually via 2SLS with the within-transformed
time-varying variables as instruments:
```python
df["x2_tilde"] = df["x2"] - df.groupby("entity")["x2"].transform("mean")
from linearmodels.iv import IV2SLS
fit = IV2SLS(df["y"],
             exog=df[["x1", "x2", "z1"]],
             endog=df[["z2"]],
             instruments=df[["x2_tilde"]]).fit()
```

**In `R`:** `plm::plm(..., model="ht")`.

---

## 9. The `LinearmodelsWarnings` flag

By default, `linearmodels` raises warnings when:
- The panel is unbalanced
- The SE is missing
- The estimator didn't converge

You can suppress them:
```python
import warnings
from linearmodels.panel import PanelOLS
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = PanelOLS(panel["y"], panel[["x"]], entity_effects=True).fit()
```

**Don't silence warnings in production code** — fix the underlying
issue (often: unbalanced panel, missing data, convergence problem).

---

## 10. `fit.std_errors` vs `fit.bse` vs `fit.cov`

```python
fit = PanelOLS(...).fit()
fit.params         # the coefficients
fit.std_errors     # SE for each coefficient
fit.bse            # alias for std_errors
fit.cov            # variance-covariance matrix
fit.tstats         # t-statistics
fit.pvalues        # p-values
fit.conf_int()     # 95% confidence intervals
```

The `std_errors` and `bse` are the same. `cov` is the full
variance-covariance matrix (needed for the Hausman test and for
Wald tests of joint hypotheses).

---

*Last updated: 2026-06-15*
