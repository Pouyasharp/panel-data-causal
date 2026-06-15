"""
demo_01_fe_re_hausman.py — SCAFFOLD

A runnable demonstration of FE / RE / Hausman on a balanced panel.

What this file does:
1. Simulates a balanced panel with:
   - N=200 entities, T=10 periods
   - Entity fixed effect α_i ~ N(0, 1) CORRELATED with x_it
   - True β = 1.0 for x_it
2. Estimates three models:
   - Pooled OLS (biased — ignores α_i)
   - Fixed Effects (consistent — sweeps out α_i)
   - Random Effects (BIASED in this DGP because α_i is correlated
     with x_it)
3. Runs the Hausman test: H0 = RE is consistent
4. Reports the result: reject H0 → use FE

Output:
  - figures/demo_01_figure.png
  - console narrative

This is a SCAFFOLD demo. v0.2.0 will add:
  - Two-way FE (entity + time)
  - Arellano-Bond GMM (dynamic panels)
  - Mundlak correction
  - Hausman-Taylor estimator
  - Real-data demo on a marketing panel

Requires: numpy, pandas, matplotlib, scipy, linearmodels
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from linearmodels.panel import PanelOLS, RandomEffects
from pathlib import Path

RNG_SEED = 20260615
N_ENTITIES = 200
T_PERIODS = 10
TRUE_BETA = 1.0
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_01_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_panel(n_entities: int, t_periods: int, true_beta: float) -> pd.DataFrame:
    """
    Balanced panel DGP:
        α_i ~ N(0, 1)  (entity FE)
        x_it = γ * α_i + ε_it,  γ = 0.5  (x is CORRELATED with α)
        y_it = β * x_it + α_i + u_it
    OLS ignores α_i → OVB. FE demeaning → consistent. RE is biased
    because α_i is correlated with x_it.
    """
    rows = []
    for i in range(n_entities):
        alpha_i = rng.normal(0, 1)
        gamma = 0.5
        for t in range(t_periods):
            eps = rng.normal(0, 1)
            x = gamma * alpha_i + eps
            y = true_beta * x + alpha_i + rng.normal(0, 0.5)
            rows.append({"entity": i, "t": t, "y": y, "x": x, "alpha_true": alpha_i})
    return pd.DataFrame(rows)


def pooled_ols(df: pd.DataFrame) -> float:
    """OLS of y on x (ignoring entity FEs) — biased by OVB."""
    import statsmodels.api as sm
    X = sm.add_constant(df[["x"]].astype(float))
    y = df["y"].astype(float)
    fit = sm.OLS(y, X).fit()
    return float(fit.params["x"])


def fixed_effects(df: pd.DataFrame) -> float:
    """FE estimator: within-transformation."""
    panel = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fit = PanelOLS(panel["y"], panel[["x"]], entity_effects=True).fit()
    return float(fit.params["x"])


def random_effects(df: pd.DataFrame) -> float:
    """RE estimator: GLS that treats α_i as random. BIASED when α_i is correlated with x."""
    panel = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fit = RandomEffects(panel["y"], panel[["x"]]).fit()
    return float(fit.params["x"])


def hausman_test(fe_coef: np.ndarray, fe_cov: np.ndarray, re_coef: np.ndarray, re_cov: np.ndarray) -> tuple[float, float]:
    """
    Hausman (1978) test:
        H = (β_FE - β_RE)' [V_FE - V_RE]^{-1} (β_FE - β_RE) ~ chi²(K)
    """
    diff = fe_coef - re_coef
    var_diff = fe_cov - re_cov
    try:
        inv_var = np.linalg.inv(var_diff)
        h = float(diff.T @ inv_var @ diff)
    except np.linalg.LinAlgError:
        h = float("nan")
    p = 1 - stats.chi2.cdf(h, df=len(diff)) if not np.isnan(h) else float("nan")
    return h, p


def main() -> None:
    print("=" * 72)
    print("DEMO 01 (SCAFFOLD): Panel data — Pooled OLS, FE, RE, Hausman test")
    print("=" * 72)

    print(f"\n[1] Simulating balanced panel (N={N_ENTITIES}, T={T_PERIODS})")
    print(f"  True β = {TRUE_BETA}")
    print(f"  α_i ~ N(0,1), x_it = 0.5*α_i + ε  (α correlated with x → RE is biased)")
    df = simulate_panel(N_ENTITIES, T_PERIODS, TRUE_BETA)
    print(f"  Generated {len(df):,} rows")
    print(f"  Correlation(x, α_true) = {df[['x', 'alpha_true']].corr().iloc[0, 1]:.3f}  (positive → RE is biased)")

    print("\n[2] Pooled OLS (ignores entity FEs) — biased by OVB")
    ols_coef = pooled_ols(df)
    print(f"  β̂_OLS = {ols_coef:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {ols_coef - TRUE_BETA:+.4f}")

    print("\n[3] Fixed Effects (within-transformation) — consistent")
    fe_coef_val = fixed_effects(df)
    print(f"  β̂_FE = {fe_coef_val:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {fe_coef_val - TRUE_BETA:+.4f}")

    print("\n[4] Random Effects (GLS treating α_i as random) — biased in this DGP")
    re_coef_val = random_effects(df)
    print(f"  β̂_RE = {re_coef_val:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {re_coef_val - TRUE_BETA:+.4f}")

    print("\n[5] Hausman test: H0 = RE is consistent (α_i uncorrelated with x)")
    panel = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fe_fit = PanelOLS(panel["y"], panel[["x"]], entity_effects=True).fit()
    re_fit = RandomEffects(panel["y"], panel[["x"]]).fit()
    fe_coef = np.array([fe_fit.params["x"]])
    re_coef = np.array([re_fit.params["x"]])
    fe_cov = np.array([[fe_fit.cov["x"]["x"]]])
    re_cov = np.array([[re_fit.cov["x"]["x"]]])
    h, p = hausman_test(fe_coef, fe_cov, re_coef, re_cov)
    print(f"  H statistic: {h:.3f}  (chi²(1) under H0)")
    print(f"  p-value:     {p:.4g}")
    if p < 0.05:
        print("  ✓ Reject H0 — RE is inconsistent. USE FIXED EFFECTS.")
    else:
        print("  Fail to reject H0 — RE is consistent. RE is more efficient.")

    print("\n[6] WHAT'S NEXT (v0.2.0+)")
    print("  ⟳ Two-way FE (entity + time fixed effects)")
    print("  ⟳ Arellano-Bond GMM (dynamic panels with lagged y)")
    print("  ⟳ Mundlak correction (test of RE assumption in a RE model)")
    print("  ⟳ Hausman-Taylor estimator (panel with time-invariant regressors)")
    print("  ⟳ Real-data demo on a marketing panel")

    # ---- Figure ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel A: bias comparison
    ax = axes[0]
    methods = ["Pooled OLS\n(ignores α)", "Random Effects\n(α random)", "Fixed Effects\n(within)"]
    estimates = [ols_coef, re_coef_val, fe_coef_val]
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(TRUE_BETA, color="black", linestyle="--", linewidth=1.5, label=f"True β = {TRUE_BETA}")
    for i, (est, c) in enumerate(zip(estimates, colors)):
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f}",
                va="center", ha="left" if est > 0 else "right", fontsize=11, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("β̂")
    ax.set_title("Bias comparison: OLS, RE, FE", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="x")

    # Panel B: scatter of one entity's y vs x
    ax = axes[1]
    # Pick a few entities
    sample_entities = rng.choice(N_ENTITIES, size=20, replace=False)
    sub = df[df["entity"].isin(sample_entities)]
    for ent in sample_entities[:5]:
        sub_e = sub[sub["entity"] == ent].sort_values("t")
        ax.plot(sub_e["x"], sub_e["y"], "o-", alpha=0.5, linewidth=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Sample panel: 5 entities' (x, y) trajectories", fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[7] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. Pooled OLS is biased when unobserved α_i is correlated with x")
    print("  2. Fixed Effects (within-transformation) sweeps out α_i — consistent")
    print("  3. Random Effects is more efficient IF α_i is uncorrelated with x")
    print("  4. The Hausman test checks the RE assumption; reject → use FE")
    print("  5. FE cannot estimate the effect of time-invariant regressors")
    print("  6. Dynamic panels need Arellano-Bond GMM (not in this scaffold yet)")
    print("  ⟳ v0.2.0 will cover two-way FE, Arellano-Bond, Mundlak, Hausman-Taylor")
    print("=" * 72)


if __name__ == "__main__":
    main()
