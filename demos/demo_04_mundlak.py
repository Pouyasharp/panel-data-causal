"""
demo_04_mundlak.py
==================

Mundlak (1978) correction: a bridge between FE and RE. Add the
ENTITY MEANS of the time-varying regressors to a RE model. The
coefficient on the entity-mean is a test of the RE assumption.

What this file does:
1. Simulates a panel with entity FE α_i correlated with x_it.
2. Estimates:
   - Within FE (consistent, the gold standard)
   - Mundlak-corrected RE (also consistent, and more efficient if the
     correction captures the α_i-x correlation)
3. Tests the Mundlak coefficient: if significant, RE is biased and
   the Mundlak correction is necessary.
4. Shows that the Mundlak-corrected RE matches the within-FE
   coefficient (with a smaller SE).

Output:
  - figures/demo_04_figure.png
  - console narrative

Requires: numpy, pandas, matplotlib, scipy, linearmodels
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS, RandomEffects
from scipy import stats
from pathlib import Path

RNG_SEED = 20260615
N_ENTITIES = 300
T_PERIODS = 12
TRUE_BETA = 1.0
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_04_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_panel(n_entities: int, t_periods: int, true_beta: float, corr_alpha_x: float = 0.5) -> pd.DataFrame:
    """
    Panel DGP with α_i correlated with x:
        α_i ~ N(0, 1)
        x_it = corr_alpha_x * α_i + ε_it
        y_it = β * x_it + α_i + u_it
    The corr_alpha_x controls the strength of the FE-RE issue.
    """
    rows = []
    for i in range(n_entities):
        alpha_i = rng.normal(0, 1)
        for t in range(t_periods):
            eps = rng.normal(0, 1)
            x = corr_alpha_x * alpha_i + eps
            y = true_beta * x + alpha_i + rng.normal(0, 0.5)
            rows.append({"entity": i, "t": t, "y": y, "x": x, "alpha_true": alpha_i})
    return pd.DataFrame(rows)


def add_entity_means(df: pd.DataFrame, x_col: str = "x") -> pd.DataFrame:
    """Add the entity-mean of x (the Mundlak variable)."""
    out = df.copy()
    out["x_mean"] = out.groupby("entity")[x_col].transform("mean")
    return out


def within_fe(df: pd.DataFrame) -> dict:
    """Within-FE estimator (the gold standard)."""
    sub = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fit = PanelOLS(sub["y"], sub[["x"]], entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
    return {"coef": float(fit.params["x"]), "se": float(fit.std_errors["x"])}


def re_naive(df: pd.DataFrame) -> dict:
    """Naive RE (GLS treating α_i as random) — BIASED if α_i correlated with x."""
    sub = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fit = RandomEffects(sub["y"], sub[["x"]]).fit(cov_type="clustered", cluster_entity=True)
    return {"coef": float(fit.params["x"]), "se": float(fit.std_errors["x"])}


def mundlak_re(df: pd.DataFrame) -> dict:
    """
    Mundlak-corrected RE:
        y_it = β * x_it + γ * x̄_i + u_it + (α_i)
    where x̄_i is the entity-mean of x. The γ coefficient tests
    the correlation between α_i and x. If γ ≠ 0, RE is biased and
    Mundlak is necessary.
    """
    df_aug = add_entity_means(df, "x")
    sub = df_aug[["entity", "t", "y", "x", "x_mean"]].astype(float).set_index(["entity", "t"])
    fit = RandomEffects(sub["y"], sub[["x", "x_mean"]]).fit(cov_type="clustered", cluster_entity=True)
    return {
        "beta": float(fit.params["x"]),
        "se_beta": float(fit.std_errors["x"]),
        "mundlak_coef": float(fit.params["x_mean"]),
        "se_mundlak": float(fit.std_errors["x_mean"]),
        "mundlak_t": float(fit.tstats["x_mean"]),
        "mundlak_p": float(fit.pvalues["x_mean"]),
    }


def main() -> None:
    print("=" * 72)
    print("DEMO 04: Mundlak correction — a test of the RE assumption in a RE model")
    print("=" * 72)

    print(f"\n[1] Simulating panel (N={N_ENTITIES}, T={T_PERIODS}) with α_i correlated with x")
    print(f"  true β = {TRUE_BETA}, corr(α, x) = 0.5")
    df = simulate_panel(N_ENTITIES, T_PERIODS, TRUE_BETA, corr_alpha_x=0.5)
    print(f"  Generated {len(df):,} rows")

    print("\n[2] WITHIN-FE (consistent) — the gold standard")
    res_fe = within_fe(df)
    print(f"  β̂_FE = {res_fe['coef']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_fe['coef'] - TRUE_BETA:+.4f}")

    print("\n[3] NAIVE RE (GLS treating α_i as random) — BIASED")
    res_re = re_naive(df)
    print(f"  β̂_RE = {res_re['coef']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_re['coef'] - TRUE_BETA:+.4f}")

    print("\n[4] MUNDLAK CORRECTION: add x̄_i (entity-mean of x) to the RE model")
    print(f"  Test: H0: γ = 0 (α_i uncorrelated with x)")
    res_mun = mundlak_re(df)
    print(f"  β̂_Mundlak:        {res_mun['beta']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_mun['beta'] - TRUE_BETA:+.4f}")
    print(f"  γ̂ (Mundlak coef): {res_mun['mundlak_coef']:+.4f}  SE: {res_mun['se_mundlak']:.4f}")
    print(f"  t-stat: {res_mun['mundlak_t']:+.3f}  p-value: {res_mun['mundlak_p']:.4g}")
    if res_mun["mundlak_p"] < 0.05:
        print(f"  ✓ Reject H0 — α_i is correlated with x. RE is biased. USE WITHIN-FE.")
    else:
        print(f"  Fail to reject H0 — RE assumption looks OK. Use RE.")

    print("\n[5] COMPARISON: MUNDLAK vs WITHIN-FE")
    print(f"  β̂_Mundlak = {res_mun['beta']:+.4f}  SE = {res_mun['se_beta']:.4f}")
    print(f"  β̂_FE      = {res_fe['coef']:+.4f}  SE = {res_fe['se']:.4f}")
    diff = abs(res_mun["beta"] - res_fe["coef"])
    if diff < 0.05:
        print(f"  ✓ Mundlak matches within-FE (diff = {diff:.4f}) — Mundlak is a valid alternative")
    else:
        print(f"  ✗ Mundlak does NOT match within-FE (diff = {diff:.4f}) — the correction is insufficient")
    if res_mun["se_beta"] < res_fe["se"]:
        print(f"  ✓ Mundlak has SMALLER SE than within-FE — more efficient")
    else:
        print(f"  (Mundlak SE is not smaller than within-FE in this DGP)")

    print("\n[6] WHAT THE MUNDLAK CORRECTION DOES")
    print(f"  Adding x̄_i (the entity-mean) to a RE model is EQUIVALENT to")
    print(f"  within-FE for the slope on x, but allows the INTERCEPT to vary.")
    print(f"  Interpretation:")
    print(f"    - β: the within-entity effect of x on y (same as within-FE)")
    print(f"    - γ: the between-entity effect of x̄_i on y_mean")
    print(f"  When γ ≠ 0, the intercept varies systematically with x̄_i — this")
    print(f"  is the same as saying α_i is correlated with x.")

    print("\n[7] WHEN TO USE MUNDLAK vs WITHIN-FE")
    print(f"  • Use WITHIN-FE if you only care about β (the within-entity effect)")
    print(f"  • Use MUNDLAK if you want to:")
    print(f"    - Test the RE assumption (test γ = 0)")
    print(f"    - Get a more efficient estimate (Mundlak has smaller SE)")
    print(f"    - Estimate the BETWEEN effect separately (γ)")
    print(f"  • Use BOTH and compare — if the results agree, the choice is moot")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Panel A: coefficient comparison
    ax = axes[0, 0]
    methods = ["Naive RE\n(biased)", "Within-FE\n(consistent)", "Mundlak-corrected RE\n(consistent)"]
    estimates = [res_re["coef"], res_fe["coef"], res_mun["beta"]]
    ses = [res_re["se"], res_fe["se"], res_mun["se_beta"]]
    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(TRUE_BETA, color="black", linestyle="--", linewidth=1.5, label=f"True β = {TRUE_BETA}")
    for i, (est, se, c) in enumerate(zip(estimates, ses, colors)):
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f}±{se:.3f}",
                va="center", ha="left" if est > 0 else "right", fontsize=9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("β̂")
    ax.set_title("Coefficient comparison", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="x")

    # Panel B: SE comparison
    ax = axes[0, 1]
    ax.barh(y, ses, color=colors, edgecolor="black", linewidth=0.6)
    for i, (se, c) in enumerate(zip(ses, colors)):
        ax.text(se + 0.005, i, f"{se:.3f}", va="center", ha="left", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("SE")
    ax.set_title("Standard error comparison", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    # Panel C: entity-mean vs y_mean
    ax = axes[1, 0]
    df_aug = add_entity_means(df, "x")
    entity_means = df_aug.groupby("entity").agg({"y": "mean", "x_mean": "mean", "alpha_true": "mean"}).reset_index()
    sc = ax.scatter(entity_means["x_mean"], entity_means["y"], c=entity_means["alpha_true"], cmap="coolwarm", s=30, alpha=0.7, edgecolor="white", linewidth=0.3)
    plt.colorbar(sc, ax=ax, label="α_i (true)")
    # Add regression line
    from numpy.polynomial import polynomial as P
    coefs = np.polyfit(entity_means["x_mean"], entity_means["y"], 1)
    x_grid = np.linspace(entity_means["x_mean"].min(), entity_means["x_mean"].max(), 100)
    ax.plot(x_grid, coefs[0] * x_grid + coefs[1], "k--", linewidth=1.5, alpha=0.7, label=f"slope = {coefs[0]:.3f}")
    ax.set_xlabel("x̄_i (entity-mean of x)")
    ax.set_ylabel("ȳ_i (entity-mean of y)")
    ax.set_title("Between-entity correlation: y is high where x̄ is high (because of α)", fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Panel D: the Mundlak diagnostic (γ on x_mean)
    ax = axes[1, 1]
    methods = ["β (within)", "γ (between / Mundlak)"]
    estimates = [res_mun["beta"], res_mun["mundlak_coef"]]
    ses = [res_mun["se_beta"], res_mun["se_mundlak"]]
    colors = ["#1f77b4", "#d62728"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.5)
    for i, (est, se, c) in enumerate(zip(estimates, ses, colors)):
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f}±{se:.3f}",
                va="center", ha="left" if est > 0 else "right", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("coefficient")
    ax.set_title(f"Mundlak test: γ = {res_mun['mundlak_coef']:+.3f} (p = {res_mun['mundlak_p']:.4g})", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[8] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. Naive RE is biased when α_i is correlated with x")
    print("  2. Mundlak correction: add x̄_i (entity-mean) to a RE model")
    print("  3. The coefficient on x̄_i TESTS the RE assumption")
    print("  4. When γ ≠ 0 → RE is biased → use within-FE or Mundlak-corrected RE")
    print("  5. Mundlak-corrected RE matches within-FE for β but is MORE EFFICIENT")
    print("=" * 72)


if __name__ == "__main__":
    main()
