"""
demo_02_two_way_fe.py
=====================

Two-way fixed effects (entity + time) with cluster-robust standard
errors at the entity level. The most common "robust" panel estimator
in marketing and policy analysis.

What this file does:
1. Simulates a balanced panel with:
   - N=200 entities, T=10 periods
   - Entity FE α_i ~ N(0, 1) (correlated with x_it)
   - Time FE γ_t ~ N(0, 0.5) (common shocks across entities)
   - True β = 1.0
2. Estimates four models:
   - Pooled OLS (biased)
   - Entity FE only
   - Two-way FE (entity + time)
   - Two-way FE with cluster-robust SE
3. Shows the importance of time FEs in panels with common time shocks.
4. Compares SEs across the three FE estimators.

Output:
  - figures/demo_02_figure.png
  - console narrative

Requires: numpy, pandas, matplotlib, scipy, linearmodels
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS
from pathlib import Path

RNG_SEED = 20260615
N_ENTITIES = 200
T_PERIODS = 10
TRUE_BETA = 1.0
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_02_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_panel(n_entities: int, t_periods: int, true_beta: float) -> pd.DataFrame:
    """
    Balanced panel DGP:
        α_i ~ N(0, 1)  (entity FE, correlated with x)
        γ_t ~ N(0, 0.5)  (time FE, common shock)
        x_it = 0.5 * α_i + ε_it
        y_it = β * x_it + α_i + γ_t + u_it
    """
    rows = []
    for i in range(n_entities):
        alpha_i = rng.normal(0, 1)
        for t in range(t_periods):
            gamma_t = rng.normal(0, 0.5)
            eps = rng.normal(0, 1)
            x = 0.5 * alpha_i + eps
            y = true_beta * x + alpha_i + gamma_t + rng.normal(0, 0.5)
            rows.append({"entity": i, "t": t, "y": y, "x": x, "alpha_true": alpha_i, "gamma_true": gamma_t})
    return pd.DataFrame(rows)


def pooled_ols(df: pd.DataFrame) -> dict:
    """Pooled OLS — biased by OVB."""
    import statsmodels.api as sm
    X = sm.add_constant(df[["x"]].astype(float))
    y = df["y"].astype(float)
    fit = sm.OLS(y, X).fit()
    return {"coef": float(fit.params["x"]), "se": float(fit.bse["x"])}


def one_way_fe(df: pd.DataFrame) -> dict:
    """Entity FE only — sweeps out α_i but not γ_t."""
    sub = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    fit = PanelOLS(sub["y"], sub[["x"]], entity_effects=True).fit()
    return {"coef": float(fit.params["x"]), "se": float(fit.std_errors["x"])}


def two_way_fe(df: pd.DataFrame, cluster: bool = False) -> dict:
    """Two-way FE (entity + time). cluster=True → cluster-robust SE."""
    sub = df[["entity", "t", "y", "x"]].astype(float).set_index(["entity", "t"])
    if cluster:
        fit = PanelOLS(sub["y"], sub[["x"]], entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    else:
        fit = PanelOLS(sub["y"], sub[["x"]], entity_effects=True, time_effects=True).fit()
    return {"coef": float(fit.params["x"]), "se": float(fit.std_errors["x"])}


def main() -> None:
    print("=" * 72)
    print("DEMO 02: Two-way fixed effects (entity + time) + cluster-robust SE")
    print("=" * 72)

    print(f"\n[1] Simulating balanced panel (N={N_ENTITIES}, T={T_PERIODS})")
    print(f"  α_i ~ N(0, 1), γ_t ~ N(0, 0.5), x_it = 0.5*α_i + ε")
    print(f"  y_it = β*x_it + α_i + γ_t + u_it, true β = {TRUE_BETA}")
    df = simulate_panel(N_ENTITIES, T_PERIODS, TRUE_BETA)
    print(f"  Generated {len(df):,} rows")
    print(f"  Corr(x, α) = {df[['x', 'alpha_true']].corr().iloc[0, 1]:.3f}  (positive → pooled OLS biased)")

    print("\n[2] POOLED OLS (ignores BOTH FEs) — biased by OVB")
    res_pool = pooled_ols(df)
    print(f"  β̂_OLS = {res_pool['coef']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_pool['coef'] - TRUE_BETA:+.4f}")

    print("\n[3] ENTITY FE (one-way) — sweeps out α_i but NOT γ_t")
    res_fe = one_way_fe(df)
    print(f"  β̂_FE = {res_fe['coef']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_fe['coef'] - TRUE_BETA:+.4f}")

    print("\n[4] TWO-WAY FE (entity + time) — sweeps out BOTH")
    res_2way = two_way_fe(df, cluster=False)
    print(f"  β̂_2W = {res_2way['coef']:+.4f}  (true: {TRUE_BETA:+.4f})  bias = {res_2way['coef'] - TRUE_BETA:+.4f}")

    print("\n[5] TWO-WAY FE with CLUSTER-ROBUST SE (entity)")
    res_clus = two_way_fe(df, cluster=True)
    print(f"  β̂_2W_clustered = {res_clus['coef']:+.4f}  (true: {TRUE_BETA:+.4f})")
    print(f"  Default SE:   {res_2way['se']:.4f}  (assumes iid errors)")
    print(f"  Clustered SE: {res_clus['se']:.4f}  (allows within-entity correlation)")

    print("\n[6] WHY TIME FEs MATTER")
    print(f"  If γ_t ≠ 0 (common time shocks), one-way FE conflates β with γ_t")
    print(f"  → coefficient biased. Two-way FE separates the two.")
    print(f"  Here, the bias is small because γ_t is small (std=0.5) and the time")
    print(f"  variation is small (T=10). With larger γ_t or more periods, the bias grows.")

    print("\n[7] WHEN TO ADD TIME FEs")
    print(f"  • Always add time FEs if there are any macro shocks that affect all")
    print(f"    entities at the same time (e.g., COVID, ad-market-wide changes)")
    print(f"  • Add time FEs even if your regressor of interest varies WITHIN entity")
    print(f"    but the time shocks also vary (omitted variable bias)")
    print(f"  • Drop time FEs only if you have a treatment timing variation that")
    print(f"    IDENTIFIES the treatment effect (e.g., staggered rollout)")

    print("\n[8] WHY CLUSTER-ROBUST SE")
    print(f"  The default OLS SE assumes iid errors. With panel data, errors are")
    print(f"  likely CORRELATED WITHIN an entity (e.g., serial correlation in u).")
    print(f"  Cluster-robust SE at the entity level allows arbitrary within-entity")
    print(f"  correlation. This is the DEFAULT in applied work.")
    print(f"  → If N (number of clusters) is small (<30), use bootstrap instead")

    # ---- Figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel A: bias comparison
    ax = axes[0]
    methods = ["Pooled OLS", "Entity FE\n(one-way)", "Two-way FE\n(unclustered)", "Two-way FE\n(clustered)"]
    estimates = [res_pool["coef"], res_fe["coef"], res_2way["coef"], res_clus["coef"]]
    ses = [res_pool["se"], res_fe["se"], res_2way["se"], res_clus["se"]]
    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]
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
    ax = axes[1]
    ax.barh(y, ses, color=colors, edgecolor="black", linewidth=0.6)
    for i, (se, c) in enumerate(zip(ses, colors)):
        ax.text(se + 0.01, i, f"{se:.3f}", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("SE")
    ax.set_title("Standard error comparison", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    # Panel C: a few entities' y over time (visualizing the time FE)
    ax = axes[2]
    sample_ents = rng.choice(N_ENTITIES, size=5, replace=False)
    for ent in sample_ents:
        sub = df[df["entity"] == ent].sort_values("t")
        ax.plot(sub["t"], sub["y"], "o-", alpha=0.6, linewidth=1.5, markersize=5, label=f"entity {ent}")
    # Plot the time FE
    gamma_by_t = df.groupby("t")["gamma_true"].mean()
    ax.plot(range(T_PERIODS), gamma_by_t.values * 5, "k--", linewidth=2, alpha=0.5, label="γ_t × 5 (time shock)")
    ax.set_xlabel("t")
    ax.set_ylabel("y")
    ax.set_title("5 entities' y over time (γ_t visible as common shock)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[9] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. Pooled OLS is biased when α_i is correlated with x")
    print("  2. Entity FE sweeps out α_i; two-way FE ALSO sweeps out γ_t")
    print("  3. Time FEs are ESSENTIAL when common time shocks exist")
    print("  4. Cluster-robust SE allows within-entity correlation")
    print("  5. If N is small, bootstrap the SE (not asymptotic)")
    print("=" * 72)


if __name__ == "__main__":
    main()
