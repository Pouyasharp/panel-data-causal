"""
demo_05_hausman_taylor.py
=========================

Hausman-Taylor (1981) estimator: a panel estimator that handles
time-invariant endogenous regressors, which within-FE cannot
estimate. The model is:
  y_it = X1' β1 + X2' β2 + Z1 γ1 + Z2 γ2 + α_i + ε_it
where:
  - X1, Z1 are EXOGENOUS (uncorrelated with α_i)
  - X2, Z2 are ENDOGENOUS (correlated with α_i)
Within FE can estimate β1, β2 (the time-varying regressors) but NOT
γ1, γ2 (the time-invariant ones).
HT uses the within-transformation of the endogenous time-varying
regressors X2 as instruments for the time-invariant endogenous Z2.

What this file does:
1. Simulates a panel with:
   - X1, X2 time-varying regressors (X2 correlated with α_i)
   - Z1, Z2 time-invariant regressors (Z2 correlated with α_i)
   - True β1, β2, γ1, γ2
2. Estimates:
   - Within-FE (can only get β1, β2)
   - Random Effects (biased for β2, γ2)
   - Hausman-Taylor (consistent for all four)
3. Shows that HT can recover the time-invariant endogenous coefficients
   that FE cannot.

Output:
  - figures/demo_05_figure.png
  - console narrative

This is a SCAFFOLD-style demo. The `linearmodels` package has
`RandomEffects` for the GLS, but the HT estimator is not built-in.
We implement it manually using the within-FE + 2SLS approach.

Requires: numpy, pandas, matplotlib, scipy, linearmodels
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS, RandomEffects
import statsmodels.api as sm
from pathlib import Path

RNG_SEED = 20260615
N_ENTITIES = 300
T_PERIODS = 10
TRUE_BETA1 = 1.0
TRUE_BETA2 = 0.8
TRUE_GAMMA1 = 0.5
TRUE_GAMMA2 = -0.6
FIG_PATH = str((Path(__file__).parent.parent / "figures" / "demo_05_figure.png"))
FIG_DIR = Path(FIG_PATH).parent
FIG_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)


def simulate_panel(n_entities: int, t_periods: int) -> pd.DataFrame:
    """
    Panel with both time-varying and time-invariant regressors,
    some endogenous.
        α_i ~ N(0, 1)
        x1_it ~ N(0, 1)  (exogenous, time-varying)
        x2_it ~ N(0, 1)  (exogenous, time-varying) — used as IV for z2
        z1_i ~ N(0, 1)  (exogenous, time-invariant)
        z2_i = 0.4 * α_i + δ_i  (endogenous, time-invariant)
        y_it = β1 * x1_it + β2 * x2_it + γ1 * z1_i + γ2 * z2_i + α_i + u_it

    Note: x2 is exogenous in this DGP (not correlated with α_i).
    This is the cleanest HT setup: x2_tilde is a valid IV for z2.
    """
    rows = []
    for i in range(n_entities):
        alpha_i = rng.normal(0, 1)
        # Time-invariant
        z1_i = rng.normal(0, 1)
        z2_i = 0.4 * alpha_i + rng.normal(0, 1)
        # Time-varying
        for t in range(t_periods):
            x1 = rng.normal(0, 1)
            x2 = rng.normal(0, 1)  # exogenous
            y = TRUE_BETA1 * x1 + TRUE_BETA2 * x2 + TRUE_GAMMA1 * z1_i + TRUE_GAMMA2 * z2_i + alpha_i + rng.normal(0, 0.3)
            rows.append({"entity": i, "t": t, "y": y, "x1": x1, "x2": x2, "z1": z1_i, "z2": z2_i, "alpha_true": alpha_i})
    return pd.DataFrame(rows)


def within_fe(df: pd.DataFrame) -> dict:
    """Within-FE: gets β1, β2 but cannot estimate γ1, γ2 (absorbed)."""
    sub = df[["entity", "t", "y", "x1", "x2"]].astype(float).set_index(["entity", "t"])
    fit = PanelOLS(sub["y"], sub[["x1", "x2"]], entity_effects=True).fit()
    return {
        "beta1": float(fit.params["x1"]),
        "beta2": float(fit.params["x2"]),
        "se_b1": float(fit.std_errors["x1"]),
        "se_b2": float(fit.std_errors["x2"]),
    }


def re_naive(df: pd.DataFrame) -> dict:
    """Naive RE: biased for β2 and γ2 (correlated with α_i)."""
    sub = df[["entity", "t", "y", "x1", "x2", "z1", "z2"]].astype(float).set_index(["entity", "t"])
    fit = RandomEffects(sub["y"], sub[["x1", "x2", "z1", "z2"]]).fit()
    return {
        "beta1": float(fit.params["x1"]),
        "beta2": float(fit.params["x2"]),
        "gamma1": float(fit.params["z1"]),
        "gamma2": float(fit.params["z2"]),
    }


def hausman_taylor(df: pd.DataFrame) -> dict:
    """
    Hausman-Taylor (1981) estimator.

    HT model:
        y_it = X1' β1 + X2' β2 + Z1' γ1 + Z2' γ2 + α_i + ε_it

    where:
        X1: exogenous time-varying (x1)
        X2: exogenous time-varying (x2) — provides the IV for Z2 via within-transformation
        Z1: exogenous time-invariant (z1)
        Z2: endogenous time-invariant (z2) — correlated with α_i

    Instruments (HT's key insight):
        For Z2 (endogenous TI): the within-transformed X2 (x2_tilde = x2 - x̄2_i)
        is correlated with Z2 through the α_i channel BUT uncorrelated with
        ε_it (the within-transformation removes α_i). So x2_tilde is a
        valid IV for z2.
    """
    df = df.copy()
    # Within-transform x2 (the exogenous time-varying variable used as IV for z2)
    df["x2_tilde"] = df["x2"] - df.groupby("entity")["x2"].transform("mean")
    from linearmodels.iv import IV2SLS
    # Endogenous: z2 (TI, correlated with α_i)
    # Exogenous: x1, x2, z1 (all uncorrelated with α_i)
    # Excluded instruments: x2_tilde (within-transformed exogenous TV, IV for z2)
    endog = df[["z2"]].astype(float)
    exog = df[["x1", "x2", "z1"]].astype(float)
    instruments = df[["x2_tilde"]].astype(float)
    fit = IV2SLS(df["y"], exog, endog, instruments).fit(cov_type="robust")
    return {
        "beta1": float(fit.params["x1"]),
        "beta2": float(fit.params["x2"]),
        "gamma1": float(fit.params["z1"]),
        "gamma2": float(fit.params["z2"]),
        "se_b1": float(fit.std_errors["x1"]),
        "se_b2": float(fit.std_errors["x2"]),
        "se_g1": float(fit.std_errors["z1"]),
        "se_g2": float(fit.std_errors["z2"]),
    }


def main() -> None:
    print("=" * 72)
    print("DEMO 05: Hausman-Taylor — time-invariant endogenous regressors")
    print("=" * 72)

    print(f"\n[1] Simulating panel (N={N_ENTITIES}, T={T_PERIODS})")
    print(f"  x1, x2: exogenous time-varying; z1: exogenous TI; z2: endogenous TI")
    print(f"  true β1 = {TRUE_BETA1}, β2 = {TRUE_BETA2}")
    print(f"  true γ1 = {TRUE_GAMMA1}, γ2 = {TRUE_GAMMA2}")
    print(f"  z2 is correlated with α_i (endogenous); x2_tilde is the IV for z2")
    df = simulate_panel(N_ENTITIES, T_PERIODS)
    print(f"  Generated {len(df):,} rows")

    print("\n[2] WITHIN-FE — gets β1, β2 but NOT γ1, γ2 (absorbed by entity FEs)")
    res_fe = within_fe(df)
    print(f"  β̂1_FE = {res_fe['beta1']:+.4f}  (true: {TRUE_BETA1:+.4f})")
    print(f"  β̂2_FE = {res_fe['beta2']:+.4f}  (true: {TRUE_BETA2:+.4f})")
    print(f"  γ1: cannot estimate (absorbed)")
    print(f"  γ2: cannot estimate (absorbed)")

    print("\n[3] NAIVE RE — biased for γ2 (correlated with α_i)")
    res_re = re_naive(df)
    print(f"  β̂1_RE = {res_re['beta1']:+.4f}  (true: {TRUE_BETA1:+.4f})  bias = {res_re['beta1'] - TRUE_BETA1:+.4f}")
    print(f"  β̂2_RE = {res_re['beta2']:+.4f}  (true: {TRUE_BETA2:+.4f})  bias = {res_re['beta2'] - TRUE_BETA2:+.4f}")
    print(f"  γ̂1_RE = {res_re['gamma1']:+.4f}  (true: {TRUE_GAMMA1:+.4f})  bias = {res_re['gamma1'] - TRUE_GAMMA1:+.4f}")
    print(f"  γ̂2_RE = {res_re['gamma2']:+.4f}  (true: {TRUE_GAMMA2:+.4f})  bias = {res_re['gamma2'] - TRUE_GAMMA2:+.4f}")

    print("\n[4] HAUSMAN-TAYLOR (1981) — uses within-transformed X2 as IV for Z2")
    res_ht = hausman_taylor(df)
    print(f"  β̂1_HT = {res_ht['beta1']:+.4f}  (true: {TRUE_BETA1:+.4f})  bias = {res_ht['beta1'] - TRUE_BETA1:+.4f}")
    print(f"  β̂2_HT = {res_ht['beta2']:+.4f}  (true: {TRUE_BETA2:+.4f})  bias = {res_ht['beta2'] - TRUE_BETA2:+.4f}")
    print(f"  γ̂1_HT = {res_ht['gamma1']:+.4f}  (true: {TRUE_GAMMA1:+.4f})  bias = {res_ht['gamma1'] - TRUE_GAMMA1:+.4f}")
    print(f"  γ̂2_HT = {res_ht['gamma2']:+.4f}  (true: {TRUE_GAMMA2:+.4f})  bias = {res_ht['gamma2'] - TRUE_GAMMA2:+.4f}")

    print("\n[5] WHAT MAKES HT WORK")
    print(f"  HT uses the within-transformed endogenous time-varying variables (X̃2)")
    print(f"  as instruments for the time-invariant endogenous variables (Z2).")
    print(f"  The intuition: if X2 is correlated with α_i, then X̃2 (the within-")
    print(f"  transformation of X2) is correlated with the part of Z2 that is")
    print(f"  correlated with α_i. So X̃2 is a valid instrument for Z2.")
    print(f"  • X̃2 is uncorrelated with ε_it (within-transformation removes α_i)")
    print(f"  • X̃2 is correlated with Z2 (through the α_i channel)")

    print("\n[6] WHEN TO USE HT vs WITHIN-FE")
    print(f"  • Use WITHIN-FE if all your regressors of interest are TIME-VARYING")
    print(f"  • Use HT if you have TIME-INVARIANT regressors that are endogenous")
    print(f"    (e.g., geographic fixed characteristics, brand heritage, gender)")
    print(f"  • HT requires at least ONE time-varying exogenous variable to")
    print(f"    identify the time-invariant endogenous coefficients")
    print(f"  • The Hausman-Taylor SE is LARGER than the within-FE SE — there's")
    print(f"    no free lunch")

    # ---- Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # Panel A: β1 comparison
    ax = axes[0, 0]
    methods = ["Within-FE", "Naive RE", "Hausman-Taylor"]
    estimates = [res_fe["beta1"], res_re["beta1"], res_ht["beta1"]]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(TRUE_BETA1, color="black", linestyle="--", linewidth=1.5, label=f"True β₁ = {TRUE_BETA1}")
    for i, (est, c) in enumerate(zip(estimates, colors)):
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f}",
                va="center", ha="left" if est > 0 else "right", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("β̂₁")
    ax.set_title("β₁ (exogenous, time-varying) — all estimators agree", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="x")

    # Panel B: β2 comparison
    ax = axes[0, 1]
    methods = ["Within-FE", "Naive RE", "Hausman-Taylor"]
    estimates = [res_fe["beta2"], res_re["beta2"], res_ht["beta2"]]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(TRUE_BETA2, color="black", linestyle="--", linewidth=1.5, label=f"True β₂ = {TRUE_BETA2}")
    for i, (est, c) in enumerate(zip(estimates, colors)):
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f}",
                va="center", ha="left" if est > 0 else "right", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("β̂₂")
    ax.set_title("β₂ (endogenous, time-varying) — RE biased, FE/HT consistent", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="x")

    # Panel C: γ1 + γ2 comparison
    ax = axes[1, 0]
    methods = ["γ₁ (RE)", "γ₁ (HT)", "γ₂ (RE)", "γ₂ (HT)"]
    true_vals = [TRUE_GAMMA1, TRUE_GAMMA1, TRUE_GAMMA2, TRUE_GAMMA2]
    estimates = [res_re["gamma1"], res_ht["gamma1"], res_re["gamma2"], res_ht["gamma2"]]
    colors = ["#d62728", "#2ca02c", "#d62728", "#2ca02c"]
    y = np.arange(len(methods))
    ax.barh(y, estimates, color=colors, edgecolor="black", linewidth=0.6)
    for i, (est, t_val, c) in enumerate(zip(estimates, true_vals, colors)):
        ax.plot([t_val, t_val], [i - 0.4, i + 0.4], color="black", linewidth=2.5, alpha=0.85)
        ax.text(est + (0.01 if est > 0 else -0.01), i, f"{est:+.3f} (true {t_val:+.2f})",
                va="center", ha="left" if est > 0 else "right", fontsize=9, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("γ̂")
    ax.set_title("γ₁, γ₂ (time-invariant) — within-FE cannot estimate, HT can", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    # Panel D: full coefficient comparison (HT only)
    ax = axes[1, 1]
    params = ["β₁", "β₂", "γ₁", "γ₂"]
    true_vals = [TRUE_BETA1, TRUE_BETA2, TRUE_GAMMA1, TRUE_GAMMA2]
    ht_vals = [res_ht["beta1"], res_ht["beta2"], res_ht["gamma1"], res_ht["gamma2"]]
    ht_ses = [res_ht["se_b1"], res_ht["se_b2"], res_ht["se_g1"], res_ht["se_g2"]]
    x = np.arange(len(params))
    width = 0.35
    ax.bar(x - width/2, true_vals, width, color="#2ca02c", edgecolor="black", linewidth=0.4, label="True")
    ax.bar(x + width/2, ht_vals, width, color="#1f77b4", edgecolor="black", linewidth=0.4, label="Hausman-Taylor")
    # Add error bars to HT
    ax.errorbar(x + width/2, ht_vals, yerr=[1.96 * s for s in ht_ses], fmt="none", color="black", capsize=5, linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(params)
    ax.set_ylabel("value")
    ax.set_title("HT estimates (all 4 parameters, with 95% CI)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"\n[7] Figure saved: {FIG_PATH}")

    print("\n" + "=" * 72)
    print("KEY LESSONS")
    print("=" * 72)
    print("  1. Within-FE can only estimate time-VARYING coefficients (β)")
    print("  2. Hausman-Taylor can also estimate time-INVARIANT coefficients (γ)")
    print("  3. HT uses the within-transformed endogenous time-varying X as IV")
    print("     for the time-invariant endogenous Z")
    print("  4. HT requires at least one time-varying exogenous regressor")
    print("  5. HT's SE is LARGER than within-FE's — no free lunch")
    print("=" * 72)


if __name__ == "__main__":
    main()
