# Panel Data — A PhD-Level Deep Dive

> **A focused, runnable treatment of panel-data methods:** Pooled OLS,
> fixed effects (one-way and two-way), random effects, the Hausman
> test, dynamic panels (Arellano-Bond GMM), the Mundlak correction,
> and the Hausman-Taylor estimator for time-invariant endogenous
> regressors. Standalone deep-dive of the panel-data half of
> Stage 4 of the [`econometrics-deep-research`][parent] parent
> curriculum.

[parent]: https://github.com/Pouyasharp/econometrics-deep-research

The full curriculum lives in **[`SKILL.md`](./SKILL.md)** (~500 lines,
PhD-depth). This README is the front door: it tells you what you'll
learn, how to study it, and what the five runnable demos produce.

---

## What this repo gives you

- **A ~500-line curriculum** in `SKILL.md` covering:
  - **§1 Why panel data is special** — within + between variation,
    control for unobserved heterogeneity, Nickell bias
  - **§2 Pooled OLS** — when it works, when it doesn't
  - **§3 Fixed effects (within-transformation)** — one-way and
    two-way, cluster-robust SE
  - **§4 Random effects** — GLS, the RE assumption
  - **§5 Hausman test** — RE vs FE
  - **§6 Mundlak correction** — a test of the RE assumption within
    a RE model
  - **§7 Dynamic panels and Arellano-Bond GMM** — Nickell bias,
    GMM moment conditions, Sargan + AR tests
  - **§8 Hausman-Taylor** — time-invariant endogenous regressors
  - **§9 Self-assessment rubric** (8 items)
  - **§10 Reading list** (9 papers + 2 textbooks)
  - **§11 Refinement log** (versioned)
- **Five self-contained Python demos** in `demos/`, each ~270-310
  lines, that simulate the relevant DGP and exercise the
  methodology end-to-end. Each demo plants a true effect so you can
  verify the estimator recovers it.

---

## Quick start

```bash
git clone https://github.com/Pouyasharp/panel-data-causal.git
cd panel-data-causal
pip install -r requirements.txt

# Run any demo (each is self-contained, ~30-90s)
python3 demos/demo_01_fe_re_hausman.py
python3 demos/demo_02_two_way_fe.py
python3 demos/demo_03_arellano_bond.py
python3 demos/demo_04_mundlak.py
python3 demos/demo_05_hausman_taylor.py
```

Each demo prints a step-by-step narrative to stdout and writes a
figure to `figures/`:

| Demo | Topic | Figure |
|------|-------|--------|
| 01 | Pooled OLS, FE, RE, Hausman test | `figures/demo_01_figure.png` |
| 02 | Two-way FE, cluster-robust SE | `figures/demo_02_figure.png` |
| 03 | Arellano-Bond GMM, Nickell bias | `figures/demo_03_figure.png` |
| 04 | Mundlak correction, RE test | `figures/demo_04_figure.png` |
| 05 | Hausman-Taylor, time-invariant endogenous | `figures/demo_05_figure.png` |

---

## What the figures look like

### Demo 01 — FE / RE / Hausman
`figures/demo_01_figure.png` shows a 1×2 layout: (A) bias comparison
(OLS, RE, FE bar chart with the true β), (B) sample panel: 5
entities' (x, y) trajectories showing between-entity variation
(the OVB source).

### Demo 02 — Two-way FE
`figures/demo_02_figure.png` shows a 1×3 layout: (A) coefficient
comparison across 4 estimators, (B) standard error comparison,
(C) 5 entities' y over time with the time shock (γ_t) visible.

### Demo 03 — Arellano-Bond
`figures/demo_03_figure.png` shows a 2×2 layout: (A) sample
entities' y over time (the persistence from ρ), (B) Nickell bias
as a function of T (bias shrinks as T grows), (C) ρ comparison,
(D) β comparison.

### Demo 04 — Mundlak
`figures/demo_04_figure.png` shows a 2×2 layout: (A) coefficient
comparison (RE biased, FE and Mundlak consistent), (B) SE
comparison, (C) entity-mean scatter showing the between-entity
correlation (colored by α), (D) the Mundlak diagnostic (γ on
x_mean — non-zero when RE is biased).

### Demo 05 — Hausman-Taylor
`figures/demo_05_figure.png` shows a 2×2 layout: (A) β₁
comparison (exogenous TV, all estimators agree), (B) β₂ comparison
(exogenous TV, all agree), (C) γ₁, γ₂ comparison (time-invariant
— within-FE cannot estimate, HT can), (D) HT estimates with 95%
CI for all 4 parameters.

---

## How to study this

1. **Read `SKILL.md` §0** — get oriented, set up the tool stack.
2. **Read §1-§5 (Pooled OLS, FE, RE, Hausman)** and run `demo_01`.
   The within-transformation is the workhorse.
3. **Read §3 (two-way FE)** and run `demo_02`. Time FEs are
   essential when common time shocks exist.
4. **Read §6 (Mundlak)** and run `demo_04`. A test of the RE
   assumption within a RE model.
5. **Read §7 (Arellano-Bond)** and run `demo_03`. Dynamic panels
   need GMM when T is small.
6. **Read §8 (Hausman-Taylor)** and run `demo_05`. For
   time-invariant endogenous regressors.
7. **Self-assess with §9** rubric.
8. **Read the papers in §10** (9 entries, organized by topic).
9. **Open `REFINEMENT.md`** to see what's still missing (real-data
   case study, dynamic count-data panels, spatial panels).

---

## How to apply to a real project

For **a marketing panel across cities × months with ad-spend data:**

```python
# 1. Decide between Pooled OLS, FE, RE
# Use Hausman test to choose between FE and RE

# 2. Estimate two-way FE (entity + time)
from linearmodels.panel import PanelOLS
panel = df.set_index(["city", "month"])
fit = PanelOLS(panel["revenue"], panel[["ad_spend"]],
               entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True)
print(fit.summary)
# REPORT cluster-robust SE at the city level

# 3. Test for dynamic effects
# If revenue_t depends on revenue_{t-1}, use Arellano-Bond
# Note: linearmodels.iv has limited AB support; use R plm::pgmm

# 4. Test for time-invariant endogenous regressors
# (e.g., brand heritage, geographic fixed characteristics)
# Use Mundlak (add entity-means) or Hausman-Taylor

# 5. Always report: coefficient, SE, n_entities, n_periods,
#    and the panel structure (balanced or unbalanced)
```

For **what to do when each assumption fails**, see `SKILL.md` §3
(time FEs for common shocks), §6 (Mundlak when α_i may correlate
with x), §7 (Arellano-Bond when T is small), §8 (Hausman-Taylor
when time-invariant regressors are endogenous).

---

## Repository layout

```
panel-data-causal/
├── README.md             # this file
├── SKILL.md              # ~500-line PhD curriculum
├── INDEX.md              # topic-to-section navigation
├── REFINEMENT.md         # known gaps, versioned checklist
├── LICENSE               # MIT
├── requirements.txt
├── .gitignore
├── references/
│   └── linearmodels-quirks.md
├── demos/
│   ├── demo_01_fe_re_hausman.py
│   ├── demo_02_two_way_fe.py
│   ├── demo_03_arellano_bond.py
│   ├── demo_04_mundlak.py
│   └── demo_05_hausman_taylor.py
└── figures/
    ├── demo_01_figure.png
    ├── demo_02_figure.png
    ├── demo_03_figure.png
    ├── demo_04_figure.png
    └── demo_05_figure.png
```

---

## Companion repos

- [`Pouyasharp/causal-inference`](https://github.com/Pouyasharp/causal-inference) — IV/DiD/RDD/PSM/SC/DML
- [`Pouyasharp/econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research) — 5-stage parent curriculum

---

## License

MIT. See `LICENSE`. Demos may be reused as starting points for your
own analyses; attribution appreciated.
