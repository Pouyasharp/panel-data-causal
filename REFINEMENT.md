# Refinement Checklist — `panel-data-causal`

This file is the **living to-do list** for the curriculum. The protocol:

1. **Quarterly** — pick 3 of these items and turn them into demos or
   wiki pages.
2. **Per item** — when added, bump `version` in `SKILL.md` and append
   to "What changed" below.
3. **Yearly** — rewrite one section from scratch using the items
   added in that year.

---

## v0.3.0 — what's planned for the next iteration

### §3 Fixed effects
- [ ] Add: unbalanced panel handling (missing observations)
- [ ] Add: Hausman-Taylor SE computation (full variance-covariance)
- [ ] Demo: 3-way FE (entity + year + month) on real data

### §5 Hausman test
- [ ] Add: robust Hausman test (Mundlak-Wooldridge)
- [ ] Add: panel-robust inference (Hansen-Hausman)

### §7 Dynamic panels
- [ ] Add: Blundell-Bond system GMM (full implementation)
- [ ] Add: AR(1)/AR(2) test details
- [ ] Add: Windmeijer-corrected SE
- [ ] Demo: Arellano-Bond on real employment data

### §8 Hausman-Taylor
- [ ] Add: Hausman-Taylor with multiple endogenous Z2 variables
- [ ] Add: panel-IV (the natural extension)

### Cross-cutting
- [ ] Add: panel count-data models (Poisson, NB)
- [ ] Add: spatial panel models
- [ ] Add: panel threshold regression (Hansen 1999)
- [ ] Real-data case study: a marketing panel (e.g., ad-spend
  across cities × months, with city demographics as Z)

---

## What changed (v0.1.0 → v0.2.0)

- **v0.2.0 (2026-06-15):** Promoted from scaffold to full deep-dive.
  - Added demo 02 (two-way FE) — fits pooled OLS, one-way FE,
    two-way FE (unclustered), two-way FE (clustered); shows
    cluster-robust SE.
  - Added demo 03 (Arellano-Bond) — demonstrates the Nickell bias
    of within-FE for dynamic panels; shows the bias shrinks as
    T grows; discusses the AB estimator's moment conditions.
  - Added demo 04 (Mundlak) — fits naive RE, within-FE, and
    Mundlak-corrected RE; tests γ = 0.
  - Added demo 05 (Hausman-Taylor) — fits within-FE (only β1, β2),
    naive RE (biased for γ2), and HT (consistent for all 4).
    Implemented HT manually via 2SLS with within-transformed x2
    as IV for z2.
  - Expanded SKILL.md from ~80-line outline to ~500-line PhD
    curriculum.
  - Added INDEX.md, REFINEMENT.md (this file), and
    references/linearmodels-quirks.md (planned).

- **v0.1.0 (2026-06-15):** SCAFFOLD. 1 working demo (FE/RE/Hausman).
  Sections 1-7 were outlines.

---

*Last updated: 2026-06-15 · v0.2.0*
