# Panel Data — Scaffold

> **Scaffold / outline version (v0.1.0).** A planned PhD-depth
> treatment of panel-data methods (FE, RE, Hausman, two-way FE,
> Arellano-Bond, Hausman-Taylor, Mundlak). Sections marked `⟳ TBD`
> are to-be-developed in v0.2.0+.
>
> Standalone deep-dive of the panel half of Stage 4 of the
> [`econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research)
> parent curriculum.

---

## Status

This repo is a **scaffold** — it ships one working demo
(`demo_01_fe_re_hausman.py`) plus a detailed outline.

**What works now (v0.1.0):**
- ✅ Complete `SKILL.md` outline (sections 0-10 with TBD markers)
- ✅ One working demo: Pooled OLS, FE, RE, Hausman test on a
  balanced panel
- ✅ `README.md` (this file)
- ✅ Standard `LICENSE` (MIT), `requirements.txt`, `.gitignore`

**What's planned for v0.2.0:**
- ⟳ §1-§7 fully developed
- ⟳ `demo_02_two_way_fe.py` — entity + time fixed effects
- ⟳ `demo_03_arellano_bond.py` — GMM for dynamic panels
- ⟳ `demo_04_mundlak.py` — Mundlak correction as a test of RE
- ⟳ `demo_05_hausman_taylor.py` — Hausman-Taylor estimator
- ⟳ Real-data demo on a marketing panel (e.g., ad-spend across
  cities × months)

---

## Quick start

```bash
git clone https://github.com/Pouyasharp/panel-data-causal.git
cd panel-data-causal
pip install -r requirements.txt

python3 demos/demo_01_fe_re_hausman.py
```

The demo prints a step-by-step narrative to stdout and writes a
2-panel figure to `figures/`:

- **A:** Bias comparison (Pooled OLS, RE, FE bar chart with the
  true β)
- **B:** Sample panel: 5 entities' (x, y) trajectories showing
  between-entity variation (the OVB source)

---

## Repository layout

```
panel-data-causal/
├── README.md
├── SKILL.md             # full outline
├── LICENSE              # MIT
├── requirements.txt
├── .gitignore
├── references/          # placeholder for v0.2.0
└── demos/
    └── demo_01_fe_re_hausman.py   # 1 working demo
```

---

## Companion repos

- [`Pouyasharp/causal-inference`](https://github.com/Pouyasharp/causal-inference) — IV/DiD/RDD/PSM/SC/DML
- [`Pouyasharp/econometrics-deep-research`](https://github.com/Pouyasharp/econometrics-deep-research) — 5-stage parent curriculum

---

## License

MIT. See `LICENSE`.
