# Panel Data — INDEX

> **Quick navigation** for the Panel Data deep-dive skill.
> Read `SKILL.md` top-to-bottom for the curriculum; use this INDEX
> to find a specific topic fast.

---

## File layout

```
panel-data-causal/
├── SKILL.md            # ~500 lines — the curriculum
├── INDEX.md            # this file
├── REFINEMENT.md       # versioned checklist + known gaps
├── LICENSE             # MIT
├── requirements.txt
├── .gitignore
├── README.md           # GitHub front door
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

## Topic → Section map (SKILL.md)

| Topic | SKILL § | Demo |
|---|---|---|
| Why panel data is special | §1 | (background) |
| Pooled OLS | §2 | demo_01 |
| Within-transformation (FE) | §3 | demo_01, demo_02 |
| Two-way FE | §3 | demo_02 |
| Cluster-robust SE | §3 | demo_02 |
| Random effects (GLS) | §4 | demo_01 |
| Hausman test | §5 | demo_01 |
| Mundlak correction | §6 | demo_04 |
| Nickell bias | §7 | demo_03 |
| Arellano-Bond GMM | §7 | demo_03 |
| Blundell-Bond system GMM | §7 | (text + reference) |
| Hausman-Taylor | §8 | demo_05 |
| Self-assessment rubric | §9 | (8 items) |
| Reading list | §10 | (10 papers) |
| Refinement log | §11 | (versioned) |

---

## How to run everything

```bash
cd /path/to/panel-data-causal
pip install -r requirements.txt

python3 demos/demo_01_fe_re_hausman.py
python3 demos/demo_02_two_way_fe.py
python3 demos/demo_03_arellano_bond.py
python3 demos/demo_04_mundlak.py
python3 demos/demo_05_hausman_taylor.py
```

Each demo runs in ~30-90s, prints a step-by-step narrative to stdout,
and writes a figure to `figures/`.

---

*INDEX last updated: 2026-06-15 (v0.2.0)*
