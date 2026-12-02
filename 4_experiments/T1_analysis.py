"""Step T.1 analysis: hidden dissipation Δσ and its scale distribution R_l, paired on the 50 PC.1 states.

Pairs: emulator 0 (40 min step) vs Φ_40min, emulator B (6 h step) vs Φ_6h, Jacobians at the same states.
  σ = −log|det J| / T   (l >= 2 block, per day)
  Δσ_s = σ_emu(s) − σ_base(s)   per state; mean with a bootstrap 95% CI (10^4 resamples over states)
  R_l(s) = A_l^emu(s) / A_l^base(s);  per-degree rate  −ln R_l / T  (1/day), mean over states with CI;
  the degree-l share of Δσ is approximately −(2l+1) ln R_l / T (diagonal-block approximation, PC.1).
Reads results/T1/{base,emu}_{logdet,Al}.csv; writes results/T1/{summary.md, t1.png, delta_sigma.csv}.

usage: python 4_experiments/T1_analysis.py
"""
from pathlib import Path

import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[2] / "results" / "T1"
rng = np.random.default_rng(0)
NB = 10_000
bl, el = pd.read_csv(D / "base_logdet.csv"), pd.read_csv(D / "emu_logdet.csv")
ba, ea = pd.read_csv(D / "base_Al.csv"), pd.read_csv(D / "emu_Al.csv")
acols = [f"A_{l}" for l in range(2, 32)]
L = np.arange(2, 32)


def ci(v):
    b = v[rng.integers(0, len(v), size=(NB, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


rows, rl = [], {}
for name, g in el.groupby("model", sort=False):
    h = float(g.step_h.iloc[0])                                  # exact step (40/60 h for emulator 0)
    T = h / 24
    BASE = "phi_40min" if h < 1 else "phi_6h"
    base = bl[bl["map"] == BASE].set_index("state").loc[g.state]
    sb = -base.logdet_l2.values / T
    se = -g.logdet_l2.values / T
    d = se - sb
    lo, hi = ci(d)
    rows.append(dict(model=name, step_h=h, n=len(d), sigma_base=sb.mean(), sigma_emu=se.mean(), dsigma=d.mean(),
                     ci_lo=lo, ci_hi=hi, sd=d.std(ddof=1), rel=d.mean() / sb.mean(), frac_pos=(d > 0).mean()))
    Ab = ba[ba["map"] == BASE].set_index("state").loc[g.state, acols].values
    Ae = ea[ea.model == name].set_index("state").loc[g.state, acols].values
    r = -np.log(Ae / Ab) / T                                     # (states, l), 1/day
    rl[name] = (r.mean(0), np.array([ci(r[:, k]) for k in range(r.shape[1])]), h)
    pd.DataFrame({"state": g.state.values, "sigma_base": sb, "sigma_emu": se, "dsigma": d}).assign(model=name) \
        .to_csv(D / "delta_sigma.csv", mode="a" if len(rows) > 1 else "w", header=len(rows) == 1, index=False)
df = pd.DataFrame(rows)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
df["variant"] = df.model.str.replace(r"_s\d+", "", regex=True)
df["seed"] = df.model.str.extract(r"_s(\d+)")[0].astype(int)
variants = list(dict.fromkeys(df.variant))
for s, g in df.groupby("seed"):
    x = np.array([variants.index(v) for v in g.variant]) + 0.22 * (s - 1)
    ax[0].errorbar(x, 100 * g.rel, yerr=[100 * (g.dsigma - g.ci_lo) / g.sigma_base, 100 * (g.ci_hi - g.dsigma) / g.sigma_base],
                   fmt="o", ms=5, capsize=3, label=f"seed {s}")
ax[0].axhline(0, c="k", lw=0.6)
ax[0].set_xticks(range(len(variants)), variants)
ax[0].legend(fontsize=8, frameon=False)
ax[0].set(ylabel=r"$\Delta\sigma/\sigma_{base}$ (%)", title=r"Paired $\Delta\sigma=\sigma_{emu}-\sigma_{base}$ (50 states, 95% CI)")
for k, (name, (m, c, h)) in enumerate(rl.items()):
    a = ax[1] if h < 1 else ax[2]
    a.plot(L, m, "-o", ms=3, label=name)
    a.fill_between(L, c[:, 0], c[:, 1], alpha=0.2)
for a, t in ((ax[1], "emulator 0 vs $\\Phi_{40min}$"), (ax[2], "emulator B vs $\\Phi_{6h}$")):
    a.axhline(0, c="k", lw=0.6)
    a.set(xlabel="degree l", ylabel=r"$-\ln R_l\,/\,T$ (1/day)", title="Extra damping per degree: " + t)
    a.set_yscale("symlog", linthresh=0.1)
    a.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(D / "t1.png", dpi=130)

md = ["# Step T.1 – hidden dissipation of the emulators", "",
      "Paired on the 50 PC.1 states; σ on the l ≥ 2 block, per day; 95% bootstrap CI over states.", "",
      "| model | step (h) | σ_base | σ_emu | Δσ | 95% CI | sd over states | Δσ/σ_base | states with Δσ>0 |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['model']} | {r['step_h']} | {r['sigma_base']:.2f} | {r['sigma_emu']:.2f} | {r['dsigma']:+.3f} | "
              f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['sd']:.3f} | {r['rel']:+.2e} | {r['frac_pos']:.0%} |")
md += ["", "Per-degree extra damping −ln R_l / T (1/day), mean over states, selected l:", "",
       "| model | " + " | ".join(f"l={l}" for l in (2, 4, 6, 10, 15, 20, 25, 28, 31)) + " |",
       "|---|" + "---|" * 9]
for name, (m, c, h) in rl.items():
    md.append(f"| {name} | " + " | ".join(f"{m[l - 2]:+.3g}" for l in (2, 4, 6, 10, 15, 20, 25, 28, 31)) + " |")
md += ["", "![t1](t1.png)"]
(D / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
