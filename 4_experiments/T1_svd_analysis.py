"""Step T.1b analysis: is the emulator Jacobian 'flattened' towards the identity in the stretching
directions as well as in the contracting ones?

Per state, the singular values s_i of the l >= 2 block of the one-step Jacobian give rates ln s_i / T
(1/day). Compared, paired on the 50 T.1 states, with the physical map of the same step:
  top1      largest rate (strongest one-step stretching)
  top10     mean of the 10 largest rates
  n_expand  number of expanding directions (s_i > 1)
  expand    Σ ln s_i over s_i > 1, per day (total one-step stretching)
  contract  Σ ln s_i over s_i < 1, per day (total one-step contraction; expand + contract = −σ)
Δ = emulator − physics, mean over states with a bootstrap 95% CI.
Reads results/T1/{base,emu}_svd.csv; writes results/T1/svd_summary.md and results/T1/svd.png.

usage: python 4_experiments/T1_svd_analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[2] / "results" / "T1"
rng = np.random.default_rng(0)
base, emu = pd.read_csv(D / "base_svd.csv"), pd.read_csv(D / "emu_svd.csv")
scols = [c for c in base.columns if c.startswith("s_")]
BASE = {0.67: "phi_40min", 6.0: "phi_6h"}


def metrics(S, T):
    r = np.log(S) / T                                    # (states, n) rates per day, descending
    return dict(top1=r[:, 0], top10=r[:, :10].mean(1), n_expand=(S > 1).sum(1).astype(float),
                expand=np.where(S > 1, r, 0).sum(1), contract=np.where(S < 1, r, 0).sum(1)), r


def ci(v):
    b = v[rng.integers(0, len(v), size=(10_000, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


rows, spec = [], {}
for name, g in emu.groupby("model", sort=False):
    h = round(float(g.step_h.iloc[0]), 2)
    T = h / 24
    b = base[base["map"] == BASE[h]].set_index("state").loc[g.state, scols].values
    mb, rb = metrics(b, T)
    me, re = metrics(g[scols].values, T)
    spec.setdefault(BASE[h], rb.mean(0))
    spec[name] = re.mean(0)
    for k in mb:
        d = me[k] - mb[k]
        lo, hi = ci(d)
        rows.append(dict(model=name, metric=k, base=mb[k].mean(), emu=me[k].mean(), delta=d.mean(), lo=lo, hi=hi,
                         rel=d.mean() / abs(mb[k].mean())))
df = pd.DataFrame(rows)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for a, ref, models in ((ax[0], "phi_40min", ["0_s0", "0_s0_aug", "0_s0_dag"]),
                       (ax[1], "phi_6h", ["B_s0", "B_s0_aug", "B_s0_dag"])):
    i = np.arange(1, len(spec[ref]) + 1)
    a.plot(i, spec[ref], "k", lw=2.5, label=ref.replace("phi_", "physics "))
    for m in models:
        if m in spec:
            a.plot(i, spec[m], lw=1.2, label=m)
    a.axhline(0, c="k", lw=0.5)
    a.set_xscale("log")
    a.set_yscale("symlog", linthresh=1)
    a.set(xlabel="singular value index i", ylabel=r"$\ln s_i\,/\,T$ (1/day), mean over 50 states",
          title="One-step stretching (top) and contraction (bottom)")
    a.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(D / "svd.png", dpi=130)

md = ["# Step T.1b – singular values of the one-step Jacobians", "",
      "Paired on the 50 T.1 states, l ≥ 2 block, rates ln s / T per day; Δ = emulator − physics, 95% bootstrap CI.", "",
      "| model | metric | physics | emulator | Δ | 95% CI | Δ / |physics| |", "|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['model']} | {r['metric']} | {r['base']:.3f} | {r['emu']:.3f} | {r['delta']:+.3f} | "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['rel']:+.1%} |")
md += ["", "![svd](svd.png)"]
(D / "svd_summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
