"""Step T.3 analysis: Lyapunov spectra of the emulators and their baselines, along the same trajectory.

Three numbers per map, each answering one question:
  λ1            leading exponent: is the emulator's chaos weaker or stronger?           (H_B, T.2)
  Σλ            sum of all exponents = −σ along the trajectory; checked against ln|det J| (B.3)
  pair sums     s_i = λ_i + λ_{N+1−i}, i = 1..20 (both ends of the spectrum): mean and spread.
                H_B predicts pair sums closer to a constant than the baseline (smaller spread).
Seeds are summarized as mean ± sd per version. Writes results/T3/{summary.md, t3.png}.

usage: python 4_experiments/T3_analysis.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parents[2] / "results" / "T3"
K = 20


def load(name):
    lam = pd.read_csv(D / f"spectrum_{name}.csv")["lambda"].to_numpy()
    chk = (D / f"check_{name}.txt").read_text()
    ld = float(re.search(r"mean ln\|det J\| / T \(1/day\): (\S+)", chk).group(1))
    dev = float(re.search(r"\|ln\|det J\|\|: (\S+)", chk).group(1))
    s = lam[:K] + lam[::-1][:K]
    return dict(lam=lam, lambda1=lam[0], n_pos=int((lam > 0).sum()), sum=lam.sum(), logdet=ld, qr_dev=dev,
                pair_mean=s.mean(), pair_sd=s.std(ddof=1), pairs=lam[: len(lam) // 2] + lam[::-1][: len(lam) // 2])


rows = []
for f in sorted(D.glob("spectrum_*.csv")):
    name = f.stem.removeprefix("spectrum_")
    r = load(name)
    base = name.startswith("phi")
    r.update(model=name, base="phi_40min" if name == "phi_40min" or name.startswith("0_") else "phi_6h",
             version="physics" if base else re.sub(r"_s\d+", "", name))
    rows.append(r)
df = pd.DataFrame(rows)
b = df[df.version == "physics"].set_index("base")
df["dsigma_rel"] = -(df["sum"] - df.base.map(b["sum"])) / -df.base.map(b["sum"])   # Δσ / σ_base

md = ["# Step T.3 – Lyapunov spectra along the baseline trajectory (80 days after 10 days of alignment)", "",
      "λ in 1/day on the l ≥ 2 block (1020 exponents). Σλ = −σ; 'check' = max per-step relative difference between "
      f"Σ ln|R_ii| and ln|det J| (B.3). Pair sums s_i = λ_i + λ_(N+1−i), i = 1..{K}.", "",
      "| model | λ1 | positive exponents | Σλ | Δσ/σ_base | pair sums: mean | pair sums: spread (sd) | B.3 check |",
      "|---|---|---|---|---|---|---|---|"]
for _, r in df.sort_values(["base", "version", "model"]).iterrows():
    md.append(f"| {r.model} | {r.lambda1:.3f} | {r.n_pos} | {r['sum']:.1f} | {100 * r.dsigma_rel:+.2f}% | "
              f"{r.pair_mean:.3f} | {r.pair_sd:.3f} | {r.qr_dev:.1e} |")
g = df[df.version != "physics"].groupby("version")
md += ["", "Seeds, mean ± sd:", "", "| version | λ1 | Δσ/σ_base | pair-sum spread | n |", "|---|---|---|---|---|"]
for v, x in g:
    md.append(f"| {v} | {x.lambda1.mean():.3f} ± {x.lambda1.std():.3f} | {100 * x.dsigma_rel.mean():+.2f}% ± "
              f"{100 * x.dsigma_rel.std():.2f} | {x.pair_sd.mean():.3f} ± {x.pair_sd.std():.3f} | {len(x)} |")
for k, r in b.iterrows():
    md.append(f"| physics ({k}) | {r.lambda1:.3f} | 0 | {r.pair_sd:.3f} | 1 |")
md += ["", "![t3](t3.png)"]
(D / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for j, base in enumerate(["phi_40min", "phi_6h"]):
    for _, r in df[df.base == base].sort_values("model").iterrows():
        kw = dict(c="k", lw=2, label=f"physics ({base})") if r.version == "physics" else dict(lw=0.9, label=r.model)
        ax[0, j].plot(np.arange(1, 61), r.lam[:60], **kw)
        ax[1, j].plot(np.arange(1, K + 1), r.pairs[:K], "o-", ms=3, **kw)
    ax[0, j].axhline(0, c="k", lw=0.5)
    ax[0, j].set(xlabel="index i", ylabel=r"$\lambda_i$ (1/day)", title=f"Leading 60 exponents, {base} and its emulators")
    ax[1, j].set(xlabel="pair index i", ylabel=r"$\lambda_i+\lambda_{N+1-i}$ (1/day)", title=f"Pair sums at the ends, {base}")
    for a in ax[:, j]:
        a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(D / "t3.png", dpi=130)
