"""Small-scale-only butterfly experiment: does an error that starts at l >= 21 reach the large scales
as fast in the stabilized emulators as in physics?

Same initial times and protocol as T.2; perturbation ε = 1e-5 on l >= 21 only (results/T2_small/<model>).
Compared with the white-noise ε = 1e-5 runs of T.2 (results/PC2/base for physics, results/T2/<model>).
Per model: T_p (mean error reaches 0.5 E_sat) for both perturbations, and the delay T_p(small) − T_p(white).
Writes results/T2_small/{summary.md, t2_small.png}.

usage: python 4_experiments/T2_small_analysis.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
S = ROOT / "results" / "T2_small"
MODELS = ["physics", "0_s0_dag", "0_s1_dag", "0_s2_dag", "B_s0_dag", "B_s1_dag", "B_s2_dag"]
white_dir = lambda m: ROOT / "results" / ("PC2/base" if m == "physics" else f"T2/{m}")


def curves(d, E_sat):
    g = pd.read_csv(d / "error.csv")
    g = g[g.eps < 1e-3]
    piv = g.pivot(index="ic", columns="t_days", values="E")
    E = piv.to_numpy()
    E = E[np.isfinite(E).all(1) & (np.nanmax(E, 1) < 5 * E_sat)]          # diverged runs excluded, as in T.2
    return piv.columns.to_numpy(), E.mean(0) / E_sat, len(piv) - len(E)


def tp(t, m):
    i = np.argmax(m >= 0.5)
    return t[i] if m[i] >= 0.5 else np.nan


rows = []
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for name in MODELS:
    if not (S / name / "error.csv").exists():
        continue
    E_sat = 2 * json.loads((white_dir(name) / "clim.json").read_text())["E_anom"]
    t, ms, nds = curves(S / name, E_sat)
    tw, mw, _ = curves(white_dir(name), E_sat)
    rows.append(dict(model=name, Tp_white=tp(tw, mw), Tp_small=tp(t, ms), n_div=nds, E_day5=ms[5], E_day0=ms[0]))
    kw = dict(c="k", lw=2) if name == "physics" else dict(lw=1)
    ax[0].semilogy(t, ms, label=name, **kw)
    ax[1].semilogy(t, ms / np.interp(t, tw, mw), label=name, **kw)
df = pd.DataFrame(rows)
df["delay"] = df.Tp_small - df.Tp_white
ax[0].axhline(0.5, c="k", lw=0.6, ls=":")
ax[0].set(xlabel="days", ylabel=r"mean $E_{err}/E_{sat}$", title=r"Perturbation only at $l\geq21$, $\varepsilon=10^{-5}$")
ax[1].axhline(1, c="k", lw=0.6)
ax[1].set(xlabel="days", ylabel="small-scale / white-noise error", title="Relative to the white-noise runs of T.2")
for a in ax:
    a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(S / "t2_small.png", dpi=130)

md = ["# Small-scale-only butterfly experiment", "",
      "ε = 1e-5 of the climatological anomaly energy, only on l ≥ 21; same 20 initial times and 120-day runs as T.2. "
      "T_p = first day the mean error reaches 0.5 E_sat; 'white' = the T.2 runs with white noise on all scales.", "",
      "| model | error at day 5 / E_sat | T_p small-scale (d) | T_p white (d) | delay (d) | diverged runs |",
      "|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    md.append(f"| {r.model} | {r.E_day5:.1e} | {r.Tp_small:.0f} | {r.Tp_white:.0f} | {r.delay:+.0f} | {r.n_div} |")
md += ["", "![t2_small](t2_small.png)"]
(S / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
