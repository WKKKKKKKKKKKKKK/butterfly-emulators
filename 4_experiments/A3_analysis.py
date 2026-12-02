"""Step A.3: error growth and predictability horizon of the 4 Part A configurations.

Reads results/A3_twins/<config>/{clim.json, error.csv} (4_experiments/A3_twins.jl) and
results/A1_analytic/analytic.json; writes results/A3_twins/{summary.md, a3.png}.

E(t) is the energy of the difference, averaged over the 20 initial times; E_sat = 2 × the
climatological anomaly energy (two independent states); T_p = min{t : E(t) ≥ γ E_sat} with
γ = 0.5 and 1/√2, bootstrap 95% interval over the initial times.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
RES = ROOT / "results" / "A3_twins"
an = json.loads((ROOT / "results" / "A1_analytic" / "analytic.json").read_text())
rng = np.random.default_rng(0)
GAMMAS = [0.5, 1 / np.sqrt(2)]


def horizon(E_runs, t, level):
    """T_p of the mean curve of E_runs (n_ic × n_t)."""
    m = E_runs.mean(0)
    i = np.argmax(m >= level)
    return t[i] if m[i] >= level else np.nan


configs = [d for d in sorted(RES.iterdir()) if (d / "error.csv").exists()]
rows = []
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for d in configs:
    clim = json.loads((d / "clim.json").read_text())
    err = pd.read_csv(d / "error.csv")
    E_sat = 2 * clim["E_anom"]
    for eps, g in err.groupby("eps"):
        piv = g.pivot(index="ic", columns="t_days", values="E")
        t, E = piv.columns.to_numpy(), piv.to_numpy()
        row = dict(config=d.name, eps=eps, dt=clim["dt"], E_sat=E_sat,
                   E_late=E[:, t >= t.max() - 20].mean() / E_sat,
                   sigma_cont=an[d.name]["sigma_cont"], sigma_phi=an[d.name]["sigma_phi_linear"])
        for gam in GAMMAS:
            boot = [horizon(E[rng.integers(0, len(E), len(E))], t, gam * E_sat) for _ in range(2000)]
            row[f"Tp_{gam:.2f}"] = horizon(E, t, gam * E_sat)
            row[f"Tp_{gam:.2f}_ci"] = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(row)
        ax[0 if eps < 1e-3 else 1].semilogy(t, E.mean(0) / E_sat, label=d.name)
    if d.name == "dt40_hd4":
        g = err[err.eps < 1e-3]
        cols = [f"E_{l}" for l in range(1, 32)]
        for day, c in zip([0, 10, 20, 30, 40, 60, 90], plt.cm.viridis(np.linspace(0, 1, 7))):
            ax[2].loglog(range(1, 32), g[g.t_days == day][cols].mean().to_numpy(), c=c, label=f"day {day}")
for a, title in zip(ax[:2], [r"$\varepsilon = 10^{-5}$", r"$\varepsilon = 10^{-1}$"]):
    for gam in GAMMAS:
        a.axhline(gam, c="k", lw=0.6, ls=":")
    a.set(xlabel="days", ylabel=r"$E(t)/E_{sat}$", title=f"Mean error energy, {title}")
    a.legend(fontsize=7, frameon=False)
ax[2].set(xlabel="degree l", ylabel=r"$E_l(t)$", title=r"Error spectrum, dt40_hd4, $\varepsilon = 10^{-5}$")
ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(RES / "a3.png", dpi=140)

df = pd.DataFrame(rows)
md = ["# Step A.3 – twin runs of the discrete model (20 initial times, 120 days)", "",
      "T_p in days (bootstrap 95% interval over initial times); σ from A.1 (1/day).", "",
      "| config | Δt (s) | σ continuous | σ Φ_6h | ε | T_p (γ = 0.5) | T_p (γ = 1/√2) | E over last 20 days / E_sat |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    ci5, ci7 = r["Tp_0.50_ci"], r["Tp_0.71_ci"]
    md.append(f"| {r['config']} | {r['dt']:.0f} | {r['sigma_cont']:.0f} | {r['sigma_phi']:.0f} | {r['eps']:.0e} | "
              f"{r['Tp_0.50']:.1f} [{ci5[0]:.1f}, {ci5[1]:.1f}] | {r['Tp_0.71']:.1f} [{ci7[0]:.1f}, {ci7[1]:.1f}] | {r['E_late']:.2f} |")
md += ["", "![a3](a3.png)"]
(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
