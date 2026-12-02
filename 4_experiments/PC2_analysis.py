"""Step PC.2: error growth of the filtered maps (butterfly fingerprint of a known dissipation).

Reads results/PC2/ (4_experiments/PC2_twins.jl); writes results/PC2/{summary.md, pc2.png}.
E_sat = 2 × the map's own climatological anomaly energy. T_p = min{t : E(t) ≥ γ E_sat}, γ = 0.5,
bootstrap 95% interval over the 20 initial times. Growth rate: slope of ln E(t) of the mean curve
while 1e-4 ≤ E/E_sat ≤ 1e-1 (ε = 1e-5), halved to give an amplitude rate comparable to λ1.
"""
import json
import warnings
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
RES = ROOT / "results" / "PC2"
filters = json.loads((RES / "filters.json").read_text())
rng = np.random.default_rng(0)
warnings.filterwarnings("ignore", "All-NaN slice")
ORDER = ["base", "S180", "M", "U", "S60"]
LABEL = {"base": "base", "S180": "S: ∇⁸ (small scales)", "M": "M: ∇² (mid scales)", "U": "U: uniform", "S60": "S strong: ∇⁸"}


def fmt_tp(tp, ci):
    return "> 120" if np.isnan(tp) else f"{tp:.0f} [{ci[0]:.0f}, {ci[1]:.0f}]"


def horizon(E, t, level):
    m = E.mean(0)
    i = np.argmax(m >= level)
    return t[i] if m[i] >= level else np.nan


clim0 = json.loads((RES / "base" / "clim.json").read_text())
rows = []
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
for name in ORDER:
    clim = json.loads((RES / name / "clim.json").read_text())
    err = pd.read_csv(RES / name / "error.csv")
    spec = pd.read_csv(RES / name / "clim_spectrum.csv")
    E_sat = 2 * clim["E_anom"]
    row = dict(map=name, dsigma=filters[name]["dsigma_per_day"], E_mean_rel=clim["E_mean"] / clim0["E_mean"],
               E_anom_rel=clim["E_anom"] / clim0["E_anom"])
    for eps, g in err.groupby("eps"):
        piv = g.pivot(index="ic", columns="t_days", values="E")
        t, E = piv.columns.to_numpy(), piv.to_numpy()
        tag = "small" if eps < 1e-3 else "large"
        row[f"Tp_{tag}"] = horizon(E, t, 0.5 * E_sat)
        row[f"Tp_{tag}_ci"] = np.nanpercentile([horizon(E[rng.integers(0, len(E), len(E))], t, 0.5 * E_sat)
                                                for _ in range(2000)], [2.5, 97.5])
        a = ax[0, 0 if tag == "small" else 1]
        a.semilogy(t, E.mean(0) / E_sat, label=LABEL[name])
        if tag == "small":
            r = E.mean(0) / E_sat
            sel = (r >= 1e-4) & (r <= 1e-1)
            row["growth"] = np.polyfit(t[sel], np.log(r[sel]), 1)[0] / 2 if sel.sum() > 3 else np.nan
            cols = [f"E_{l}" for l in range(1, 32)]
            for day, a2 in ((10, ax[1, 1]), (30, ax[1, 2])):
                s = g[g.t_days == day][cols].mean().to_numpy()
                a2.loglog(range(1, 32), s / s.sum(), label=LABEL[name])
    ax[0, 2].loglog(spec.l, spec.E_l, label=LABEL[name])
    f = np.array(filters[name]["f_l"])
    ax[1, 0].semilogy(range(1, 32), np.maximum(-np.log(f[1:]) * 4, 1e-12), label=LABEL[name])
    rows.append(row)

for a, title in zip(ax[0, :2], [r"$\varepsilon = 10^{-5}$", r"$\varepsilon = 10^{-1}$"]):
    a.axhline(0.5, c="k", lw=0.6, ls=":")
    a.set(xlabel="days", ylabel=r"$E(t)/E_{sat}$ (own climate)", title=f"Mean error energy, {title}")
    a.legend(fontsize=7, frameon=False)
ax[0, 2].set(xlabel="degree l", ylabel=r"$E_l$", title="Climatological energy spectrum")
ax[0, 2].legend(fontsize=7, frameon=False)
ax[1, 0].set(xlabel="degree l", ylabel="extra damping (1/day)", title="Filters (−ln f_l per day)", ylim=(1e-6, 1e2))
ax[1, 0].legend(fontsize=7, frameon=False)
for a, day in ((ax[1, 1], 10), (ax[1, 2], 30)):
    a.set(xlabel="degree l", ylabel=r"$E_l / E$", title=fr"Normalized error spectrum, day {day}, $\varepsilon = 10^{{-5}}$")
    a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(RES / "pc2.png", dpi=130)

md = ["# Step PC.2 – butterfly fingerprint of a known dissipation (20 initial times, 120 days)", "",
      "Δσ exact (1/day). Energies relative to the base map. T_p in days, γ = 0.5 of the map's own E_sat, "
      "bootstrap 95% interval. Growth: amplitude growth rate (1/day) of the ε = 1e-5 error.", "",
      "| map | Δσ | mean energy | anomaly energy | T_p (ε = 1e-5) | T_p (ε = 1e-1) | growth rate |", "|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {LABEL[r['map']]} | {r['dsigma']:.0f} | {r['E_mean_rel']:.2f} | {r['E_anom_rel']:.2f} | "
              f"{fmt_tp(r['Tp_small'], r['Tp_small_ci'])} | {fmt_tp(r['Tp_large'], r['Tp_large_ci'])} | {r['growth']:.3f} |")
md += ["", "U collapses to the steady forced flow (anomaly energy ≈ 0, spectrum only at the forced degrees l = 2, 4, 6, 8): "
       "no chaos, so its T_p and growth rate are not defined in the usual sense.", "", "![pc2](pc2.png)"]
(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
