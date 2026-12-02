"""Step T.2 analysis: error growth and predictability of the stable emulators vs the physical model.

Physical baseline: results/PC2/base (Φ_6h, same protocol). Emulators: results/T2/<model>.
Definitions as in PC.2: E_sat = 2 × own climatological anomaly energy; T_p = first day the mean error
reaches γ E_sat (γ = 0.5), bootstrap 95% interval over the 20 initial times; growth = half the slope of
ln E of the mean ε = 1e-5 curve while 1e-4 ≤ E/E_sat ≤ 1e-1 (amplitude rate, comparable to λ1).
Δσ of each emulator from results/T1/summary (T.1, seed 0).
Writes results/T2/{summary.md, t2.png}.

usage: python 4_experiments/T2_analysis.py
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
RES = ROOT / "results" / "T2"
rng = np.random.default_rng(0)
warnings.filterwarnings("ignore", "All-NaN slice")
RUNS = [("physics", ROOT / "results" / "PC2" / "base")] + [(p.name, p) for p in sorted(RES.iterdir())
                                                            if (p / "error.csv").exists()]
ds = pd.read_csv(ROOT / "results" / "T1" / "delta_sigma.csv").groupby("model").dsigma.mean()
sb = pd.read_csv(ROOT / "results" / "T1" / "delta_sigma.csv").groupby("model").sigma_base.mean()


def horizon(E, t, level):
    m = E.mean(0)
    i = np.argmax(m >= level)
    return t[i] if m[i] >= level else np.nan


def growth(E, t, E_sat):
    r = E.mean(0) / E_sat
    sel = (r >= 1e-4) & (r <= 1e-1)
    return np.polyfit(t[sel], np.log(r[sel]), 1)[0] / 2 if sel.sum() > 3 else np.nan


clim0 = json.loads((RUNS[0][1] / "clim.json").read_text())
rows = []
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
for name, d in RUNS:
    if not (d / "error.csv").exists():
        continue
    clim = json.loads((d / "clim.json").read_text())
    err = pd.read_csv(d / "error.csv")
    spec = pd.read_csv(d / "clim_spectrum.csv")
    E_sat = 2 * clim["E_anom"]
    row = dict(model=name, dsigma=ds.get(name, 0.0), dsigma_rel=ds.get(name, 0.0) / sb.get(name, 1.0),
               E_mean_rel=clim["E_mean"] / clim0["E_mean"], E_anom_rel=clim["E_anom"] / clim0["E_anom"])
    for eps, g in err.groupby("eps"):
        piv = g.pivot(index="ic", columns="t_days", values="E")
        t, E = piv.columns.to_numpy(), piv.to_numpy()
        tag = "small" if eps < 1e-3 else "large"
        div = ~np.isfinite(E).all(1) | (np.nanmax(E, 1) > 5 * E_sat)   # diverged runs (blow-ups) excluded
        row[f"ndiv_{tag}"] = int(div.sum())
        E = E[~div]
        row[f"Tp_{tag}"] = horizon(E, t, 0.5 * E_sat)
        boot = [horizon(E[rng.integers(0, len(E), len(E))], t, 0.5 * E_sat) for _ in range(2000)]
        row[f"Tp_{tag}_ci"] = np.nanpercentile(boot, [2.5, 97.5])
        ax[0, 0 if tag == "small" else 1].semilogy(t, E.mean(0) / E_sat, label=name)
        if tag == "small":
            row["growth"] = growth(E, t, E_sat)
            gb = [growth(E[rng.integers(0, len(E), len(E))], t, E_sat) for _ in range(2000)]
            row["growth_ci"] = np.nanpercentile(gb, [2.5, 97.5])
            cols = [f"E_{k}" for k in range(1, 32)]
            for day, a2 in ((5, ax[1, 1]), (20, ax[1, 2])):
                s = g[g.t_days == day][cols].mean().to_numpy()
                a2.loglog(range(2, 32), s[1:] / s.sum(), label=name)
    ax[0, 2].loglog(spec.l[1:], spec.E_l[1:], label=name)
    rows.append(row)

for a, title in zip(ax[0, :2], [r"$\varepsilon = 10^{-5}$", r"$\varepsilon = 10^{-1}$"]):
    a.axhline(0.5, c="k", lw=0.6, ls=":")
    a.set(xlabel="days", ylabel=r"$E(t)/E_{sat}$ (own climate)", title=f"Mean error energy, {title}")
    a.legend(fontsize=8, frameon=False)
ax[0, 2].set(xlabel="degree l", ylabel=r"$E_l$", title="Climatological energy spectrum (l ≥ 2)")
ax[0, 2].legend(fontsize=8, frameon=False)
df = pd.DataFrame(rows)
for _, r in df.iterrows():
    ax[1, 0].errorbar(100 * r.dsigma_rel, r.growth, yerr=[[r.growth - r.growth_ci[0]], [r.growth_ci[1] - r.growth]],
                      fmt="o", capsize=4, label=r.model)
ax[1, 0].set(xlabel=r"$\Delta\sigma/\sigma_{base}$ (%, T.1)", ylabel="error growth rate (1/day)",
             title="Dissipation deficit vs error growth")
ax[1, 0].legend(fontsize=8, frameon=False)
for a, day in ((ax[1, 1], 5), (ax[1, 2], 20)):
    a.set(xlabel="degree l", ylabel=r"$E_l / E$", title=fr"Normalized error spectrum, day {day}, $\varepsilon = 10^{{-5}}$")
    a.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(RES / "t2.png", dpi=130)


def fmt_tp(tp, c):
    return "> 120" if np.isnan(tp) else f"{tp:.0f} [{c[0]:.0f}, {c[1]:.0f}]"


md = ["# Step T.2 – butterfly experiments with the stable emulators (20 initial times, 120 days)", "",
      "Physics = PC.2 base (Φ_6h). Each run in its own climate; T_p in days (γ = 0.5 of own E_sat), bootstrap 95% CI; "
      "growth = amplitude growth rate (1/day) of the ε = 1e-5 error with 95% CI; Δσ from T.1 (same model); diverged runs (non-finite or E > 5 E_sat) excluded.", "",
      "| model | Δσ/σ_base (T.1) | mean energy | anomaly energy | growth rate | T_p (ε = 1e-5) | T_p (ε = 1e-1) | diverged runs (1e-5/1e-1) |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['model']} | {100 * r['dsigma_rel']:+.2f}% | {r['E_mean_rel']:.2f} | {r['E_anom_rel']:.2f} | "
              f"{r['growth']:.3f} [{r['growth_ci'][0]:.3f}, {r['growth_ci'][1]:.3f}] | "
              f"{fmt_tp(r['Tp_small'], r['Tp_small_ci'])} | {fmt_tp(r['Tp_large'], r['Tp_large_ci'])} | {r['ndiv_small']}/{r['ndiv_large']} |")
md += ["", "![t2](t2.png)"]
(RES / "summary.md").write_text("\n".join(md), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(md))
