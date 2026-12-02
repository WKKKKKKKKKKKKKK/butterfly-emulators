"""Figure 3: error growth of the stable emulators does not follow Delta sigma.

(a) mean error energy / E_sat (own climate, E_sat = 2 E_anom), eps = 1e-5, 20 initial times:
    physics T31 (PC.2 base), T85 truth (truth of C), and the DAgger emulators (line = mean over 3 seeds,
    band = range over seeds). results/PC2/base, results/T2/<model>
(b) T_p (mean error reaches 0.5 E_sat) against Delta sigma / sigma_phys (T.1) for every DAgger emulator and
    physics; error bars = bootstrap 95% interval over the 20 initial times. Dashed line: T_p of the T85 truth.
(c) extra time a small-scale-only perturbation (l >= 21) needs: T_p(small-scale) - T_p(white noise);
    bar = mean over seeds, error bar = range. results/T2_small/summary.md
Diverged runs (non-finite or > 5 E_sat) are excluded, as in T.2.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from style import RES, TEXTWIDTH, EMU, GREY, panel_labels, save

rng = np.random.default_rng(0)
FAM = {"0": [f"0_s{s}_dag" for s in range(3)], "B": [f"B_s{s}_dag" for s in range(3)],
       "C": [f"C_s{s}_dag" for s in range(3)]}
DIRS = {"physics": RES / "PC2" / "base", "T85": RES / "T2" / "physics_T85"}
DIRS.update({m: RES / "T2" / m for ms in FAM.values() for m in ms})


def curves(d):
    E_sat = 2 * json.loads((d / "clim.json").read_text())["E_anom"]
    g = pd.read_csv(d / "error.csv")
    piv = g[g.eps < 1e-3].pivot(index="ic", columns="t_days", values="E")
    E = piv.to_numpy()
    E = E[np.isfinite(E).all(1) & (np.nanmax(E, 1) < 5 * E_sat)]
    return piv.columns.to_numpy(), E / E_sat


def tp(E, t):
    m = E.mean(0)
    i = np.argmax(m >= 0.5)
    return t[i] if m[i] >= 0.5 else np.nan


data = {k: curves(d) for k, d in DIRS.items()}
TP = {}
for k, (t, E) in data.items():
    boot = [tp(E[rng.integers(0, len(E), len(E))], t) for _ in range(2000)]
    TP[k] = (tp(E, t), *np.nanpercentile(boot, [2.5, 97.5]))
ds = pd.read_csv(RES / "T1" / "delta_sigma.csv")
rel = (ds.groupby("model").dsigma.mean() / ds.groupby("model").sigma_base.mean()) * 100

fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1.1, 0.75]))

# (a)
for e, ms in FAM.items():
    t = data[ms[0]][0]
    M = np.array([data[m][1].mean(0) for m in ms])
    ax[0].fill_between(t, M.min(0), M.max(0), color=EMU[e], alpha=0.25, lw=0)
    ax[0].semilogy(t, M.mean(0), color=EMU[e], lw=1.0, label=f"{e} DAgger")
t, E = data["physics"]
ax[0].semilogy(t, E.mean(0), color="black", lw=1.4, label="physics T31")
t, E = data["T85"]
ax[0].semilogy(t, E.mean(0), color="black", lw=1.1, ls=(0, (3, 1.5)), label="T85 truth")
ax[0].axhline(0.5, color=GREY, lw=0.6, ls=":")
ax[0].set(xlabel="time (days)", ylabel=r"error energy / $E_\mathrm{sat}$", xlim=(0, 120), ylim=(1e-6, 3))

# (b)
ax[1].axhline(TP["T85"][0], color="black", lw=0.9, ls=(0, (3, 1.5)))
ax[1].text(10.8, TP["T85"][0] + 0.4, "T85 truth", ha="right", va="bottom", fontsize=7)
p = TP["physics"]
ax[1].errorbar(0, p[0], yerr=[[p[0] - p[1]], [p[2] - p[0]]], fmt="s", color="black", ms=4, elinewidth=0.7,
               capsize=1.5, label="physics T31")
for e, ms in FAM.items():
    for j, m in enumerate(ms):
        v = TP[m]
        ax[1].errorbar(rel[m], v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=EMU[e], ms=3.5,
                       elinewidth=0.7, capsize=1.5, label=f"{e} DAgger" if j == 0 else None)
ax[1].set(xlabel=r"$\Delta\sigma/\sigma_\mathrm{phys}$ (%)", ylabel=r"$T_p$ (days)", ylim=(34, 54),
          yticks=range(35, 55, 5))

# (c)
import re
delay = {}
for line in (RES / "T2_small" / "summary.md").read_text(encoding="utf-8").splitlines():
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) == 6 and re.match(r"^(physics|0_s\d_dag|B_s\d_dag)$", c[0]):
        delay[c[0]] = float(c[4])                 # column "delay (d)"
bars = [("physics", ["physics"], "black"), ("0 DAgger", FAM["0"], EMU["0"]), ("B DAgger", FAM["B"], EMU["B"])]
for i, (lab, ms, col) in enumerate(bars):
    v = np.array([delay[m] for m in ms])
    ax[2].bar(i, v.mean(), width=0.6, color=col, alpha=0.8 if lab != "physics" else 1, lw=0)
    if len(v) > 1:
        ax[2].errorbar(i, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none",
                       ecolor="black", elinewidth=0.7, capsize=2)
ax[2].set_xticks(range(len(bars)), ["physics", "0\nDAgger", "B\nDAgger"])
ax[2].set(ylabel="delay of small-scale\nperturbation (days)", ylim=(0, 8))

fig.legend(handles=[Line2D([], [], color=EMU[e], marker="o", ms=3.5, label=f"{e} DAgger") for e in "0BC"]
           + [Line2D([], [], color="black", lw=1.4, marker="s", ms=4, label="physics T31"),
              Line2D([], [], color="black", lw=1.1, ls=(0, (3, 1.5)), label="T85 truth (reference for C)")],
           loc="outside upper center", ncol=5)
panel_labels(ax)
save(fig, "fig4")
