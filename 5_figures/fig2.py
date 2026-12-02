"""Figure 1: contraction is set by the smallest scales, and only large-scale damping changes T_p.

(a) per-degree contribution to sigma of the 6 h physics map (dof-weighted, analytic linear rate),
    results/A1_analytic/analytic.json (dt = 40 min, hyperdiffusion 4 h)
(b) extra damping per degree of the three PC.2 filters, all with the same Delta sigma = 463 / day,
    results/PC2/filters.json
(c) mean error energy (U omitted: it collapses to the steady forced flow) of the twin runs (eps = 1e-5, 20 initial times), results/PC2/<map>/error.csv,
    normalized by E_sat = 2 E_anom of the base map for every map
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import RES, TEXTWIDTH, PHYS, GREY, panel_labels, save

FILT = {"S180": ("S: small scales", "#CC79A7", "-"), "M": ("M: mid scales", "#E69F00", "-"),
        "U": ("U: uniform", GREY, "-")}

# (a)
a = json.loads((RES / "A1_analytic" / "analytic.json").read_text())["dt40_hd4"]
l = np.array(a["l"])
c = (2 * l + 1) * np.array(a["rate_phi"])          # contribution of degree l to sigma (1/day)
keep = l >= 2
share20 = c[keep & (l > 20)].sum() / c[keep].sum()

# (b)
filt = json.loads((RES / "PC2" / "filters.json").read_text())

# (c)
E_sat = 2 * json.loads((RES / "PC2" / "base" / "clim.json").read_text())["E_anom"]


def mean_error(name):
    g = pd.read_csv(RES / "PC2" / name / "error.csv")
    g = g[g.eps < 1e-3]
    piv = g.pivot(index="ic", columns="t_days", values="E")
    return piv.columns.to_numpy(), piv.to_numpy().mean(0) / E_sat


fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.4))

ax[0].bar(l[keep], c[keep], width=0.8, color=[GREY if v <= 20 else "black" for v in l[keep]])
ax[0].set_yscale("log")
ax[0].set(xlabel="degree $l$", ylabel=r"contribution to $\sigma$ (day$^{-1}$)", xlim=(1, 32))
ax[0].legend(handles=[Patch(color=GREY, lw=0, label=r"$l\leq20$"), Patch(color="black", lw=0, label="$l>20$")],
             loc="upper left", handlelength=1.2)
ax[0].text(0.04, 0.70, f"{100 * share20:.0f}% of $\\sigma$\nfrom $l>20$", transform=ax[0].transAxes, va="top")

for k, (lab, col, ls) in FILT.items():
    f = np.array(filt[k]["f_l"])
    ax[1].semilogy(np.arange(1, 32), -np.log(f[1:]) * 4, color=col, ls=ls, label=lab)
ax[1].set(xlabel="degree $l$", ylabel=r"extra damping (day$^{-1}$)", xlim=(1, 32), ylim=(1e-5, 30))
ax[1].text(0.04, 0.97, r"all: $\Delta\sigma = 463$ day$^{-1}$", transform=ax[1].transAxes, va="top")

t, e = mean_error("base")
ax[2].semilogy(t, e, label="no filter", **PHYS)
for k, (lab, col, ls) in FILT.items():
    if k == "U":                                   # collapses to the steady forced flow: no error growth
        continue
    t, e = mean_error(k)
    ax[2].semilogy(t, e, color=col, ls=ls, label=lab.split(":")[0])
ax[2].axhline(0.5, color=GREY, lw=0.6, ls=":")
ax[2].set(xlabel="time (days)", ylabel=r"error energy / $E_\mathrm{sat}$", xlim=(0, 120), ylim=(1e-7, 3))
ax[2].text(0.97, 0.05, "U: steady flow, no chaos", transform=ax[2].transAxes, ha="right", va="bottom", color=GREY)
fig.legend(handles=[Line2D([], [], label="no filter", **PHYS)]
           + [Line2D([], [], color=col, ls=ls, label=lab) for lab, col, ls in FILT.values()],
           loc="outside upper center", ncol=4)

panel_labels(ax)
save(fig, "fig2")
