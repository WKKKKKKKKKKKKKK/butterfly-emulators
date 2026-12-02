"""RQ4: energy and enstrophy of the emulators compared with physics.

E = Σ w ζ²  with w = (1 or 2)/(l(l+1)) (energy norm used throughout),   Z = Σ w l(l+1) ζ²  (enstrophy, same constants).
Two simple measurements:
  1. One-step budget, paired: on the test states x, the change of E and Z over one step of the emulator,
     F(x), against the change over one step of the physics, y (the training target). The difference
     emulator − physics, averaged over states and converted to per day, is the energy / enstrophy the
     emulator wrongly adds (> 0) or removes (< 0) each day. Split by degree l. Works for the unstable plain models too.
  2. Climate: the stable emulators run 1 year from 20 test states; mean E and Z (days 30–365) relative to the
     truth climatology, and the enstrophy spectrum.
Writes results/T4/{conservation.csv, summary.md, t4.png}.

usage: python 4_experiments/T4_conservation.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

sys.stdout.reconfigure(encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT = em.ROOT / "results" / "T4"
OUT.mkdir(parents=True, exist_ok=True)
meta = em.load_meta()
l = np.array(meta["l"])
w = np.array(meta["energy_weights"])
wz = w * l * (l + 1)
L = np.arange(1, 32)
MODELS = ["0_s0", "0_s1", "0_s2", "0_s0_dag", "0_s1_dag", "0_s2_dag",
          "B_s0", "B_s1", "B_s2", "B_s0_dag", "B_s1_dag", "B_s2_dag"]
STABLE = ["0_s1", "0_s0_dag", "0_s1_dag", "0_s2_dag", "B_s0_dag", "B_s2_dag"]   # stable 1 yr (B.2), plain or dag
by_l = lambda q, wt: np.stack([(q[:, l == k] ** 2) @ wt[l == k] for k in L], 1)   # (n, 31)

train = em.load_states("x6h.bin")[em.split_slices(meta)["train"]]
E_truth, Z_truth = np.mean((train ** 2) @ w), np.mean((train ** 2) @ wz)
Zl_truth = by_l(train, wz).mean(0)


def step(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            out.append(model(torch.as_tensor(x[i:i + 512], dtype=torch.float32, device=dev)).double().cpu().numpy())
    return np.concatenate(out)


def rollout_states(model, x0, days, step_hours):
    n, k = round(days * 24 / step_hours), round(24 / step_hours)
    z = torch.as_tensor(x0, dtype=torch.float32, device=dev)
    out = []
    with torch.no_grad():
        for i in range(1, n + 1):
            z = model(z)
            if i % k == 0:
                out.append(z.double().cpu().numpy())
    return np.array(out)                                   # (days, batch, N)


rows, dZl, climZl = [], {}, {}
test_states = em.load_states("x6h.bin")[em.split_slices(meta)["test"]]
for name in MODELS:
    model, ck = em.load(em.ROOT / "results" / "B2_emulators" / name, dtype=torch.float32, device=dev)
    T = ck["step_hours"] / 24
    x, y = em.pairs(name[0], "test")
    x = x.astype(np.float32).astype(np.float64)            # the emulator sees float32 inputs
    f = step(model, x)
    # 1. one-step budget, per day
    dE = (((f ** 2) @ w) - ((y ** 2) @ w)) / T             # emulator − physics (E(x) cancels)
    dZ = (((f ** 2) @ wz) - ((y ** 2) @ wz)) / T
    phys_dZ = (((y ** 2) @ wz) - ((x ** 2) @ wz)) / T
    dZl[name] = (by_l(f, wz) - by_l(y, wz)).mean(0) / T / Zl_truth
    r = dict(model=name, dE_pct_day=100 * dE.mean() / E_truth, dZ_pct_day=100 * dZ.mean() / Z_truth,
             phys_dZ_rms_pct_day=100 * phys_dZ.std() / Z_truth)
    # 2. climate of the stable models
    if name in STABLE:
        s = rollout_states(model, test_states[np.arange(0, 20 * 36, 36)], 365, ck["step_hours"])[30:]
        s = s.reshape(-1, s.shape[-1])
        r.update(E_clim=np.mean((s ** 2) @ w) / E_truth, Z_clim=np.mean((s ** 2) @ wz) / Z_truth)
        climZl[name] = by_l(s, wz).mean(0) / Zl_truth
    rows.append(r)
    print(r, flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "conservation.csv", index=False)
df["version"] = df.model.str.replace(r"_s\d", "", regex=True)

md = ["# RQ4 – energy and enstrophy of the emulators", "",
      "One-step budget on the test states (paired): mean of [change over one emulator step − change over one physics step], "
      "per day, in % of the climatological mean E or Z. > 0: the emulator adds energy/enstrophy that physics removes. "
      "For scale, the rms of the physical enstrophy tendency itself is given. Climate: stable models, 1-year rollouts "
      "from 20 test states, days 30–365, relative to the truth.", "",
      "| model | ΔE (%/day) | ΔZ (%/day) | rms physical dZ/dt (%/day) | climate E / truth | climate Z / truth |",
      "|---|---|---|---|---|---|"]
for _, r in df.iterrows():
    c = lambda k: f"{r[k]:.3f}" if k in r and np.isfinite(r[k]) else "unstable"
    md.append(f"| {r.model} | {r.dE_pct_day:+.3f} | {r.dZ_pct_day:+.3f} | {r.phys_dZ_rms_pct_day:.2f} | {c('E_clim')} | {c('Z_clim')} |")
md += ["", "Seeds, mean ± sd:", "", "| version | ΔE (%/day) | ΔZ (%/day) |", "|---|---|---|"]
for v, g in df.groupby("version", sort=False):
    md.append(f"| {v} | {g.dE_pct_day.mean():+.3f} ± {g.dE_pct_day.std():.3f} | {g.dZ_pct_day.mean():+.3f} ± {g.dZ_pct_day.std():.3f} |")
md += ["", "![t4](t4.png)"]
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for j, e in enumerate(["0", "B"]):
    for name, v in dZl.items():
        if name[0] == e:
            ax[j].plot(L[1:], 100 * v[1:], ls="--" if "dag" not in name else "-", label=name)
    ax[j].axhline(0, c="k", lw=0.6)
    ax[j].set(xlabel="degree l", ylabel="enstrophy error per day (% of climatological $Z_l$)",
              title=f"One-step enstrophy budget, emulator {e} − physics")
ax[2].semilogy(L[1:], np.ones(30), "k", lw=2, label="truth")
for name, v in climZl.items():
    ax[2].semilogy(L[1:], v[1:], label=name)
ax[2].set(xlabel="degree l", ylabel="climatological $Z_l$ / truth", title="Climate enstrophy spectrum (stable models)")
for a in ax:
    a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "t4.png", dpi=130)
