"""Step T.2: butterfly experiments with the stable emulators (same protocol as PC.2).

For each emulator, in its own climate: 1-year spin-up from the first test state, 1 year of 6-hourly
climatology (E_anom, E_mean, spectrum), then 20 initial times 10 days apart; at each, a control run
and two perturbed runs with ε ∈ {1e-5, 1e-1} of the emulator's own climatological anomaly energy,
120 days, all with the same emulator. Daily error energy, total and per degree.
Perturbations are random on the l >= 2 dof only (the emulators keep the l = 1 round-off dof fixed, so
an l = 1 perturbation would never evolve); PC.2 perturbed all dof, which for the physical map makes no
difference (3 of 1023 dof, damped).
The physical baseline is results/PC2/base (Φ_6h, same protocol).
All 20 × 3 trajectories run as one float32 batch on the GPU (TF32 off).
Outputs to results/T2/<model>/{clim.json, clim_spectrum.csv, error.csv} in the PC.2 format.

usage: python 4_experiments/T2_twins.py [--small] [model ...]   (default: 0_s0_aug 0_s0_dag B_s0_dag)
  --small   small-scale-only experiment: one perturbation, ε = 1e-5, on the l >= 21 dof only;
            outputs to results/T2_small/<model> (physics: 4_experiments/T2_small_base.jl)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

sys.stdout.reconfigure(encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPINUP_DAYS, CLIM_DAYS = 365, 365
N_IC, SPACING_DAYS, RUN_DAYS = 20, 10, 120
SMALL = "--small" in sys.argv
EPS, LMIN = ([1e-5], 21) if SMALL else ([1e-5, 1e-1], 2)
OUT = em.ROOT / "results" / ("T2_small" if SMALL else "T2")
meta = em.load_meta()
w, l = np.array(meta["energy_weights"]), np.array(meta["l"])
lsets = [l == k for k in range(1, 32)]
x0 = em.load_states()[em.split_slices(meta)["test"]][0]
models = [a for a in sys.argv[1:] if a != "--small"] or ["0_s0_aug", "0_s0_dag", "B_s0_dag"]

for name in models:
    model, ck = em.load(em.ROOT / "results" / "B2_emulators" / name, dtype=torch.float32, device=dev)
    k6 = round(6 / ck["step_hours"])                       # emulator steps per 6 h
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def advance(z, n6):
        """n6 × 6 h; returns the 6-hourly states (n6, batch, N) as float64 numpy."""
        out = []
        with torch.no_grad():
            for _ in range(n6):
                for _ in range(k6):
                    z = model(z)
                out.append(z.double().cpu().numpy())
        return z, np.array(out)

    z = torch.as_tensor(x0[None], dtype=torch.float32, device=dev)
    z, _ = advance(z, SPINUP_DAYS * 4)
    z, clim = advance(z, CLIM_DAYS * 4)
    clim = clim[:, 0]
    mu = clim.mean(0)
    E_anom = float(np.mean(((clim - mu) ** 2) @ w))
    E_mean = float(np.mean((clim ** 2) @ w))
    spec = [float(np.mean((clim[:, m] ** 2) @ w[m])) for m in lsets]
    (d / "clim.json").write_text(json.dumps(dict(E_anom=E_anom, E_mean=E_mean, eps=EPS, n_ic=N_IC, run_days=RUN_DAYS,
                                                 finite=bool(np.isfinite(clim).all()))))
    (d / "clim_spectrum.csv").write_text("l,E_l\n" + "".join(f"{k},{s}\n" for k, s in zip(range(1, 32), spec)))

    ics = [clim[-1]]
    zi = torch.as_tensor(clim[-1][None], dtype=torch.float32, device=dev)
    for _ in range(N_IC - 1):
        zi, _ = advance(zi, SPACING_DAYS * 4)
        ics.append(zi.double().cpu().numpy()[0])
    ics = np.array(ics)
    rng = np.random.default_rng(4)
    batch = [ics]
    for eps in EPS:
        p = rng.standard_normal(ics.shape) * (l >= LMIN)
        p *= np.sqrt(eps * E_anom / ((p ** 2) @ w))[:, None]
        batch.append(ics + p)
    zb = torch.as_tensor(np.concatenate(batch), dtype=torch.float32, device=dev)   # (3·N_IC, N)
    states = [zb.double().cpu().numpy()]
    for _ in range(RUN_DAYS):
        zb, s = advance(zb, 4)
        states.append(s[-1])
    states = np.array(states)                                                       # (days+1, 3·N_IC, N)
    with open(d / "error.csv", "w") as io:
        io.write("ic,eps,t_days,E," + ",".join(f"E_{k}" for k in range(1, 32)) + "\n")
        for j in range(N_IC):
            for i, eps in enumerate(EPS, 1):
                e = states[:, i * N_IC + j] - states[:, j]
                for t in range(RUN_DAYS + 1):
                    El = [float((e[t, m] ** 2) @ w[m]) for m in lsets]
                    io.write(f"{j + 1},{eps:.0e},{t},{sum(El):.6e}," + ",".join(f"{v:.4e}" for v in El) + "\n")
    print(f"{name}: {time.time() - t0:.0f} s, E_mean {E_mean:.3e}, E_anom {E_anom:.3e}", flush=True)
