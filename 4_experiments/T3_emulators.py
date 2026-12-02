"""Step T.3 (emulators): full Lyapunov spectrum of each emulator along the trajectory of its baseline map.

Same recipe as 4_experiments/T3_base.jl: the emulator's exact Jacobian (forward-mode autodiff, float32) at every
state of results/T3/traj_<baseline>.bin, Benettin QR in float64 on the l >= 2 block, 10 days to align Q,
λ_i = mean of ln|R_ii| over the remaining 80 days. Emulator 0 uses traj_phi_40min, B uses traj_phi_6h.
Using the same physical states for every map makes the comparison paired, as in T.1; it also works for the
plain emulators, which are unstable on their own.
B.3 check at every step: Σ ln|R_ii| = ln|det J|.
Outputs results/T3/spectrum_<model>.csv, running_<model>.csv, check_<model>.txt.

usage: python 4_experiments/T3_emulators.py model [model ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

sys.stdout.reconfigure(encoding="utf-8")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = em.ROOT / "results" / "T3"
meta = em.load_meta()
N = meta["N"]
act = torch.as_tensor(np.flatnonzero(np.array(meta["l"]) >= 2), device=dev)
SPIN_DAYS = 10


for name in sys.argv[1:]:
    model, ck = em.load(em.ROOT / "results" / "B2_emulators" / name, dtype=torch.float32, device=dev)
    for p in model.parameters():
        p.requires_grad_(False)
    base = "phi_40min" if ck["step_hours"] < 1 else "phi_6h"
    T = ck["step_hours"] / 24                                   # days
    X = np.fromfile(OUT / f"traj_{base}.bin", dtype=np.float64).reshape(-1, N)
    nsteps, nspin = len(X) - 1, round(SPIN_DAYS / T)
    g = torch.Generator().manual_seed(0)
    Q = torch.linalg.qr(torch.randn(len(act), len(act), dtype=torch.float64, generator=g))[0].to(dev)
    acc = torch.zeros(len(act), dtype=torch.float64, device=dev)
    logdet_sum, maxdiff, t0 = 0.0, 0.0, time.time()
    with open(OUT / f"running_{name}.csv", "w") as io:
        io.write("day,lambda1,sum\n")
        for k in range(1, nsteps + 1):
            J = em.jacobian(model, torch.as_tensor(X[k - 1], dtype=torch.float32, device=dev)).double()[act][:, act]
            Q, R = torch.linalg.qr(J @ Q)
            r = torch.log(torch.diagonal(R).abs())
            ld = torch.linalg.slogdet(J).logabsdet.item()
            maxdiff = max(maxdiff, abs(r.sum().item() - ld) / abs(ld))
            if k > nspin:
                acc += r
                logdet_sum += ld
                m = k - nspin
                if m % round(1 / T) == 0:
                    io.write(f"{m * T:.4f},{acc[0].item() / (m * T):.8f},{acc.sum().item() / (m * T):.6f}\n")
                    io.flush()
            if k % 200 == 0:
                print(f"{name} step {k}/{nsteps}, {time.time() - t0:.0f} s", flush=True)
    days = (nsteps - nspin) * T
    lam = np.sort((acc / days).cpu().numpy())[::-1]
    np.savetxt(OUT / f"spectrum_{name}.csv", np.c_[np.arange(1, len(lam) + 1), lam], delimiter=",",
               header="i,lambda", comments="", fmt=["%d", "%.10e"])
    (OUT / f"check_{name}.txt").write_text(
        f"steps averaged: {nsteps - nspin} ({days} days)\nsum lambda (1/day): {lam.sum()}\n"
        f"mean ln|det J| / T (1/day): {logdet_sum / days}\n"
        f"max per-step |sum ln R_ii - ln|det J|| / |ln|det J||: {maxdiff}\n")
    print(f"{name} done, {time.time() - t0:.0f} s", flush=True)
