"""Step T.1 (emulators): exact Jacobians of every trained emulator at the 50 PC.1 states.

The states come from 4_experiments/T1_base.jl (results/T1/states.bin). J = ∂F/∂x of one emulator step is
computed exactly with forward-mode autodiff (em.jacobian: vmap over the 1023 unit tangents) in float32, the precision the emulators run in. Checks on state 1: autodiff = central FD to
1e-9 (float64); log|det J| float32 vs float64 differs by 1e-5 (Δ log det to be measured: O(0.1–1)),
while float32 is ~60× faster. Per state and model: log|det J| on the l >= 2 block and on the full matrix, and the
per-degree amplitude A_l = ||J_ll||_F / sqrt(2l+1), as for the baseline.
Writes results/T1/emu_logdet.csv and results/T1/emu_Al.csv.

usage: python 4_experiments/T1_emulators.py [--svd] [model_dir_name ...]
       --svd: write the singular values of the l >= 2 block to results/T1/emu_svd.csv instead (T.1b)   (default: all results/B2_emulators/*_s*)
"""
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
OUT = em.ROOT / "results" / "T1"
meta = em.load_meta()
N, l = meta["N"], np.array(meta["l"])
act = np.where(l >= 2)[0]
lsets = [np.where(l == k)[0] for k in range(1, 32)]
X = np.fromfile(OUT / "states.bin", dtype=np.float64).reshape(-1, N)

root = em.ROOT / "results" / "B2_emulators"
SVD = "--svd" in sys.argv
args = [a for a in sys.argv[1:] if a != "--svd"]
names = args or sorted(p.name for p in root.glob("*_s*") if (p / "model.pt").exists())


if SVD:   # Step T.1b: singular values of the l >= 2 block (see 4_experiments/T1_svd_base.jl)
    with open(OUT / "emu_svd.csv", "w") as fs:
        fs.write("state,model,step_h," + ",".join(f"s_{i}" for i in range(1, len(act) + 1)) + "\n")
        for name in names:
            model, ck = em.load(root / name, dtype=torch.float32, device=dev)
            for p in model.parameters():
                p.requires_grad_(False)
            for s, x in enumerate(X, 1):
                J = em.jacobian(model, torch.as_tensor(x, dtype=torch.float32, device=dev)).double().cpu().numpy()
                sv = np.linalg.svd(J[np.ix_(act, act)], compute_uv=False)
                fs.write(f"{s},{name},{ck['step_hours']}," + ",".join(f"{v:.10e}" for v in sv) + "\n")
            print(f"{name}: singular values done", flush=True)
    sys.exit()

em.drop_rows(OUT / "emu_logdet.csv", names)        # rerunning a model replaces its rows
em.drop_rows(OUT / "emu_Al.csv", names)
new = not (OUT / "emu_logdet.csv").exists()
with open(OUT / "emu_logdet.csv", "a") as fl, open(OUT / "emu_Al.csv", "a") as fa:
    if new:
        fl.write("state,model,step_h,logdet_l2,logdet_full\n")
        fa.write("state,model," + ",".join(f"A_{k}" for k in range(1, 32)) + "\n")
    for name in names:
        model, ck = em.load(root / name, dtype=torch.float32, device=dev)
        for p in model.parameters():
            p.requires_grad_(False)
        t0 = time.time()
        for s, x in enumerate(X, 1):
            J = em.jacobian(model, torch.as_tensor(x, dtype=torch.float32, device=dev)).double().cpu().numpy()
            ld2 = np.linalg.slogdet(J[np.ix_(act, act)])[1]
            ldf = np.linalg.slogdet(J)[1]
            A = [np.linalg.norm(J[np.ix_(i, i)]) / np.sqrt(len(i)) for i in lsets]
            fl.write(f"{s},{name},{ck['step_hours']},{ld2:.12e},{ldf:.12e}\n")
            fa.write(f"{s},{name}," + ",".join(f"{a:.10e}" for a in A) + "\n")
            fl.flush(); fa.flush()
        print(f"{name}: {len(X)} Jacobians in {time.time() - t0:.0f} s", flush=True)
