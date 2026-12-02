"""Step B.2: train one emulator (0: 40 min step, B: 6 h step) with one seed.

Same architecture (CNN, src/emulator.py), optimizer and budget for both emulators; only the data
differ. AdamW with cosine learning-rate decay; the weights with the lowest validation loss are kept.
Loss = MSE of the standardized increment on the l >= 2 dof (1 = no better than persistence).
Writes results/B2_emulators/<emulator>_s<seed>/{model.pt, history.csv}.

--aug adds the off-attractor pairs x' -> Φ_T(x') of 2_data/B1_augment.jl (true targets, so no
artificial contraction is taught); --dagger adds the pairs at states the emulator's own rollouts
visit (B2_dagger_states.py + B1_targets.jl). Validation stays on the clean pairs. --init fine-tunes a model.

usage: python 3_emulators/B2_train.py --emulator 0 --seed 0 [--epochs 40 --width 64 --blocks 4]
       python 3_emulators/B2_train.py --emulator B --seed 0 --aug --tag _aug
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

p = argparse.ArgumentParser()
p.add_argument("--emulator", choices=["0", "B", "C"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--width", type=int, default=64)
p.add_argument("--blocks", type=int, default=4)
p.add_argument("--kernel", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=1e-5)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--tag", default="")
p.add_argument("--aug", action="store_true", help="add the off-attractor pairs of B1_augment.jl")
p.add_argument("--dagger", action="store_true", help="add the rollout-state pairs of B2_dagger_states.py")
p.add_argument("--init", default="", help="start from this model directory (fine-tuning)")
a = p.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True          # convolutions only; matmuls with the transforms stay full float32
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = em.ROOT / "results" / "B2_emulators" / f"{a.emulator}_s{a.seed}{a.tag}"

xtr, ytr = em.pairs(a.emulator, "train")
xs, ys = xtr, ytr                                # scales from the clean pairs only
xva, yva = em.pairs(a.emulator, "val")
if a.init:
    model = em.load(em.ROOT / a.init, dtype=torch.float32, device=dev)[0].train()
else:
    model = em.build("cnn", xs, ys, width=a.width, blocks=a.blocks, kernel=a.kernel).float().to(dev)
s, mask = em.increment_scale(xs, ys), em.active_mask()
if a.aug:
    xa, ya = em.aug_pairs(a.emulator)
    xtr, ytr = np.concatenate([xtr, xa]), np.concatenate([ytr, ya])
if a.dagger:
    xd, yd = em.dagger_pairs(a.emulator, a.seed)
    xtr, ytr = np.concatenate([xtr, xd]), np.concatenate([ytr, yd])


def gpu(v):
    return torch.as_tensor(v, dtype=torch.float32, device=dev)


Xtr, Ytr, Sg, Mg = gpu(xtr), gpu(ytr), gpu(s), gpu(mask)
Xva, Tva = gpu(xva), gpu((yva - xva) / s * mask)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
steps_per_epoch = int(np.ceil(len(Xtr) / a.batch))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_epoch)
nact = mask.sum()


def mse(pred, target):
    return ((pred - target) ** 2).sum(1).mean() / nact


best, hist, t0 = np.inf, [], time.time()
for ep in range(a.epochs):
    model.train()
    perm = torch.randperm(len(Xtr), device=dev)
    tot = 0.0
    for i in range(0, len(Xtr), a.batch):
        idx = perm[i:i + a.batch]
        loss = mse(model.increment(Xtr[idx]), (Ytr[idx] - Xtr[idx]) / Sg * Mg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item() * len(idx)
    model.eval()
    with torch.no_grad():
        val = sum(mse(model.increment(Xva[i:i + 512]), Tva[i:i + 512]).item() * len(Xva[i:i + 512])
                  for i in range(0, len(Xva), 512)) / len(Xva)
    hist.append((ep, tot / len(Xtr), val))
    if val < best:
        best = val
        em.save(model, out, dict(emulator=a.emulator, seed=a.seed, step_hours=em.EMULATORS[a.emulator]["step_hours"],
                                 epoch=ep, val_loss=val, args=vars(a)))
    print(f"{a.emulator}_s{a.seed} epoch {ep:3d}  train {tot / len(Xtr):.3e}  val {val:.3e}  best {best:.3e}  "
          f"{time.time() - t0:.0f} s", flush=True)
    np.savetxt(out / "history.csv", np.array(hist), delimiter=",", header="epoch,train_loss,val_loss", comments="")
print(f"done: best val {best:.4e}, {time.time() - t0:.0f} s")
