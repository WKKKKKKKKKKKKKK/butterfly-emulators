"""Emulators on the T31 real state (N = 1023) and the B.1 data.

Both architectures are residual maps  x_{k+1} = x_k + Δ(x_k)  on the state vector, so every emulator
is a smooth map R^N → R^N whose Jacobian comes out of autodiff.

CNN (used):  Δ(x) = M ⊙ [ c · A · CNN(ζ, U, V, sin φ, cos φ on the 48 × 96 Gaussian grid) + d ⊙ x ]
    The grid fields are fixed linear functions of x (S_zeta, S_U, S_V from 2_data/B2_transforms.jl),
    A is the fixed spectral analysis back to the T31 dof, d a learned per-mode linear term, c a fixed
    scale. M masks the three l = 1 dof: they are round-off noise (~1e-19) in all data, so the data say
    nothing about them (Δ = 0 there; Δσ is evaluated on l >= 2).
    The convolutions are periodic in longitude and replicate-padded in latitude.
MLP (tested, not used):  Δ(x) = M ⊙ s ⊙ MLP((x − μ)/σ). With 23,000 training pairs it overfits and
    stays worse than linear regression.
Loss: MSE of the standardized increment Δ/s on the l >= 2 dof (s = per-dof std of the training
increments), so 1 = no better than persistence.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import jvp, vmap

ROOT = Path(__file__).resolve().parents[2]   # project root (results/ lives there)
DATA = ROOT / "results" / "B1_data"
TRANSFORMS = ROOT / "results" / "B2_transforms"
EMULATORS = {"0": dict(step_hours=40 / 60), "B": dict(step_hours=6.0), "C": dict(step_hours=6.0)}
TRUTH = {"0": "x6h.bin", "B": "x6h.bin", "C": "xC6h.bin"}   # C: T85 truncated to T31 (2_data/C1_data.jl)


def load_meta():
    return json.loads((DATA / "meta.json").read_text())


def load_states(name="x6h.bin"):
    meta = load_meta()
    return np.fromfile(DATA / name, dtype=np.float64).reshape(-1, meta["N"])


def split_slices(meta):
    per_year = 365 * 4
    return {k: slice(a * per_year, b * per_year) for k, (a, b) in meta["split_years"].items()}


def pairs(emulator, split):
    """Input states and targets of `emulator` ('0', 'B' or 'C') in `split` ('train', 'val', 'test')."""
    sl = split_slices(load_meta())[split]
    x = load_states(TRUTH[emulator])[sl]
    if emulator == "0":
        return x, load_states("x40.bin")[sl]
    return x[:-1], x[1:]


def aug_pairs(emulator):
    """Off-attractor pairs x' -> Φ_T(x') (2_data/B1_augment.jl), as float64 arrays."""
    meta = json.loads((DATA / "aug_meta.json").read_text())
    rd = lambda n: np.fromfile(DATA / n, dtype=np.float32).reshape(-1, meta["N"]).astype(np.float64)
    return rd("aug_x.bin"), rd("aug_y40.bin" if emulator == "0" else "aug_y6h.bin")


def dagger_pairs(emulator, seed=0):
    """States visited by the emulator's own rollouts and their true maps (B2_dagger_states.py)."""
    rd = lambda n: np.fromfile(DATA / n, dtype=np.float32).reshape(-1, load_meta()["N"]).astype(np.float64)
    s = "" if seed == 0 else f"_s{seed}"
    return rd(f"dag_{emulator}{s}_x.bin"), rd(f"dag_{emulator}{s}_y.bin")


def increment_scale(xtr, ytr):
    s = (ytr - xtr).std(0)
    return np.maximum(s, 1e-3 * np.median(s))


def active_mask():
    return (np.array(load_meta()["l"]) >= 2).astype(np.float64)


def load_transforms():
    g = json.loads((TRANSFORMS / "grid.json").read_text())
    G, N = g["G"], g["N"]
    rd = lambda n, shape: np.fromfile(TRANSFORMS / f"{n}.bin", dtype=np.float64).reshape(shape)
    # Julia column-major (G, N) read row-major as (N, G) is S^T, so grid = x @ S^T; likewise grid @ A^T.
    return g, rd("S_zeta", (N, G)), rd("S_U", (N, G)), rd("S_V", (N, G)), rd("A", (G, N))


class Block(nn.Module):
    def __init__(self, ch, k):
        super().__init__()
        self.k = k
        self.c1, self.c2 = nn.Conv2d(ch, ch, k), nn.Conv2d(ch, ch, k)

    def pad(self, z):
        p = self.k // 2
        return F.pad(F.pad(z, (p, p, 0, 0), mode="circular"), (0, 0, p, p), mode="replicate")

    def forward(self, z):
        return z + self.c2(self.pad(F.gelu(self.c1(self.pad(F.gelu(z))))))


class CNNEmulator(nn.Module):
    def __init__(self, s, feat_scale, width=64, blocks=4, kernel=3):
        super().__init__()
        g, Sz, SU, SV, A = load_transforms()
        self.nlat, self.nlon = g["nlat"], g["nlon"]
        lat = np.deg2rad(np.array(g["latd"]))
        latf = np.stack([np.sin(lat), np.cos(lat)])[:, :, None].repeat(self.nlon, 2)
        for name, v in (("Sz", Sz), ("SU", SU), ("SV", SV), ("A", A), ("latf", latf), ("mask", active_mask())):
            self.register_buffer(name, torch.as_tensor(v), persistent=False)
        self.register_buffer("s", torch.as_tensor(s))
        self.register_buffer("feat_scale", torch.as_tensor(feat_scale))
        self.c = float(np.max(s))
        self.inp = nn.Conv2d(5, width, 1)
        self.blocks = nn.Sequential(*[Block(width, kernel) for _ in range(blocks)])
        self.out = nn.Conv2d(width, 1, 1)
        self.d = nn.Parameter(torch.zeros(len(s)))
        self.config = dict(arch="cnn", width=width, blocks=blocks, kernel=kernel)

    def delta(self, x):
        B = x.shape[0]
        f = torch.stack([(x @ M) / c for M, c in zip((self.Sz, self.SU, self.SV), self.feat_scale)], 1)
        f = torch.cat([f.view(B, 3, self.nlat, self.nlon), self.latf.expand(B, 2, self.nlat, self.nlon)], 1)
        y = self.out(F.gelu(self.blocks(self.inp(f)))).reshape(B, -1) @ self.A
        return (self.c * y + self.d * x) * self.mask

    def increment(self, x):
        """Standardized increment Δ/s (the training target)."""
        return self.delta(x) / self.s

    def forward(self, x):
        return x + self.delta(x)


def feature_scale(xtr):
    _, Sz, SU, SV, _ = load_transforms()
    sub = xtr[:: max(1, len(xtr) // 2000)]
    return np.array([(sub @ M).std() for M in (Sz, SU, SV)])


def build(arch, xtr, ytr, **kw):
    s = increment_scale(xtr, ytr)
    if arch == "cnn":
        return CNNEmulator(s, feature_scale(xtr), **kw)
    raise ValueError(arch)


def jacobian(model, x, chunk=128):
    """J[i, j] = dF_i/dx_j of one emulator step at one state x, by forward-mode autodiff
    (vmap over the unit tangents, `chunk` at a time); runs in the dtype and on the device of x."""
    f = lambda v: jvp(lambda z: model(z), (x[None],), (v[None],))[1][0]
    eye = torch.eye(x.numel(), dtype=x.dtype, device=x.device)
    return torch.cat([vmap(f)(eye[i:i + chunk]) for i in range(0, x.numel(), chunk)]).T


def drop_rows(path, models):
    """Remove the rows of `models` (second CSV column) from a results file before they are rewritten,
    so that rerunning a model replaces its rows instead of duplicating them."""
    path = Path(path)
    if path.exists():
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[:1] + [r for r in lines[1:] if r.split(",")[1] not in set(models)]))


def save(model, path, extra):
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config, **extra}, path / "model.pt")


def load(path, dtype=torch.float64, device="cpu"):
    ck = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=False)
    sd, cfg = ck["state_dict"], dict(ck["config"])
    assert cfg.pop("arch") == "cnn"
    m = CNNEmulator(sd["s"].numpy(), sd["feat_scale"].numpy(), **cfg)
    m.load_state_dict(sd)
    return m.to(dtype=dtype, device=device).eval(), ck
