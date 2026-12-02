"""Figure: CNN pipeline of the emulators (Section 2.2), drawn with real fields.

One test state of the T31 model (results/B1_data/x6h.bin) is passed through emulator B (seed 0, DAgger);
every panel shows the actual field at that stage: the input vorticity, the five input channels on the
48 x 96 Gaussian grid, a few of the 64 hidden channels before and after the residual blocks, the grid
increment and the amplitude |Delta_lm| of its spherical-harmonic coefficients.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

from style import ROOT, TEXTWIDTH, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import emulator as em

# ---------------------------------------------------------------- data
meta = em.load_meta()
x = em.load_states("x6h.bin")[18 * 1460 + 200]                  # a test-period state
model, _ = em.load(ROOT / "results" / "B2_emulators" / "B_s0_dag")
NLAT, NLON = model.nlat, model.nlon
with torch.no_grad():
    X = torch.as_tensor(x[None])
    f = torch.stack([(X @ M) / c for M, c in zip((model.Sz, model.SU, model.SV), model.feat_scale)], 1)
    f = torch.cat([f.view(1, 3, NLAT, NLON), model.latf.expand(1, 2, NLAT, NLON)], 1)
    h0 = model.inp(f)
    h4 = model.blocks(h0)
    dz = model.out(F.gelu(h4))
    delta = model.delta(X)[0].numpy()
feat = f[0].numpy()                                             # zeta, u cos, v cos, sin, cos
h0, h4, dz = h0[0].numpy(), h4[0].numpy(), dz[0, 0].numpy()
pick = lambda h: h[np.argsort(h.reshape(64, -1).std(1))[::-1][:5]]
h0, h4 = pick(h0), pick(h4)

l, m = np.array(meta["l"]), np.array(meta["m"])
amp = np.full((32, 32), np.nan)
for ll in range(2, 32):
    for mm in range(ll + 1):
        amp[ll, mm] = np.sqrt((delta[(l == ll) & (m == mm)] ** 2).sum())
amp = np.log10(amp)

# ---------------------------------------------------------------- drawing helpers
# two rows: input -> residual blocks (top), hidden channels -> output (bottom)
W, Y0, Y1 = 77.5, -0.8, 30.6
fig = plt.figure(figsize=(TEXTWIDTH, TEXTWIDTH * (Y1 - Y0) / W), layout=None)
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(Y0, Y1), aspect="equal")
ax.axis("off")
CM = "RdBu_r"
FS, FSS = 8, 7.5
AP = dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7, shrinkA=0, shrinkB=0)


def field(z, x0, y0, w, h, skew=0.0, cmap=CM):
    """Draw a lat-lon field as a (possibly skewed) sheet with lower-left corner (x0, y0)."""
    ny, nx = z.shape
    v = np.nanmax(np.abs(z))
    gx, gy = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(1, 0, ny + 1))   # north on top
    ax.pcolormesh(x0 + gx * w + gy * skew, y0 + gy * h, z, cmap=cmap, shading="flat", rasterized=True,
                  vmin=-v, vmax=v)
    ax.plot(x0 + np.array([0, w, w + skew, skew, 0]), y0 + np.array([0, 0, h, h, 0]), color="black", lw=0.4)


def arrow(x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=AP)


def box(x0, y0, w, h, text=None, fc="#f2f2f2", ls="-", fs=FS):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.7", fc=fc, ec="black",
                                lw=0.6, ls=ls))
    if text:
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fs)


def stack(maps, x0, y0, w=7.0, h=3.5, off=0.75):
    for i in reversed(range(len(maps))):
        ax.add_patch(Rectangle((x0 + i * off, y0 + i * off), w, h, fc="white", ec="none", zorder=1))
        field(maps[i], x0 + i * off, y0 + i * off, w, h)


def label(xm, y, s, va="bottom", fs=FS):
    ax.text(xm, y, s, ha="center", va=va, fontsize=fs)


# ---------------------------------------------------------------- row 1
yc = 22.0
field(feat[0], 0.3, yc - 3.2, 12.8, 6.4)
label(6.7, yc + 3.8, r"input $\zeta_k$")
label(6.7, yc - 3.8, r"$48\times96$ grid", va="top", fs=FSS)
arrow(13.6, 16.6, yc)

names = [r"$\cos\phi$", r"$\sin\phi$", r"$v\cos\phi$", r"$u\cos\phi$", r"$\zeta$"]
for i, k in enumerate([4, 3, 2, 1, 0]):
    yb = yc - 6.4 + i * 2.6
    field(feat[k], 17.0, yb, 10.5, 2.1, skew=2.6)
    ax.text(30.5, yb + 1.05, names[i], va="center", fontsize=FSS)
label(23.5, yc + 6.6, "5 input channels")
arrow(35.8, 37.4, yc)

box(37.4, yc - 3.0, 4.4, 6.0, "1$\\times$1\nconv")
arrow(41.8, 43.4, yc)
stack(h0, 43.6, yc - 3.4)
label(48.7, yc + 4.6, "64 channels")
arrow(54.4, 56.6, yc)

box(56.6, yc - 5.6, 18.4, 11.6, fc="#fbf3e4", ls=(0, (3, 1.5)))
label(65.8, yc + 3.6, r"residual block $\times4$")
box(59.0, yc - 1.4, 4.6, 2.8, "conv", fc="white", fs=FSS)
box(65.4, yc - 1.4, 4.6, 2.8, "conv", fc="white", fs=FSS)
ax.add_patch(Circle((72.4, yc), 0.9, fc="white", ec="black", lw=0.6))
ax.text(72.4, yc, "+", ha="center", va="center", fontsize=FS)
arrow(56.6, 59.0, yc)
arrow(63.6, 65.4, yc)
arrow(70.0, 71.5, yc)
ax.plot([57.8, 57.8, 72.4], [yc, yc + 2.4, yc + 2.4], color="black", lw=0.8)
ax.annotate("", (72.4, yc + 0.9), (72.4, yc + 2.4), arrowprops=AP)
label(65.8, yc - 2.0, r"3$\times$3 conv, GELU", va="top", fs=FSS)

# connector from the end of row 1 to the start of row 2
yc2, yl = 5.0, 13.4
ax.plot([73.3, 76.6, 76.6, 9.0, 9.0], [yc, yc, yl, yl, yc2], color="black", lw=0.8)
arrow(9.0, 13.8, yc2)

# ---------------------------------------------------------------- row 2
stack(h4, 14.0, yc2 - 3.4)
label(19.1, yc2 + 4.6, "64 channels")
arrow(24.8, 27.0, yc2)
box(27.0, yc2 - 3.0, 4.4, 6.0, "1$\\times$1\nconv")
arrow(31.4, 33.4, yc2)

field(dz, 33.6, yc2 - 3.2, 12.8, 6.4)
label(40.0, yc2 + 3.8, r"increment $\delta\zeta$")
label(40.0, yc2 - 3.8, r"$48\times96$ grid", va="top", fs=FSS)
arrow(46.9, 51.6, yc2)
label(49.25, yc2 - 0.6, "spectral", va="top", fs=FSS)

x0s, s = 52.6, 6.4
ax.imshow(amp, extent=(x0s, x0s + s, yc2 - 3.2, yc2 + 3.2), origin="upper", cmap="magma_r",
          interpolation="nearest", zorder=2)
ax.plot([x0s, x0s, x0s + s], [yc2 + 3.2, yc2 - 3.2, yc2 - 3.2], color="black", lw=0.4)
label(x0s + s / 2, yc2 + 3.8, r"$|\Delta_{lm}|$")
ax.text(x0s + s / 2, yc2 - 3.5, "$m$", ha="center", va="top", fontsize=FSS)
ax.text(x0s - 0.3, yc2 + 2.0, "$l$", ha="right", va="center", fontsize=FSS)
arrow(59.4, 61.6, yc2)

box(61.8, yc2 - 3.0, 7.4, 6.0, r"$\Delta_\theta(\zeta_k)$", fc="#e8eef7", fs=8.5)
label(65.5, yc2 - 3.6, "T31 coefficients", va="top", fs=FSS)

save(fig, "fig1")
