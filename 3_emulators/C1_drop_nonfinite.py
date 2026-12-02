# Drop DAgger pairs whose T85 target is non-finite (the T85 model blew up on a few off-attractor states).
# usage: python 3_emulators/C1_drop_nonfinite.py results/B1_data/dag_C_s1_x.bin
import sys, numpy as np
fx = sys.argv[1]; fy = fx.replace("_x.bin", "_y.bin")
x = np.fromfile(fx, dtype=np.float32).reshape(-1, 1023)
y = np.fromfile(fy, dtype=np.float32).reshape(-1, 1023)
ok = np.isfinite(y).all(1) & np.isfinite(x).all(1)
print(f"{fx}: dropped {(~ok).sum()} of {len(ok)} pairs")
if (~ok).any():
    x[ok].tofile(fx); y[ok].tofile(fy)
