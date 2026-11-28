"""Consistency checks on Figure 8's points; they need no generator beyond NumPy's legacy one.

Run:  python checks.py     (needs numpy and scipy; reads the CSV files written by extract_figure_points.py)
"""

import csv

import numpy as np
from scipy.optimize import least_squares

from replay import DATA, HERE, TOL_PT, axis_scale, generate

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
x = np.array([float(r["radian"]) for r in rows])
y = np.array([float(r["water velocity(cm/s)"]) for r in rows])
n = len(rows)
sc = axis_scale()
tx, ty = TOL_PT * sc["x"], TOL_PT * sc["y"]
gx, gy = generate(n)
rs = np.random.RandomState(0)
u = rs.random_sample(n)
z = rs.standard_normal(n)                       # the 800 normals drawn after the 800 uniforms
theta = np.radians(25)

print("1. What was read from the PDF")
print(f"   {n} points; radian {x.min():.4f} to {x.max():.4f}, water velocity {y.min():.2f} to {y.max():.2f} cm/s")
print(f"   1 pt = {sc['x']:.3e} radian = {sc['y']:.4f} cm/s; the tolerance {TOL_PT} pt is {tx:.2e} radian, {ty:.4f} cm/s")
print(f"   largest |published - generated|: {np.abs(x - gx).max() / sc['x']:.5f} pt (radian), "
      f"{np.abs(y - gy).max() / sc['y']:.5f} pt (water velocity)")

print("\n2. Least-squares fits, not constrained to round numbers")
b, a = np.polyfit(u, x, 1)
print(f"   radian = {a:.7f} + {b:.7f} * u      (recipe: 0 + {theta:.7f} * u, 25 degrees in radians)")
fit = least_squares(lambda p: np.sqrt(p[0] + p[1] * np.tan(x)) + p[2] * z - y, [100, 25000, 2.6],
                    xtol=1e-14, ftol=1e-14)
print(f"   water velocity = sqrt({fit.x[0]:.5f} + {fit.x[1]:.2f} * tan(radian)) + {fit.x[2]:.5f} * z   "
      f"(recipe: sqrt(0 + 160^2 * tan(radian)) + 2.6031 * z; 160^2 = 25600); largest residual {np.abs(fit.fun).max():.5f} cm/s")
s = ((y - 160 * np.sqrt(np.tan(x))) @ z) / (z @ z)
print(f"   with 160 and 0 fixed, the noise scale is {s:.5f}; the residual after it has SD {np.std(y - 160*np.sqrt(np.tan(x)) - s*z):.5f} cm/s")

print("\n3. Controls: how many of the 800 points a wrong stream puts within the tolerance")
hits_x = [int((np.abs(x - theta * np.random.RandomState(sd).random_sample(n)) <= tx).sum()) for sd in range(1, 301)]
print(f"   radian, seeds 1-300 (np.random.seed(s); uniform): largest count {max(hits_x)} of {n} (seed 0: "
      f"{int((np.abs(x - theta * u) <= tx).sum())})")
big = np.random.RandomState(0).random_sample(4000)
hits_o = [int((np.abs(x - theta * big[o:o + n]) <= tx).sum()) for o in range(1, 3200)]
print(f"   radian, seed 0 shifted by 1-3199 draws: largest count {max(hits_o)} of {n}")
zz = np.random.RandomState(0)
zz.random_sample(n)
zs = zz.standard_normal(3000)
base = 160 * np.sqrt(np.tan(gx))
hits_z = [int((np.abs(y - (base + 2.6031 * zs[o:o + n])) <= ty).sum()) for o in range(1, 2200)]
print(f"   water velocity, normals after the uniforms shifted by 1-2199: largest count {max(hits_z)} of {n} "
      f"(unshifted: {int((np.abs(y - gy) <= ty).sum())})")

print("\n4. Stream positions (NumPy legacy: 53-bit doubles from two 32-bit words each)")
rs2 = np.random.RandomState(0)
raw = rs2.random_sample(4000)                    # the double stream
k, used, pairs = n, 0, 0
out = []
i = n                                            # normals start after the 800 uniform draws
while len(out) < n:                              # Marsaglia polar method, as np.random.standard_normal
    while True:
        x1, x2 = 2 * raw[i] - 1, 2 * raw[i + 1] - 1
        i += 2
        r2 = x1 * x1 + x2 * x2
        if 0 < r2 < 1:
            break
    f = np.sqrt(-2 * np.log(r2) / r2)
    out += [f * x2, f * x1]
print(f"   800 uniforms use doubles 0-799; the polar method's 800 normals then use doubles 800-{i - 1} "
      f"({i - n} doubles for {n // 2} accepted pairs); NumPy's own standard_normal agrees to "
      f"{np.abs(np.array(out[:n]) - z).max():.1e}")

print("\n5. The paper's regression statistics")
r = y - 160 * np.sqrt(np.tan(x))
print(f"   mean squared deviation of the {n} points from 160*sqrt(tan(radian)): {np.mean(r**2):.4f} "
      f"(first 560 {np.mean(r[:560]**2):.4f}, last 240 {np.mean(r[560:]**2):.4f}, first 240 {np.mean(r[:240]**2):.4f})")
cal = list(csv.DictReader(open(HERE / "calibration_curve.csv", encoding="utf-8")))
cx = np.array([float(c["radian"]) for c in cal])
cy = np.array([float(c["water velocity(cm/s)"]) for c in cal])
rc = y - np.interp(x, cx, cy)
print(f"   mean squared deviation from the red calibration line (linear interpolation of its {len(cx)} vertices): "
      f"{np.mean(rc**2):.4f} (last 240: {np.mean(rc[560:]**2):.4f}); the paper reports \"about 6.18 cm/s\" for the MSE")
dev = cy - 160 * np.sqrt(np.tan(cx))
print(f"   the red line is not 160*sqrt(tan(radian)): differences {dev.min():.2f} to {dev.max():.2f} cm/s "
      f"(first vertex {dev[0]:.2f}; beyond radian 0.05 within {np.abs(dev[cx > 0.05]).max():.2f})")
print(f"   the paper's split is 560 + 240 = {560 + 240}, the number of plotted points: {n}")

print("\n6. Sample statistics of the noise")
print(f"   the 800 normals: mean {z.mean():.4f}, SD {z.std(ddof=1):.4f}; 2.6031 * SD = {2.6031 * z.std(ddof=1):.4f} cm/s")
