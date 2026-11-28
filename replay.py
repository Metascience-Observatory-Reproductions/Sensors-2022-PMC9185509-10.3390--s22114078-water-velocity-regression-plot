"""Regenerate the 800 plotted points of Figure 8 with NumPy's legacy seeded generator, and compare.

Paper: "A Low-Cost AI Buoy System for Monitoring Water Quality at Offshore Aquaculture Cages",
Sensors 2022, 22(11), 4078. https://doi.org/10.3390/s22114078

Figure 8 ("Regression of water velocity") plots 800 blue points, "real water velocity" against
"radian". extract_figure_points.py reads their positions from the article PDF; this script regenerates
them from one stream, in the order the PDF draws them:

    np.random.seed(0)
    radian   = np.random.uniform(0, np.radians(25), 800)            # stream draws 0-799
    velocity = 160 * np.sqrt(np.tan(radian)) + np.random.normal(0, 2.6031, 800)   # next 800 normals

and compares every coordinate with the published point. A point's position in a PDF has no printed
digits (the coordinates are stored to about 0.001 pt), so the comparison uses a tolerance of TOL_PT =
0.005 pt (0.0000083 radian, 0.0028 cm/s), not a printed rounding step. Writes compare.csv and exits
non-zero unless all 1,600 coordinates are within the tolerance.

Run:  python replay.py      (needs only numpy)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2022-PMC9185509-10.3390--s22114078-water-velocity-regression-plot.csv"
TOL_PT = 0.005


def generate(n=800):
    np.random.seed(0)
    radian = np.random.uniform(0, np.radians(25), n)
    velocity = 160 * np.sqrt(np.tan(radian)) + np.random.normal(0, 2.6031, n)
    return radian, velocity


def axis_scale():
    """Axis units per pt, from the tick marks of axes.csv (least squares)."""
    ax = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    out = {}
    for a in "xy":
        pt = [float(r["tick_pt"]) for r in ax if r["axis"] == a]
        lab = [float(r["tick_label"]) for r in ax if r["axis"] == a]
        out[a] = abs(np.polyfit(pt, lab, 1)[0])
    return out


def main():
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    pub_x = np.array([float(r["radian"]) for r in rows])
    pub_y = np.array([float(r["water velocity(cm/s)"]) for r in rows])
    gen_x, gen_y = generate(len(rows))
    scale = axis_scale()
    tol_x, tol_y = TOL_PT * scale["x"], TOL_PT * scale["y"]

    def diff(p, g):
        d = p - g
        return "0" if d == 0 else f"{d:.2e}"

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "radian_published", "radian_generated", "radian_diff",
                    "water_velocity_published", "water_velocity_generated", "water_velocity_diff"])
        for r, px, gx, py, gy in zip(rows, pub_x, gen_x, pub_y, gen_y):
            w.writerow([r["point"], repr(float(px)), repr(float(gx)), diff(px, gx),
                        repr(float(py)), repr(float(gy)), diff(py, gy)])

    ok_x = int((np.abs(pub_x - gen_x) <= tol_x).sum())
    ok_y = int((np.abs(pub_y - gen_y) <= tol_y).sum())
    print(f"radian: {ok_x} of {len(rows)} within {tol_x:.2e} radian ({TOL_PT} pt); "
          f"largest |published - generated| {np.abs(pub_x - gen_x).max():.2e}")
    print(f"water velocity: {ok_y} of {len(rows)} within {tol_y:.2e} cm/s ({TOL_PT} pt); "
          f"largest |published - generated| {np.abs(pub_y - gen_y).max():.2e}")
    n = 2 * len(rows)
    print(f"\n{ok_x + ok_y} of {n} plotted coordinates (Figure 8: radian and water velocity of "
          f"{len(rows)} points) within {TOL_PT} pt of the generated values.")
    sys.exit(0 if ok_x + ok_y == n else 1)


if __name__ == "__main__":
    main()
