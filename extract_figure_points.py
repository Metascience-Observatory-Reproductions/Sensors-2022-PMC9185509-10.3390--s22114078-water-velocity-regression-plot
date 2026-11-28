"""Read the plotted points of Figure 8 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s22114078.pdf
(open access, not redistributed with this repository). Writes three CSV files:

  Sensors-2022-PMC9185509-10.3390--s22114078-water-velocity-regression-plot.csv
        one row per plotted point, in the order the PDF draws them: PDF coordinates (pt) and the values
        read off the axes, columns named as the figure's axis labels ("radian", "water velocity(cm/s)")
  axes.csv   the axis tick marks used for the calibration (PDF coordinate and printed label)
  calibration_curve.csv   the vertices of the red "calibration for water velocity" line, in axis units

How it works: Figure 8 is a vector graphic (Matplotlib). Every plotted point is a blue filled circle
made of four Bezier curves; its centre is the centre of its bounding box. The legend marker is the
blue circle inside the legend box and is left out. The x axis is calibrated from the five tick marks
labelled 0.0 ... 0.4, the y axis from the six tick marks labelled 0 ... 100 (value = a + b * pt, least
squares; the largest tick residual is printed).

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s22114078.pdf"
OUT = HERE / "Sensors-2022-PMC9185509-10.3390--s22114078-water-velocity-regression-plot.csv"
PAGE = 12
BLUE, RED = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    words = page.get_text("words")
    draws = page.get_drawings()

    # axis tick marks: short black filled strokes; a tick's label is the numeric word beside it
    xt, yt = [], []
    for d in draws:
        r = d["rect"]
        if d["type"] == "fs" and d["fill"] == (0.0, 0.0, 0.0) and len(d["items"]) <= 2:
            if r.width == 0 and r.height < 4:        # x tick: vertical mark under the axis
                lab = [w for w in words if abs((w[0] + w[2]) / 2 - r.x0) < 3 and abs(w[1] - r.y0) < 8
                       and re.fullmatch(r"\d\.\d", w[4])]
                if lab:
                    xt.append((r.x0, float(lab[0][4])))
            elif r.height == 0 and r.width < 4:      # y tick: horizontal mark left of the axis
                lab = [w for w in words if abs((w[1] + w[3]) / 2 - r.y0) < 3 and 0 < r.x0 - w[2] < 8
                       and re.fullmatch(r"\d+", w[4])]
                if lab:
                    yt.append((r.y0, float(lab[0][4])))
    xt.sort()
    yt.sort()
    assert len(xt) == 5 and len(yt) == 6, (xt, yt)
    bx, ax = np.polyfit([p[0] for p in xt], [p[1] for p in xt], 1)   # radian = ax + bx * x_pt
    by, ay = np.polyfit([p[0] for p in yt], [p[1] for p in yt], 1)   # velocity = ay + by * y_pt
    print(f"x axis: {len(xt)} ticks, radian = {ax:.6f} + {bx:.8f} * x_pt, largest tick residual "
          f"{max(abs(ax + bx * p - v) for p, v in xt):.2e}")
    print(f"y axis: {len(yt)} ticks, velocity = {ay:.5f} + {by:.7f} * y_pt, largest tick residual "
          f"{max(abs(ay + by * p - v) for p, v in yt):.2e}")

    # the legend box (white fill with a grey outline) hides the legend marker from the data
    legend = [d["rect"] for d in draws if d["type"] == "fs" and d["fill"] == (1.0, 1.0, 1.0)]
    assert len(legend) == 1
    pts = []
    for d in draws:
        if d["type"] == "fs" and d["fill"] == BLUE and len(d["items"]) == 8:
            c = d["rect"]
            x, y = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
            if not legend[0].contains(fitz.Point(x, y)):
                pts.append((x, y))
    print(f"{len(pts)} plotted points (legend marker excluded)")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "x_pt", "y_pt", "radian", "water velocity(cm/s)"])
        for i, (x, y) in enumerate(pts, 1):
            w.writerow([i, f"{x:.5f}", f"{y:.5f}", f"{ax + bx * x:.6f}", f"{ay + by * y:.5f}"])
    with open(HERE / "axes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_label"])
        for p, v in xt:
            w.writerow(["x", f"{p:.5f}", f"{v:g}"])
        for p, v in yt:
            w.writerow(["y", f"{p:.5f}", f"{v:g}"])

    # the red calibration line: one polyline of 36 segments
    line = [d for d in draws if d["type"] == "s" and d["color"] == RED and len(d["items"]) > 5]
    assert len(line) == 1
    its = line[0]["items"]
    vs = [its[0][1]] + [it[2] for it in its]
    with open(HERE / "calibration_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vertex", "radian", "water velocity(cm/s)"])
        for i, p in enumerate(vs, 1):
            w.writerow([i, f"{ax + bx * p.x:.6f}", f"{ay + by * p.y:.5f}"])
    print(f"wrote {OUT.name}, axes.csv and calibration_curve.csv ({len(vs)} vertices)")


if __name__ == "__main__":
    main()
