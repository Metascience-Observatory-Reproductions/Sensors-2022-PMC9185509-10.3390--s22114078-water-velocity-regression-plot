"""Overlay the generated values on Figure 8 of the article PDF.

Left: the figure as published. Right: the same crop with
  - a red ring around every plotted point that replay.py reproduces (radian and water velocity both within TOL_PT),
  - a black + at the generated value (radian = 25 degrees * u, water velocity = 160*sqrt(tan(radian)) + 2.6031*z),
  - a grey ring around every plotted point that is not reproduced,
  - a label with the stream positions and constants.
Writes overlays/figure_8_overlay.png. Needs PyMuPDF, NumPy and matplotlib; run replay.py first (it writes compare.csv).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s22114078.pdf"
DOTS = HERE / "Sensors-2022-PMC9185509-10.3390--s22114078-water-velocity-regression-plot.csv"
OUT = HERE / "overlays"
PAGE, ZOOM, TOL_PT = 12, 6, 0.005          # page number, render scale (pixels per pt), tolerance of replay.py


def main():
    OUT.mkdir(exist_ok=True)
    pts = list(csv.DictReader(open(DOTS, encoding="utf-8")))
    cmp = {r["point"]: r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    ax = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    fit = {}                                      # axis units -> pt: pt = a + b * value
    for a in "xy":
        t = [(float(r["tick_label"]), float(r["tick_pt"])) for r in ax if r["axis"] == a]
        fit[a] = np.polyfit([v for v, _ in t], [p for _, p in t], 1)
    px = np.array([float(r["x_pt"]) for r in pts])
    py = np.array([float(r["y_pt"]) for r in pts])
    gx = np.array([float(cmp[r["point"]]["radian_generated"]) for r in pts])
    gy = np.array([float(cmp[r["point"]]["water_velocity_generated"]) for r in pts])
    gx_pt, gy_pt = np.polyval(fit["x"], gx), np.polyval(fit["y"], gy)
    miss = np.maximum(np.abs(px - gx_pt), np.abs(py - gy_pt))
    ok = miss <= TOL_PT
    n_ok = int(ok.sum())
    pub_x = np.array([float(cmp[r["point"]]["radian_published"]) for r in pts])
    pub_y = np.array([float(cmp[r["point"]]["water_velocity_published"]) for r in pts])

    page = fitz.open(PDF)[PAGE - 1]
    clip = fitz.Rect(115, 165, 520, 445)         # the plot with its axis labels and ticks
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]

    w_in = 8.0
    h_in = w_in * clip.height / clip.width + 1.2
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=125)
    for a in axes:
        a.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        a.set_xlim(clip.x0, clip.x1)
        a.set_ylim(clip.y1, clip.y0)
        a.axis("off")
    axes[0].set_title("Figure 8 as published", fontsize=12)
    axes[1].set_title(f"Figure 8: {n_ok} of {len(pts)} points reproduced by NumPy np.random.seed(0)", fontsize=12)
    b = axes[1]
    if (~ok).any():
        b.scatter(px[~ok], py[~ok], s=22, facecolors="none", edgecolors="0.5", linewidths=0.5)
    b.scatter(px[ok], py[ok], s=22, facecolors="none", edgecolors="#d62728", linewidths=0.5)
    b.scatter(gx_pt[ok], gy_pt[ok], s=7, marker="+", color="black", linewidths=0.4)
    b.text(236, 192, "radian: draws 0-799, 0.436332 u (25 degrees)\n"
                     "water velocity: draws 800-1845 (800 normals z),\n160 sqrt(tan(radian)) + 2.6031 z",
           ha="left", va="top", fontsize=9, color="#d62728",
           bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", lw=0.6, alpha=0.95))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published point, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.5", label="published point, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=10, frameon=False)
    fig.text(0.5, 0.085, f"largest |published - generated| in this figure: {np.abs(pub_x - gx).max():.1e} radian, "
                         f"{np.abs(pub_y - gy).max():.1e} cm/s", ha="center", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.15, wspace=0.02)
    fig.savefig(OUT / "figure_8_overlay.png")
    plt.close(fig)
    print(f"wrote overlays/figure_8_overlay.png ({n_ok} of {len(pts)} points reproduced)")


if __name__ == "__main__":
    main()
