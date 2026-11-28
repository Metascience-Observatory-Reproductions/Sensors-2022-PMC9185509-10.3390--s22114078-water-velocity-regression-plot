# Reproducing data in "A Low-Cost AI Buoy System for Monitoring Water Quality at Offshore Aquaculture Cages" with a random number generator

**Summary**

- All 800 points plotted in Figure 8 ("Regression of water velocity"), both their x values (radian) and their y values (water velocity, cm/s), equal the output of one seeded NumPy stream: `np.random.seed(0)`, 800 uniform draws for the radian values, then 800 normal draws for the noise of the water velocities. `python replay.py` reproduces all 1,600 coordinates.
- The recipe is `radian = uniform(0, 25 degrees)` and `water velocity = 160 * sqrt(tan(radian)) + 2.6031 * z`. The screen found only the x values; the y values were found here.
- The paper presents the points as "real water velocity" measured by an accelerometer flow tube and used to train and assess a regression. It does not say they were simulated.
- The mean squared deviation of the plotted velocities from `160 * sqrt(tan(radian))` is 6.18, the number the paper reports as "the MSE result of the regression" (the paper describes that regression as assessed on 240 points).

## Paper

Lu H-Y, Cheng C-Y, Cheng S-C, Cheng Y-H, Lo W-C, Jiang W-L, Nan F-H, Chang S-H, Ubina NA. "A Low-Cost AI Buoy System for Monitoring Water Quality at Offshore Aquaculture Cages". *Sensors* 2022; 22(11): 4078.
DOI: [10.3390/s22114078](https://doi.org/10.3390/s22114078) · Europe PMC: [PMC9185509](https://europepmc.org/article/PMC/PMC9185509)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 8 (page 12 of the PDF) is a Matplotlib scatter plot of 800 blue points, legend "real water velocity", x axis "radian", y axis "water velocity(cm/s)", with a red line labelled *calibration for water velocity* in the legend (read from the PDF). The caption is "Figure 8. Regression of water velocity." Section 4.3 ("Nonlinear Regression for Water Velocity Versus Accelerometer'S Depletion Angles") says:

- "Then, the Arduino Meaga 2560 board sends the offset angle data back to the control box."
- "This offset angle data stored in the server will serve as the dataset to train a new AI program to perform the regression method for water velocity. We adopted the Scikit-learn package of TensorFlow to train the AI model using 560 offset angle data. The other 240 offset angle data were used to assess the feasibility of the flow tube and the results are shown in Figure 8. Furthermore, the MSE result of the regression is about 6.18 cm/s."
- Section 4 introduces "three server-side AI programs coded in Python". The article has no data availability statement, supplementary file or mention of simulated data. The word "simulate" does not occur.

The points are dots of a vector graphic, so they are read from the article PDF (`extract_figure_points.py`), in the order the PDF draws them, and converted to axis units with the figure's tick marks.

## Finding

```python
import numpy as np

np.random.seed(0)
radian = np.random.uniform(0, np.radians(25), 800)                              # stream draws 0-799
velocity = 160 * np.sqrt(np.tan(radian)) + np.random.normal(0, 2.6031, 800)   # next 800 normal draws
print(radian[:3], velocity[:3])
```

- **x axis, "radian":** 800 uniform draws on [0, 25 degrees = 0.436332]. A free fit gives `0.0000001 + 0.4363319 * u`.
- **y axis, "water velocity(cm/s)":** `160 * sqrt(tan(radian))` plus normal noise with scale 2.6031, using the **unrounded** radian values. A free fit of `sqrt(a + b * tan(radian)) + s * z` gives a = -0.0046, b = 25600.05 (160 squared = 25600) and s = 2.60310. The scale 2.6031 is fitted to four decimals; it is not a round number.
- Points are matched one to one in drawing order, with the normals continuing the same stream after the uniforms (`checks.py`, item 4, gives the positions).
- **Tolerance.** A point's position in a PDF has no printed digits, so `replay.py` accepts 0.005 pt (0.0000083 radian, 0.0028 cm/s). The largest differences are 0.00078 pt (radian) and 0.00041 pt (velocity): 1.3e-06 radian and 2.3e-04 cm/s.
- **The kit's "0 of 799".** The "Generator details" section below, written automatically, counts the x axis at a tolerance of 1e-8 of a PDF coordinate (float32 rounding of the page position), far finer than the stored resolution of about 0.001 pt, so it reads "0 of 799". At the 0.005 pt above, `replay.py` reproduces all 800 x values and all 800 y values.
- The paper does not state that the values were simulated.

`python replay.py` ends with:

```
1600 of 1600 plotted coordinates (Figure 8: radian and water velocity of 800 points) within 0.005 pt of the generated values.
```

## Published vs generated values

First and last three points; `compare.csv` has all 800. `published` is read off the axes of the PDF; `generated` is the recipe above.

<table>
<tr><th rowspan="2">point (drawing order)</th><th colspan="3">radian</th><th colspan="3">water velocity(cm/s)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>1</td><td>0.239465</td><td>0.239465</td><td>-6.56e-08</td><td>79.3583</td><td>79.3582</td><td>1.40e-04</td></tr>
<tr><td>2</td><td>0.312060</td><td>0.312060</td><td>-2.30e-07</td><td>89.8896</td><td>89.8898</td><td>-1.31e-04</td></tr>
<tr><td>3</td><td>0.263005</td><td>0.263005</td><td>-1.38e-07</td><td>78.4862</td><td>78.4861</td><td>1.23e-04</td></tr>
<tr><td>798</td><td>0.105670</td><td>0.105670</td><td>-3.46e-07</td><td>50.7463</td><td>50.7462</td><td>7.53e-05</td></tr>
<tr><td>799</td><td>0.109257</td><td>0.109257</td><td>1.69e-07</td><td>55.6506</td><td>55.6504</td><td>2.19e-04</td></tr>
<tr><td>800</td><td>0.210920</td><td>0.210920</td><td>-2.19e-07</td><td>75.8792</td><td>75.8791</td><td>1.34e-04</td></tr>
</table>


## Figure overlays

Red ring: a published point the generator reproduces. Black `+`: the generated value. Grey ring: a point that is not reproduced (none). `python make_overlays.py` draws them from `compare.csv`.

![Figure 8: 800 of 800 points reproduced](overlays/figure_8_overlay.png)
Figure 8 of Lu et al. 2022 (CC BY 4.0), with markers added.

## Supporting observations

`python checks.py`:

1. **Extraction.** 800 points (legend marker excluded); radian 0.0006 to 0.4360, water velocity 2.40 to 113.85 cm/s. `extract_figure_points.py` prints the tick-mark calibration residuals: 3.5e-07 radian and 1.5e-04 cm/s.
2. **Unconstrained fits** give the constants above: 0.4363319 (25 degrees = 0.4363323), b = 25600.05 (160 squared is 25600), a = -0.0046 and noise scale 2.60310.
3. **Controls.** Against the radian values, np.random.seed(s) for s = 1-300 puts at most 1 of 800 points within the tolerance, and shifting seed 0 by 1-3199 draws at most 1. Shifting the normals by 1-2199 places at most 5 of 800 velocities.
4. **Stream positions.** The 800 uniforms use doubles 0-799; NumPy's polar method then uses doubles 800-1845 (400 accepted pairs from 1046 doubles) for the 800 normals.
5. **The paper's MSE.** The mean squared deviation of the 800 plotted points from `160 * sqrt(tan(radian))` is 6.1785 (first 560: 6.1437; first 240: 6.1800; last 240: 6.2598). From the red calibration line (its 37 vertices, linear interpolation) it is 6.4377 (last 240: 7.1677). The paper's "about 6.18 cm/s" describes the regression on the 240 assessment points; Figure 8 draws all 800 (560 + 240 = 800).
6. **The red line** is not `160 * sqrt(tan(radian))`: it differs by -0.76 to 7.61 cm/s (7.61 at its first vertex, within 0.60 beyond radian 0.05).
7. **Noise sample.** The 800 normals have mean 0.0179 and SD 0.9553, so the noise SD in the plot is 2.6031 * 0.9553 = 2.4868 cm/s.

## Not explained

- The origin of the constants: 25 degrees (an angle range), 160, and the noise scale 2.6031 (fitted, not round). A noise scale tuned to a target MSE is one possibility; it was not tested.
- Figure 8 plots 800 points although the text says 240 were used to assess the flow tube; the 560 training points are not distinguished.
- The red calibration line is not reproduced by the generator; it differs from `160 * sqrt(tan(radian))` (item 6).
- Figures 6 and 7 (water temperature and velocity predictions) are raster images in the PDF and were not examined; Figure 9 is a screenshot. The one table of the article (Table 1, a text table of technologies) was not re-screened here.
- How the generated values entered the figure is not established.

## Open checks

- Whether the authors' code or data for Section 4.3 exist (the article gives no data availability statement).
- Whether an earlier version of this work (thesis, conference paper) shows the same figure; none was searched for or downloaded.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF vector-figure screen, 2026-11-28).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match; it does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC9185509.1/PMC9185509.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(0)`, then `225.48240195427377 + 261.96568768208203 * np.random.random_sample(800)` | — | 0–799 | 0 of 799 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Sensors-2022-PMC9185509-10.3390--s22114078-water-velocity-regression-plot.csv` | the 800 plotted points: PDF coordinates and axis values |
| `axes.csv`, `calibration_curve.csv` | tick marks used for the calibration; vertices of the red line |
| `extract_figure_points.py` | reads the points and ticks from `sources/10.3390--s22114078.pdf` |
| `replay.py` | regenerates the points with NumPy and compares every coordinate; writes `compare.csv` |
| `checks.py` | fits, controls, stream positions, the paper's MSE |
| `make_overlays.py`, `overlays/figure_8_overlay.png` | the figure with the reproduced points marked |
| `requirements.txt` | numpy, scipy, pymupdf, matplotlib |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

(`extract_figure_points.py` and `make_overlays.py` need the open-access article PDF at `sources/10.3390--s22114078.pdf`.)

**Funding stated** (Funding statement). "This research was funded by Fisheries Agency of Taiwan, R.O.C. grant 110AS-6.2.1-FA-F6. and 111AS -6.1.1-FA-F6."
