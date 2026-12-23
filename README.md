# Crowd Pressure from Pixels

**A measure of crowd pressure for overhead cameras that requires no calibration, and an evaluation of stampede detection in unseen locations.**

![Tracked positions and velocities of 52 people approaching a gate, recorded by an uncalibrated camera](figures/real_frame.png)

*Volunteers approaching a gate during a controlled experiment. The reading shown is computed from pixel coordinates alone, without any information about physical scale. Image: [Forschungszentrum Jülich](https://doi.org/10.34735/ped.2018.1), CC BY 4.0; reduced, softened and annotated.*

> **Status.** This is a research draft. It has not been peer reviewed or evaluated in a real emergency, and it must not be relied upon for public safety.

**[Paper](paper/paper.md)** ([PDF](paper/paper.pdf)) | [Results](results) | [Code](code) | [Video sources](DATASETS.md)

---

## Summary

People lose their lives in crowds that they joined to worship, to travel or to celebrate. Cameras already observe many of these places, and a dependable early warning would be of real value. This work examines how far current methods can be trusted, and proposes one measure that may help.

1. **For crowd pressure, the unit of length cancels.** Cameras record pixels, whereas crowd danger is described in metres. The established measure can be rewritten so that scale, zoom and local tilt all cancel. The resulting quantity, termed **free pressure**, requires no camera calibration and no training.
2. **It works from raw video in controlled experiments.** With a general head detector, the reading in pixels matched the same quantity in metres with a typical error of **13–15%** in three overhead recordings of crowds.
3. **Current detectors do not transfer to new locations.** A reduced reconstruction of a recent stampede detector classified **71%** of randomly selected clips correctly, but only **24%** of clips from a location absent from training. Chance level is 25%.

![One moment observed under three camera views, giving nearly the same pressure](figures/metres_cancel.png)

*One moment from the Lyon Festival of Lights under three views. Density and velocity spread change by several orders of magnitude, while the pressure remains nearly constant.*

---

## Reading guide

<details open>
<summary><b>General readers</b></summary>

A photograph of waves is difficult to judge without knowing whether it shows a bay or a basin. A camera observing a crowd faces the same difficulty, because it has no knowledge of physical size.

A crowd becomes dangerous when people are tightly packed and are also being pushed in different directions. Crowd pressure combines the two by multiplication. A camera that is zoomed in underestimates how tightly people are packed and overestimates how quickly they move. These two errors are exactly opposite, and they cancel when the quantities are multiplied.

A calm queue therefore gives a low reading, and the same queue under agitation gives a high one, regardless of the distance to the camera.
</details>

<details>
<summary><b>Venue operators and safety professionals</b></summary>

- **Two questions merit asking of any supplier.** Was the system tested on videos excluded from training? Was it tested at a location excluded from training? A high score without both offers little assurance for a new site.
- **Head counts can mislead.** In one of the crowds studied, even the true number of people carried almost no information about how closely they stood.
- **Potential use.** The measure could in time provide a reading from an existing camera without a site survey.
- **Present limits.** The positive results concern people who wore caps, were filmed from above and were not in danger. On overhead video of people **without caps**, the detector located only 40% of heads and the criteria were [not met](results/bare_heads.txt). On oblique street video it located 21%, and the criteria were again [not met](results/street_test.txt). A detector suited to bare heads is needed before use in ordinary venues. The reading becomes unreliable in a dense and almost stationary crowd if heads are located with errors of a centimetre or more.
</details>

<details>
<summary><b>Developers</b></summary>

```bash
git clone https://github.com/shri-path/crowd-pressure-from-pixels
cd crowd-pressure-from-pixels
pip install -r requirements.txt
python code/demo.py        # requires no dataset
```

```
crowd       camera                         density  typical speed   FREE PRESSURE
calm        from above, metres               2.804          0.305       0.014 /s2
calm        zoomed in, pixels            0.0003461           27.5       0.014 /s2
calm        tilted 50 degrees, pixels    0.0005203           27.1       0.015 /s2
agitated    from above, metres               2.804          0.512       0.671 /s2
agitated    zoomed in, pixels            0.0003461           46.1       0.671 /s2
agitated    tilted 50 degrees, pixels    0.0005203             37       0.695 /s2
```

The method is implemented in the function `local()` in [`code/free_pressure.py`](code/free_pressure.py). It accepts head positions and velocities in any consistent unit.
</details>

<details>
<summary><b>Researchers</b></summary>

Over a small region, a camera view is approximated by an affine map *A*. Density transforms as ρ → ρ/|det A| and velocity covariance as Cov(v) → A Cov(v) Aᵀ. Consequently,

> **F = 2 ρ √det Cov(v)** is invariant under any non-singular A

and equals Helbing's ρ·Var(v) when the velocity spread is isotropic. Density is obtained from Delaunay areas, which scale exactly under A. The neighbourhood is topological (two rings), so no metric radius is required.

Acceptance criteria were fixed before each test and are stated at the head of each script. Unsuccessful outcomes are reported below.
</details>

---

## Result 1: Accuracy depends on the selection of test clips

![Accuracy for random clips, new moments, new videos and a new location](figures/audit.png)

| Test clips are | Measured crowds | seeds | Campus videos | seeds |
|---|---|---|---|---|
| Random clips | **71%** | 68–74 | **58%** | 56–61 |
| New moments, same videos | **62%** | 60–65 | **47%** | 45–49 |
| New videos | **47%** | 39–52 | **48%** | 46–50 |
| **New location** | **24%** | 9–37 | **24%** | 13–31 |
| *Chance level* | *25%* | | *25%* | |

The network and the clips are identical in every row; only the selection of test clips differs. The seed columns give the range over three repetitions. When overlapping clips are divided at random, nearly identical moments can appear in both training and testing.

**Acceptance criterion.** A fall of at least 10 percentage points from random clips to new videos was required. The measured crowds met this criterion (24 points). The campus videos narrowly did not (9.8 points), and the claim is therefore not made for them. In a new location, performance was no better than chance on either dataset.

**Scope.** The network is a reduced reconstruction trained with different labels, and it did not approach the 99% reported by [the original authors](https://doi.org/10.1038/s41598-026-45262-1). The result identifies a risk in the testing of such systems. It does not demonstrate that the original result is incorrect.

## Result 2: Movement and head counts do not transfer reliably

![Rank agreement of five signals with measured density in unseen locations](figures/signals.png)

In an unseen location, movement alone carried almost no information about density. The spacing between heads, expressed in head sizes, ranked density well. That principle has been [published previously](https://www.mdpi.com/2073-431X/10/11/143), and its absolute value depends on the precision with which a head is outlined.

## Result 3: Free pressure requires no physical scale

![Uncalibrated readings against calibrated readings in five crowds](figures/pixels_vs_metres.png)

Each point represents one moment. The horizontal axis gives the reading computed in metres and the vertical axis the reading computed from uncalibrated coordinates. The grey band marks ±30%.

| Test | Criterion, fixed in advance | Result | Outcome |
|---|---|---|---|
| **First test**: real video, two crowds | Rank agreement with Helbing's pressure ≥ 0.5 | 0.84 and 0.38 | Not met |
| | Error relative to Helbing's pressure ≤ 30% | 106% and 139% | Not met |
| | Change under a simulated 50° tilt ≤ 15% | 7% and 8% | Met |
| **Second test**: three further crowds, simulated tilted camera | Agreement with the same formula in metres: rank ≥ 0.8 and error ≤ 30% | 0.95, 0.92, 0.93; error 7%, **32%**, 11% | Not met, by 2 points |
| | Rank agreement with Helbing's pressure ≥ 0.5 | 0.83, 0.91, 0.72 | Met |

**Interpretation.** Free pressure followed the established measure in four of five crowds without knowledge of the camera. The two quantities are not numerically equal, and published danger thresholds must not be applied to free pressure.

**Principal weakness.** Errors in head position have a severe effect in a dense and almost stationary crowd:

| Error in head position | 0 cm | 0.5 cm | 1 cm | 2 cm |
|---|---|---|---|---|
| Error in the reading | 8% | 6% | 35% | **161%** |

**Correction for position error.** Fitting each track over 0.8 s and removing the estimated error reduced the worst-case error at 2 cm from 156% to 37% for errors that are independent between frames, and improved rank agreement from 0.80 to 0.95. The criterion of 30% was **not met**. Errors that persist across frames remain unresolved, and accuracy fell slightly in crowds that did not need the correction. Details are given in Section 6.3 of the [paper](paper/paper.md).

### From raw video, with a general head detector

![Readings from detected heads against measured tracks in three experiments](figures/detector.png)

Heads were located by the published [RPEE-Heads](https://doi.org/10.34735/ped.2024.2) detector, on videos absent from its training list.

| Criterion, fixed in advance | Two-way flow (main) | Queue | Interrupted | Outcome |
|---|---|---|---|---|
| Clips with a reading | 21 | 27 | 50 | |
| Heads found ≥ 80% | 85%\* | 100% | 89% | Met |
| Against the same formula in metres: rank ≥ 0.8 | 0.85 | 0.93 | 0.91 | Met |
| Against the same formula in metres: error ≤ 30% | 13% | 13% | 15% | Met |
| Against Helbing's pressure: rank ≥ 0.5 | 0.67 | 0.69 | 0.88 | Met |

**Qualifications.** The first scoring of two-way flow did not meet the criteria, because those videos have an uneven clock. Clips were then timed individually from head positions alone, and 21 of 75 were retained. \*Its detection rate is therefore favourable by construction, and its uncertainty is wide. The detector had been trained on other recordings of the queue and interrupted experiments. Position errors were about 0.5 cm, so the correction above made little difference.

---

## Method overview

```mermaid
flowchart LR
    V[Video] --> H[Locate heads] --> T[Track for under 1 s]
    T --> D["Density<br/>people per unit image area"]
    T --> S["Agitation<br/>spread of velocities"]
    D --> X((Product))
    S --> X
    X --> P["Free pressure<br/>per second squared"]
    C[Zoom and tilt] -. inverse effect .-> D
    C -. direct effect .-> S
```

## Unsuccessful approaches

These are recorded so that others need not repeat them. The scripts are included.

| Approach | Outcome |
|---|---|
| Camera scale inferred from the typical speed at each density | Density error of 96% |
| Camera scale inferred from the closest distance between people | Distance decreases as density rises |
| Camera scale inferred from head sway during walking | Error of 85% in unseen experiments, worse than a constant estimate |
| Movement normalised to each camera's own baseline | Ranking remained unreliable in new locations |
| Addition of an existing crowd counter | Effective in one location only |
| Head spacing divided by head size | Good ranking, unreliable absolute value, previously published |

## Reproduction

All experiments run on a desktop CPU. The datasets, approximately 3.2 GB, are **not** included in this repository. [DATASETS.md](DATASETS.md) lists every video source with its title, links, terms and use.

```bash
sh code/download.sh                 # obtain datasets from their official sources
python code/inspect_videos.py       # extract videos
python code/clips.py                # prepare clips and labels (UCSD requires the counter below)
python code/head_size.py            # locate caps and match them to measured positions
python code/relabel.py              # retain only people within the camera view
python code/audit.py                # Result 1, approximately 70 minutes on 12 cores
python code/why_it_fails.py && python code/add_counter.py     # Result 2
python code/free_pressure.py        # Result 3, first test
python code/free_pressure_fresh.py  # Result 3, second test
python code/noise_fix.py tune && python code/noise_fix.py test 0.8 res   # correction for position error
python code/detector_run.py         # locate heads with the published detector, about 15 minutes
python code/twoway_time.py && python code/detector_test.py    # time the two-way clips, then score
python code/street_test.py run && python code/street_test.py score       # preliminary test on oblique video (not met)
python code/bare_heads.py get && python code/bare_heads.py run && python code/bare_heads.py score   # people without caps (not met)
python code/small_heads.py          # whether small heads alone explain that result
python code/figures.py              # all figures
```

- **Head detector:** place `yolov11x.pt` from [RPEE-Heads](https://doi.org/10.34735/ped.2024.2) (CC BY-SA 4.0) in `weights/rpee/`.
- **Oblique video:** place videos 01 to 04 and the labels of [Head Tracking 21](https://motchallenge.net/data/Head_Tracking_21/) (CC BY-NC-SA 3.0) in `data/ht21/`.
- **UCSD:** extract the archive into `data/ucsd/extracted/`.
- **UMN:** listed for completeness; not used in the reported results.
- **Crowd counter:** clone [ZIP](https://github.com/Yiming-M/ZIP) into `third_party/ZIP` and place its small ShanghaiTech A weights at `weights/zip_n_sha_best_mae.pth`.

## Contributions invited

- A method for removing head-position errors that persist across frames
- A detector for bare heads seen from above, and overhead recordings of dense crowds without caps
- Head detection in oblique views, and tilted recordings with measured positions
- References to earlier work that uses this invariance. None was found in the literature search, which was limited; corrections are welcome through the issue tracker.

## Acknowledgements and licences

- **Code:** MIT. **Text and figures:** CC BY 4.0, except the two Head Tracking 21 pictures in [DATASETS.md](DATASETS.md), which are CC BY-NC-SA 3.0.
- **Crowd data:** Forschungszentrum Jülich ([queue](https://doi.org/10.34735/ped.2018.1), [interrupted crowd](https://doi.org/10.34735/ped.2021.12), [two-way flow](https://doi.org/10.34735/ped.2013.5), [semicircle](https://doi.org/10.34735/ped.2013.2)) and [Lyon Festival of Lights](https://zenodo.org/records/13830435), all CC BY 4.0. [UCSD Anomaly](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm) states no licence, and none of its images are reproduced here.
- **Head detector:** [RPEE-Heads](https://doi.org/10.34735/ped.2024.2), Forschungszentrum Jülich, CC BY-SA 4.0. Its weights are not redistributed here.
- **Crowd pressure** was introduced by [Helbing, Johansson and Al-Abideen (2007)](https://arxiv.org/abs/physics/0701203).
