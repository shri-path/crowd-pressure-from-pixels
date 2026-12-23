# Generalisation of Stampede Detectors to Unseen Locations, and a Calibration-Free Measure of Crowd Pressure

**shri-path** · Working draft, 23 December 2026 · Not peer reviewed

## Abstract

Video systems that warn of dangerous crowding report very high accuracy, up to 99%. This study addresses two questions: whether that accuracy is retained in a location absent from training, and whether a measure of danger can be obtained without calibrating each camera. First, a recent CNN-LSTM detector is reconstructed at reduced size, and only the selection of test clips is varied. On crowds with measured density, accuracy falls from 71% with randomly chosen clips to 47% on unseen videos and 24% in an unseen location, where chance level is 25%. On public campus videos it falls from 58% to 48% and 24%; there the first fall is 9.8 points, marginally below the 10 points required in advance, and the effect of clip selection is therefore claimed only for the measured crowds. Second, a contributing cause is identified: neither movement nor the number of people reliably orders crowds by density in a new location. Third, it is observed that crowd pressure, density times velocity variance, has units of 1/s², so length cancels. Replacing the variance with the square root of the determinant of the velocity covariance also cancels local camera tilt. The resulting reading, *free pressure*, uses only head positions in pixels over time. In real video from two experiments it matched the same quantity computed from measured tracks in metres with rank agreement of 0.92 and 0.84 and a typical error of 20–22%. In a second test on three other crowds seen through a simulated tilted camera, it ranked moments in agreement with Helbing's crowd pressure at 0.83, 0.91 and 0.72. It failed two of three pass marks in its first test and one of two in the second, and these failures are reported. The reading is sensitive to head-position noise in packed, nearly still crowds: a correction reduced the error at 2 cm of independent noise from 156% to 37% in the worst case, which did not meet the 30% criterion, and slowly varying noise remains unresolved. Heads were found by cap colour, not by a general detector, so the results constitute evidence for the measure rather than a working system.

## 1. Introduction

People lose their lives in crowds that they joined to worship, to travel or to celebrate. Cameras already observe many of these places, and dependable automatic warning would be of real value. Two practical problems stand in the way.

**Accuracy may not transfer.** Videos are usually cut into short overlapping clips. If clips are then split at random, a test clip can share most of its frames with a training clip. A system can score well by recognising the scene.

**Danger is physical, whereas cameras record pixels.** Risk is described in people per square metre and metres per second. A camera provides neither. Published risk measures therefore need a hand-made map from image to ground for each camera [3, 4].

Our contributions:

1. A controlled comparison of four ways to choose test clips, with density labels derived from measured head positions rather than visual judgement.
2. An analysis of which signals keep their meaning in an unseen location.
3. *Free pressure*, a crowd-pressure reading that is unchanged by any local affine camera view. We found no earlier work that uses this property (Section 2), but our search was limited.

## 2. Related work

**Stampede detectors.** Bhola et al. [1] combine dense optical flow, four motion numbers and a CNN-LSTM, and report 99.23% validation accuracy over four risk levels. Clips are 16 frames long and overlap by 12. We could not find a statement of whether clips from one video were kept together when splitting. The authors also test on a different dataset (UMN), where 7 of 10 sequences were correct, and they discuss the drop. An independent, unreviewed rebuild with a different network and disjoint videos reports 80.17% on the same two training datasets [2].

**Testing across scenes.** Cross-scene testing of crowd anomaly detection is not new. A 2016 paper reports a fall in AUC from 0.93 to 0.87 on UMN [9]. Counting in unseen scenes is an active field [10]. Our test concerns graded risk levels and clip overlap.

**Physical risk measures.** Helbing et al. [5] define crowd pressure as density times velocity variance and link high values to crowd turbulence. Nakayama and Onishi [3] detect and track heads, map them to the ground with a hand-made homography, and score risk from divergence. They compare against the "crowd danger" of Feliciani and Nishinari [4]. Cordes et al. [6] describe crowds with dimensionless numbers using a fixed body size.

**Doing without calibration.** A 2021 system scales pixel distances by body width to estimate people per square metre [7]. Head size has been used to recover camera geometry since at least 2011 [8]. VelocityNet normalises head speed by box area [11]. These methods use the body as a reference length. An airborne study maps its video to world coordinates so that density and motion are in physical units, and proposes estimating crowd pressure from them [12]; a later system computes the pressure on a grid in world coordinates [14]. Section 5 shows that pressure itself does not need that step.

**Detection of turbulence without calibration.** Krausz [15] detects shock waves in the Loveparade recordings from optical flow alone. The feature combines the mean and spread of flow magnitude with the spread of direction, is normalised within each image row, and is compared with values learned for each cell. This avoids calibration, but it yields a relative indicator of unusual motion that contains no density and requires a learning period at each site. Free pressure instead estimates density multiplied by velocity spread, in units of 1/s², from a single short interval.

**Early warning in practice.** Bhargavan and Verma [16] forecast density, flow and entropy from CCTV of the 2016 Kumbh Mela and evaluate the model at a second site without retraining. They estimated the image scale by visual inspection, could not correct for perspective, and identify metric calibration as future work. This illustrates the practical need for measures that do not depend on calibration.

## 3. Data

| Crowd | What it is | Used for | Terms |
|---|---|---|---|
| Queue, 2018 [D1] | Volunteers pressing towards a gate, 24 videos | Detector test, pixel test | CC BY 4.0 |
| Interrupted crowd, 2021 [D2] | Volunteers stopped and restarted, 6 videos | Detector test, pixel test | CC BY 4.0 |
| Two-way flow, 2013 [D3] | Opposing streams, 15 track files | Second test only | CC BY 4.0 |
| Semicircle entrance, 2013 [D4] | Crowd squeezing into an entrance, 1 track file | Second test only | CC BY 4.0 |
| Lyon Festival of Lights, 2022 [D5] | A real public crowd, 9 track files | Second test only | CC BY 4.0 |
| UCSD Ped1, Ped2 [D6] | Campus walkways, 2 cameras | Detector test | Not stated |

**Density labels.** For the measured crowds, a frame's density is the median over people of one divided by the area of their Voronoi cell. Positions in the interrupted crowd come from several cameras while each video comes from one. We therefore matched caps in the video to measured positions and kept only people in view. This removed 10 of 328 stretches; the typical label changed by 2% in the interrupted crowd and 0% in the queue. All results here use the corrected labels.

**UCSD labels.** The original paper's hand labels were not found. We use counts from a existing crowd counter [13], which are approximate.

## 4. Generalisation of the detector

**Setup.** We rebuilt the network of [1] with the same layer sizes but flow maps of 28×28 instead of 224×224, trained for 8 epochs on a CPU. The four levels are quarters of each data group. Only the choice of test clips changes. Each result is the mean over folds and three random seeds. It was decided in advance that the claim would be withdrawn if the fall from random clips to unseen videos was under 10 points.

![Accuracy under four ways of choosing test clips](../figures/audit.png)

*Figure 1. Same network and clips, four ways of choosing the test clips. Dots are the three seeds.*

| Test clips are | Measured crowds | seeds | Campus videos | seeds |
|---|---|---|---|---|
| Random clips | **71%** | 68–74 | **58%** | 56–61 |
| New moments, same videos | **62%** | 60–65 | **47%** | 45–49 |
| New videos | **47%** | 39–52 | **48%** | 46–50 |
| **New location** | **24%** | 9–37 | **24%** | 13–31 |
| *Chance level* | *25%* | | *25%* | |

The fall from random clips to unseen videos was **24.2 points** on the measured crowds and **9.8 points** on the campus videos. Only the measured crowds exceed the required 10 points; **the campus videos do not meet the criterion**, and the claim is not made for them. A simple logistic regression behaved similarly: 74%, 44% and 16% on the measured crowds, and 58%, 51% and 25% on the campus videos (random, unseen video, unseen location).

**What this does not show.** It does not show that the result in [1] is wrong. Our network is smaller, our labels differ, one of their datasets is missing, and our scores never approach 99%. It shows that this kind of system can gain a large part of its score from how test clips are chosen. The unseen-location result for the measured crowds is also lowered by the two places having different density ranges, so some levels are rare in training. It also varies widely between seeds (9% to 37%), and should be interpreted as comparable to chance rather than as an exact figure.

### Analysis of the failure

We asked which signals still put moments in the right order from sparse to packed when the place is new.

![Which signals keep their meaning in a new location](../figures/signals.png)

*Figure 2. Rank agreement with measured density in an unseen location. The last row uses its own set of frames and caps found by colour, so comparison with the other rows is only approximate.*

- **Movement** carries almost no information: −0.16 and −0.01. A still crowd can be packed or sparse.
- **Counting** works in one place (0.69) and not the other (0.22). Even the true count fails in the queue (0.07), because the group grows in area as well as number.
- **The gap between heads divided by head size** works in both (0.87 and 0.84). This idea is close to [7]. Its absolute error was 35% and 54%, and it swung between 12% and 82% depending on how the cap edge was drawn.

This last observation is important: any method that uses the body as a reference length inherits the error in measuring the body.

## 5. Free pressure: a measure without a reference length

### Derivation

Crowd pressure [5] is density × velocity variance. Density is in 1/m² and variance in m²/s². **The unit of length cancels**, leaving 1/s². Camera zoom multiplies one quantity by the same factor by which it divides the other.

A tilted camera compresses one direction more than the other, so plain variance no longer cancels. Over a small area, a camera view is close to an affine map *A*. Under it

- density ρ becomes ρ / |det A|
- the velocity covariance C becomes A C Aᵀ, whose determinant is det(A)² det(C)

so the product below does not change for **any** A:

> **F = 2 · ρ · √det(C)**

When velocities spread equally in all directions, F equals density × variance. When they do not, F is smaller. This is the cost of invariance to tilt.

![Cancellation of the unit of length](../figures/metres_cancel.png)

*Figure 3. One real moment from the Lyon festival, seen three ways. Density and velocity spread change by thousands of times. The pressure remains nearly constant. Data: [D5], CC BY 4.0.*

### Computation

1. Find heads and follow each for 0.4 s. Position is the midpoint, velocity the difference.
2. Join neighbouring heads into Delaunay triangles. Areas scale exactly under A. A person's share is a third of the triangles around them. Density is people divided by the sum of shares.
3. For each person not at the edge, take neighbours and their neighbours, compute ρ and C, and then F.
4. The reading for the frame is the median person.

The procedure requires no training, camera calibration or assumed body size. The triangulation itself can change slightly with the view, so invariance is exact for the formula and approximate for the full procedure.

## 6. Tests of free pressure

### 6.1 First test: real video

Caps were found by colour and followed in 323 and 242 frames. Rules were fixed before running.

| Rule | Interrupted | Queue | Verdict |
|---|---|---|---|
| Ranking against Helbing's pressure at least 0.5 | 0.84 | 0.38 | **Fail** |
| Typical error against it at most 30%, nothing fitted | 106% | 139% | **Fail** |
| Simulated 50° tilt changes the value by at most 15% | 7% | 8% | Pass |

For comparison, density × variance in pixels changed by 13% and 16% under the same tilt.

**Analysis of the outcome.** Two possible causes were separated after the test, and this analysis is therefore exploratory. Against *the same formula* on measured tracks in metres, the pixel reading agreed well: ranking 0.92 and 0.84, typical error 22% and 20%. The use of pixel coordinates was therefore not the cause. The disagreement is with Helbing's definition, which averages over a fixed radius in metres, includes people at the edge, and counts a person's own velocity in their local average. Even with perfect positions the two agree at only 0.46 in the queue.

### 6.2 Second test: three further crowds

To avoid evaluating the measure on the data that informed its design, we wrote new rules and used three crowds that had played no part in designing the measure. (Two of them had been used in earlier, unrelated attempts at camera self-calibration.) Their videos were not available or not time-checked, so measured tracks were passed through a **simulated** camera: 50° tilt, random heading, perspective, 1 cm position noise and 10% of heads missing. In this test Helbing's pressure was corrected for few neighbours and excluded people at the edge.

| | Two-way flow | Semicircle | Lyon festival | Rule | Verdict |
|---|---|---|---|---|---|
| Moments | 1,889 | 150 | 1,105 | | |
| **H1** Ranking against the same formula in metres | 0.95 | 0.92 | 0.93 | ≥ 0.8 | |
| **H1** Typical error against it | 7% | **32%** | 11% | ≤ 30% | **Fail, by 2 points in one crowd** |
| **H2** Ranking against Helbing's pressure | 0.83 | 0.91 | 0.72 | ≥ 0.5 | **Pass** |
| Density × variance, typical error | 21% | 42% | 20% | | |

![Pixels against metres](../figures/pixels_vs_metres.png)

*Figure 4. The uncalibrated reading against the same formula in metres. The band is ±30%.*

![Agreement with Helbing's crowd pressure](../figures/helbing.png)

*Figure 5. Ranking agreement with Helbing's pressure in both tests.*

**Position noise is the main weakness.** The semicircle crowd is packed (7 people per m²) and nearly still (typically 5 cm/s). Noise adds false velocity spread, and such a crowd has little real spread to hide it. We checked this afterwards on 80 of its moments:

| Position noise | 0 cm | 0.5 cm | 1 cm | 2 cm |
|---|---|---|---|---|
| Typical error | 8% | 6% | 35% | 161% |

### 6.3 Correction for position noise

Independent position errors add a covariance N to the true velocity covariance. Velocity was therefore taken as the slope of a line fitted to every frame in a window, N was estimated from the residuals about that line, and N was removed before the determinant was computed. Under a local camera map N transforms exactly as C does, so invariance is retained. The window and estimator were selected on the interrupted and queue crowds only, by a rule fixed in advance, which chose a window of 0.8 s. The three crowds of Section 6.2 were then tested once, with a criterion of at most 30% error in each.

| Typical error (rank agreement) | Two-way flow | Semicircle | Lyon festival | Verdict |
|---|---|---|---|---|
| Original, 2 cm independent noise | 9% (0.93) | 156% (0.80) | 14% (0.93) | |
| Corrected, 2 cm independent noise | 22% (0.94) | **37%** (0.95) | 16% (0.93) | **Fail** |
| Corrected, 2 cm persistent noise | 18% (0.94) | 13% (0.86) | 14% (0.93) | Pass |
| Corrected, no added noise | 21% (0.94) | **36%** (0.95) | 16% (0.93) | **Fail** |

Persistent noise has a correlation time of 0.2 s. An exploratory comparison in the semicircle explains these figures. Against the same formula in metres over the same 0.8 s window, the error was 9% without noise and 12% with independent noise, so independent noise is largely removed and the remaining difference arises because the longer window smooths short movements. With persistent noise the error was 49%, an overestimate that the longer window happens to offset in the table. The pass in that row should therefore not be read as a solution. The correction also increased the error in the two crowds that did not need it.

The error characteristics of a general head detector are unknown. Until they have been measured, absolute readings should not be trusted in packed, nearly still crowds, which are among the most important ones.

## 7. Limitations

- **No real head detector.** Caps were found by colour. A general detector will miss and misplace more heads, and misses will not be random. Sections 6.2 and 6.3 show how strongly misplacement matters.
- **Real video was filmed from above.** The tilt results are simulated. A steep view also hides people, which we did not simulate beyond random misses.
- **No danger occurred.** We show agreement with a measure linked to danger, not that accidents can be predicted.
- **The value is not Helbing's number.** Free pressure ran 1.1 to 2.4 times higher. Published thresholds such as 0.02 per s² must not be applied to it.
- **A calm packed crowd reads low.** Pressure is about agitation. It should be shown beside a density measure, not replace it.
- **Few locations.** Five crowds, four of them volunteers.
- **Novelty.** We searched the web and the first page of results for 11 Google Scholar queries. The search was therefore not exhaustive.

## 8. Conclusion

In these experiments, random selection of test clips inflated the apparent accuracy of a stampede detector, clearly on the measured crowds and marginally on the campus videos. In a new location the detector performed no better than chance on either dataset. We recommend reporting unseen-video and unseen-location results as standard. Part of the difficulty is that a camera carries no information about physical scale. For crowd pressure, that information is not required. The next steps are resistance to persistent position noise, a general head detector, tilted CCTV and a density companion that is as free of setup.

## Reproducibility

Code, saved results and figure scripts: <https://github.com/shri-path/crowd-pressure-from-pixels>. Everything ran on one desktop CPU. Acceptance criteria are stated at the head of each script.

## References

1. Bhola, Srivastava, Nidhan, Kathed. Stampede detection and crowd analysis using CNN-LSTM and Farneback optical flow. *Scientific Reports* 16:16155, 2026. <https://doi.org/10.1038/s41598-026-45262-1>
2. sampurityfist/Stampede-Detection, GitHub, December 2026 (not peer reviewed). <https://github.com/sampurityfist/Stampede-Detection>
3. Nakayama, Onishi. Quantifying Risk in Pedestrian Crowds Using Divergence Estimated from Flows of Head-Tracking Data. BMVC 2025. <https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1024/paper.pdf>
4. Feliciani, Nishinari. Measurement of congestion and intrinsic risk in pedestrian crowds. *Transportation Research Part C*, 2018. (Cited through [3].)
5. Helbing, Johansson, Al-Abideen. The Dynamics of Crowd Disasters: An Empirical Study. *Physical Review E*, 2007. <https://arxiv.org/abs/physics/0701203>
6. Cordes, Schadschneider, Nicolas. Dimensionless numbers reveal distinct regimes in the structure and dynamics of pedestrian crowds. *PNAS Nexus*, 2024. <https://arxiv.org/abs/2307.12786>
7. Estimating Interpersonal Distance and Crowd Density with a Single-Edge Camera. *Computers* 10(11):143, 2021. <https://www.mdpi.com/2073-431X/10/11/143>
8. Rodriguez, Laptev, Sivic, Audibert. Density-aware person detection and tracking in crowds. ICCV 2011. <https://www.di.ens.fr/~josef/publications/rodriguez11b.pdf>
9. Marsden, McGuinness, Little, O'Connor. Holistic Features For Real-Time Crowd Behaviour Anomaly Detection, 2016. <https://arxiv.org/abs/1606.05310>
10. Domain-General Crowd Counting in Unseen Scenarios, 2022. <https://arxiv.org/abs/2212.02573>
11. VelocityNet: Real-Time Crowd Anomaly Detection via Person-Specific Velocity Analysis, 2025. <https://arxiv.org/abs/2510.18187>
12. Counting people from above: Airborne video based crowd analysis, 2013. <https://arxiv.org/abs/1304.6213>
13. ZIP crowd counter, Ma, 2025 (MIT licence). <https://github.com/Yiming-M/ZIP>
14. Almer, Perko, Schrom-Feiertag, Schnabel, Paletta. Critical Situation Monitoring at Large Scale Events from Airborne Video Based Crowd Dynamics Analysis. In *Geospatial Data in a Changing World*, Springer, 2016.
15. Krausz. *Detection and Simulation of Dangerous Human Crowd Behavior*. Doctoral thesis, University of Bonn, 2012.
16. Bhargavan, Verma. A CCTV based early warning framework for crowd safety in high density religious events. *Safety Science* 205:107438, 2027. <https://www.sciencedirect.com/science/article/pii/S0925753526003292>

**Data.** D1 <https://doi.org/10.34735/ped.2018.1> · D2 <https://doi.org/10.34735/ped.2021.12> · D3 <https://doi.org/10.34735/ped.2013.5> · D4 <https://doi.org/10.34735/ped.2013.2> · D5 <https://zenodo.org/records/13830435> · D6 <http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm>
