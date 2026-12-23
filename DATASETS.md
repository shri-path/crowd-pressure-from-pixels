# Video and data sources

This page lists every video source used or examined in this work, with its title, a short summary, direct links, terms of use, and the place where it was used. **No video is redistributed in this repository.** Two pictures per source show what each contains; frames are reduced and softened to protect the people shown. Links were checked in December 2026. Please cite the original authors when using their recordings.

`sh code/download.sh` retrieves the files listed in [`code/downloads.txt`](code/downloads.txt). The Head Tracking 21 videos must be obtained separately, and the Cchead frames are retrieved by `bare_heads.py get`.

## Overview

| # | Title | Type | View | Terms | Used in |
|---|---|---|---|---|---|
| 1 | [Crowds in front of bottlenecks](#1-crowds-in-front-of-bottlenecks-queue) ("queue") | Video and measured tracks | Overhead | CC BY 4.0 | Paper, Sections 4, 6.1, 6.3 and 6.4 |
| 2 | [Interrupting a moving pedestrian crowd](#2-interrupting-a-moving-pedestrian-crowd-interrupted-crowd) ("interrupted crowd") | Video and measured tracks | Overhead | CC BY 4.0 | Sections 4, 6.1, 6.3 and 6.4 |
| 3 | [Corridor, bidirectional flow](#3-corridor-bidirectional-flow-two-way-flow) ("two-way flow") | Video and measured tracks | Overhead | CC BY 4.0 | Sections 6.2, 6.3 and 6.4 |
| 4 | [Entrance 1, semicircle setup](#4-entrance-1-semicircle-setup-semicircle) ("semicircle") | Measured tracks | Overhead | CC BY 4.0 | Sections 6.2 and 6.3 |
| 5 | [Festival of Lights, Lyon](#5-festival-of-lights-lyon) | Measured tracks | Overhead | CC BY 4.0 | Sections 6.2 and 6.3 |
| 6 | [UCSD Anomaly Detection Dataset](#6-ucsd-anomaly-detection-dataset-campus-videos) ("campus videos") | Video | Elevated | None stated | Section 4 |
| 7 | [Head Tracking 21 (CroHD)](#7-head-tracking-21-crohd-oblique-street-video) | Video and head labels | Oblique | CC BY-NC-SA 3.0 | Section 7, preliminary test |
| 8 | [Cchead, school car park](#8-cchead-school-car-park-people-without-caps) | Video frames and head labels | Overhead | CC BY-NC 4.0 | Section 7, test without caps |

---

## 1. Crowds in front of bottlenecks ("queue")

| Narrow corridor (video 110) | Wide corridor (video 030) |
|---|---|
| ![Narrow corridor (video 110)](dataset_pictures/1a_queue_narrow.jpg) | ![Wide corridor (video 030)](dataset_pictures/1b_queue_wide.jpg) |

*Frames: Forschungszentrum Jülich, CC BY 4.0; reduced and softened.*

- **Full title:** *Crowds in front of bottlenecks from the perspective of physics and social psychology*
- **Source:** Forschungszentrum Jülich, Ruhr University Bochum and University of Wuppertal, 2018. [Dataset page](https://ped.fz-juelich.de/da/doku.php?id=crowdqueue), [doi:10.34735/ped.2018.1](https://doi.org/10.34735/ped.2018.1)
- **Summary:** Groups of volunteers in orange caps move towards a gate through corridors of different widths, with differing instructions about motivation.
- **Direct links:** [videos](https://ped.fz-juelich.de/experiments/2018.01.23_Wuppertal_Entrance/data/2018crowdqueue/videos.zip), [measured tracks](https://ped.fz-juelich.de/experiments/2018.01.23_Wuppertal_Entrance/data/2018crowdqueue/trajectories_txt.zip)
- **Use here:** evaluation of the stampede detector (Section 4), first test of free pressure (6.1), selection of the noise correction (6.3) and test with a general head detector (6.4). For 6.4, `120_c_12_h-`, `250_q_45_h0` and `280_c_34_h-` were left out because they appear in the detector's training list; the remaining 21 videos were used.
- **Scripts:** `audit.py`, `free_pressure.py`, `noise_fix.py`, `detector_run.py`, `detector_test.py`

## 2. Interrupting a moving pedestrian crowd ("interrupted crowd")

| Part of the group near the entrance (video 3C070) | Crowd packed at the entrance (video 3C120) |
|---|---|
| ![Part of the group near the entrance (video 3C070)](dataset_pictures/2a_interrupted_sparse.jpg) | ![Crowd packed at the entrance (video 3C120)](dataset_pictures/2b_interrupted_dense.jpg) |

*Frames: Forschungszentrum Jülich, CC BY 4.0; reduced and softened.*

- **Full title:** *Psychological effects of interrupting a moving pedestrian crowd*
- **Source:** Forschungszentrum Jülich, CroMa project, 2021. [Dataset page](https://ped.fz-juelich.de/da/doku.php?id=interruption_crowd), [doi:10.34735/ped.2021.12](https://doi.org/10.34735/ped.2021.12)
- **Summary:** Groups of 80 to 110 volunteers in green caps approach an entrance as if attending a concert. Their movement is interrupted and later resumed.
- **Direct links:** [videos](https://ped.fz-juelich.de/experiments/2021.10.08_Duesseldorf_MEH_CroMa/data/crowd_management/2021interruption_crowd/study_2/Videos.zip), [measured tracks](https://ped.fz-juelich.de/experiments/2021.10.08_Duesseldorf_MEH_CroMa/data/crowd_management/2021interruption_crowd/study_2/Trajectories_txt.zip)
- **Use here:** Sections 4, 6.1, 6.3 and 6.4, as above. For 6.4, `3C080` was left out because it appears in the detector's training list; `3C070`, `3C090`, `3C100`, `3C110` and `3C120` were used.
- **Scripts:** as for source 1

## 3. Corridor, bidirectional flow ("two-way flow")

| Looser flow (video a_03) | Dense flow (video b_08) |
|---|---|
| ![Looser flow (video a_03)](dataset_pictures/3a_twoway_start.jpg) | ![Dense flow (video b_08)](dataset_pictures/3b_twoway_dense.jpg) |

*Frames: Forschungszentrum Jülich, CC BY 4.0; reduced and softened.*

- **Full title:** *Corridor, bidirectional flow*
- **Source:** Forschungszentrum Jülich, University of Wuppertal and University of Siegen, 2013. [Dataset page](https://ped.fz-juelich.de/da/doku.php?id=corridor6), [doi:10.34735/ped.2013.5](https://doi.org/10.34735/ped.2013.5)
- **Summary:** Two streams of volunteers in white caps walk in opposite directions along a corridor.
- **Direct links:** [videos](https://ped.fz-juelich.de/experiments/2013.06.19_Duesseldorf_Messe_BaSiGo/data/2013bidirectional/2013bidirectional_videos.zip), [measured tracks](https://ped.fz-juelich.de/experiments/2013.06.19_Duesseldorf_Messe_BaSiGo/data/2013bidirectional/2013bidirectional_trajectories_txt.zip)
- **Use here:** measured tracks in the second test (6.2) and the correction (6.3); videos as the main test with a general head detector (6.4). The videos have an uneven clock. Clips were timed individually and 21 of 75 were retained, from `a_01` to `a_05`, `b_04`, `b_05`, `b_06`, `b_07` and `b_08`.
- **Scripts:** `free_pressure_fresh.py`, `noise_fix.py`, `twoway_time.py`, `detector_test.py`

## 4. Entrance 1, semicircle setup ("semicircle")

| Early in the recording | Midway through the recording |
|---|---|
| ![Early in the recording](dataset_pictures/4a_semicircle_early.jpg) | ![Midway through the recording](dataset_pictures/4b_semicircle_later.jpg) |

*Frames: Forschungszentrum Jülich, CC BY 4.0; reduced and softened. They show the scene; only the measured tracks were used here.*

- **Full title:** *Entrance 1, entry without guiding barriers (semicircle setup)*
- **Source:** Forschungszentrum Jülich, 2013. [Dataset page](https://ped.fz-juelich.de/da/doku.php?id=entrance_semicircle), [doi:10.34735/ped.2013.2](https://doi.org/10.34735/ped.2013.2)
- **Summary:** A dense, almost stationary crowd presses towards an entrance without guiding barriers.
- **Direct links:** [measured tracks](https://ped.fz-juelich.de/experiments/2013.06.19_Duesseldorf_Messe_BaSiGo/data/2013entrance_semicircle/2013entrance_semicircle_trajectories_txt.zip), [video](https://ped.fz-juelich.de/experiments/2013.06.19_Duesseldorf_Messe_BaSiGo/data/2013entrance_semicircle/2013entrance_semicircle_video.zip)
- **Use here:** measured tracks only, seen through a simulated camera (6.2 and 6.3). The video was not used in the reported results, because it appears in the head detector's training list.
- **Scripts:** `free_pressure_fresh.py`, `noise_fix.py`

## 5. Festival of Lights, Lyon

| Sequence TopView_1A | Sequence TopView_2A |
|---|---|
| ![Sequence TopView_1A](dataset_pictures/5a_lyon.jpg) | ![Sequence TopView_2A](dataset_pictures/5b_lyon.jpg) |

*The archive contains no video. The plots show measured positions (dots) and recent paths (lines), drawn from the data of Dufour and colleagues, CC BY 4.0.*

- **Full title:** *Dense Crowd Dynamics and Pedestrian Trajectories: A Multiscale Field Study at the Fête des Lumières in Lyon*
- **Source:** Dufour and colleagues, 2024. [Zenodo record and doi:10.5281/zenodo.13830435](https://zenodo.org/records/13830435), [article](https://arxiv.org/abs/2410.05288)
- **Summary:** Measured paths of visitors at a real public festival. The archive contains tracks, not video.
- **Direct link:** [Data_Madras.zip](https://zenodo.org/api/records/13830435/files/Data_Madras.zip/content)
- **Use here:** top-view tracks, seen through a simulated camera (6.2 and 6.3), and the illustration of three camera views.
- **Scripts:** `free_pressure_fresh.py`, `noise_fix.py`, `demo.py`

## 6. UCSD Anomaly Detection Dataset ("campus videos")

| Ped1, seen at an angle | Ped2, seen from the side |
|---|---|
| ![Ped1, seen at an angle](dataset_pictures/6a_ucsd_ped1.jpg) | ![Ped2, seen from the side](dataset_pictures/6b_ucsd_ped2.jpg) |

*Schematics, not video frames, because the dataset states no licence. Figures mark the approximate positions of moving people in one frame. The [dataset page](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm) shows real examples.*

- **Source:** University of California San Diego. [Dataset page](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm)
- **Summary:** Pedestrian walkways filmed by a stationary, elevated camera, with natural variation in crowding and occasional cyclists, skaters and carts.
- **Direct link:** [UCSD_Anomaly_Dataset.tar.gz](http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz)
- **Terms:** no licence is stated. None of its images are reproduced here.
- **Use here:** evaluation of the stampede detector on public video (Section 4). Density labels were estimated by a crowd counter.
- **Scripts:** `clips.py`, `audit.py`

## 7. Head Tracking 21 (CroHD), oblique street video

| Station concourse (HT21-01) | Large street crossing (HT21-03) |
|---|---|
| ![Station concourse (HT21-01)](dataset_pictures/7a_station.jpg) | ![Large street crossing (HT21-03)](dataset_pictures/7b_crossing.jpg) |

*Frames: Head Tracking 21, Sundararaman and colleagues; reduced, cropped and softened. These two pictures are shared under CC BY-NC-SA 3.0, not under the licence of this repository.*

- **Full title:** *Tracking Pedestrian Heads in Dense Crowd*
- **Source:** Sundararaman and colleagues, 2021. [Challenge page](https://motchallenge.net/data/Head_Tracking_21/), [article](https://arxiv.org/abs/2103.13516)
- **Summary:** Public places filmed at an angle, with heads labelled by hand.
- **Direct links:**

| Video | Scene, as observed | Labelled heads per frame |
|---|---|---|
| [HT21-01](https://motchallenge.net/sequenceVideos/HT21-01-raw.mp4) | Station concourse | about 50 |
| [HT21-02](https://motchallenge.net/sequenceVideos/HT21-02-raw.mp4) | Public square at night | about 220 |
| [HT21-03](https://motchallenge.net/sequenceVideos/HT21-03-raw.mp4) | Large street crossing | about 260 |
| [HT21-04](https://motchallenge.net/sequenceVideos/HT21-04-raw.mp4) | Busy covered entrance | about 175 |
| [Labels](https://motchallenge.net/data/HT21Labels.zip) | Head positions and identities, drawn for 1920 × 1080 | |

- **Use here:** preliminary test on oblique views, in which the criteria were not met (Section 7). The videos at these links are 960 × 540, half the original resolution.
- **Scripts:** `street_test.py`, `street_diagnose.py`

## 8. Cchead, school car park (people without caps)

| First recording (`overhead_25fps_train`) | Second recording (`overhead_25fps_test`) |
|---|---|
| ![First recording](dataset_pictures/8a_carpark_first.jpg) | ![Second recording](dataset_pictures/8b_carpark_second.jpg) |

*Frames: Cchead; reduced and softened. These two pictures are shared under CC BY-NC 4.0, not under the licence of this repository.*

- **Source:** [Dataset page](https://www.kaggle.com/datasets/sunkailai/cchead), [article](https://arxiv.org/abs/2408.05877)
- **Summary:** People without caps walk through a school car park, filmed from almost directly above. Heads are labelled by hand with identities. There are no measurements in metres. The full collection contains ten scenes; only these two recordings were used.
- **Use here:** 15 clips from each recording, to test the complete procedure without caps. The criteria were not met (Section 7).
- **Scripts:** `bare_heads.py` (its `get` step retrieves only the frames and labels required)

---

## Examined but not used in the reported results

| Title | Summary | Terms | Reason |
|---|---|---|---|
| [UMN crowd activity](https://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi) | Staged scenes in which groups suddenly run | None stated | A caption naming the abnormal scenes is printed in the picture. The security certificate of this site was not accepted by our software |
| [DUT](https://github.com/dongfang-steven-yang/vci-dataset-dut) | Students and vehicles on a campus, filmed by drone | None stated | Whole-body tracks only |
| [Grand Bassin traffic](https://zenodo.org/records/21321449) | Maha Shivaratri pilgrimage, Mauritius, near-vertical and roadside views | CC BY-NC-SA 4.0 | Pictures 0.5 s apart, labelled by machine |

## Related resource

The head detector was trained on the [RPEE-Heads](https://doi.org/10.34735/ped.2024.2) picture collection (Abubaker and colleagues, 2024, CC BY-SA 4.0). It includes other recordings from sources 1 and 2, which is why overlapping videos were left out of Section 6.4.
