"""Second attempt at self-calibration: rulers that should also work in slow, packed crowds.

A ruler is a length that is about the same in every crowd. If it is, measuring it in pixels gives the scale.
  sway     how far heads swing from side to side (0.5-3 s movements, slow drift removed)
  contact  how close neighbours get: 5th percentile of the distance to the nearest person
  typical  baseline: median distance to the nearest person (should shrink as crowds get denser)
Test: learn the ruler's length from the other runs, use it on the run left out. Exploratory: these rulers were
chosen after the speed-based idea failed on the queue data.
"""
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import scale_from_motion as sm


def rulers(job):
    path, name = job
    raw = zipfile.ZipFile(path).read(name).decode("utf-8", "ignore")
    head = raw[:1500]
    m = re.search(r"framerate:?\s*([\d.]+)", head, re.I)
    fps = float(m.group(1)) if m else 25.0
    a = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    if (not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", head)):
        a[:, 2:] *= 0.01
    near = []
    for f in np.arange(a[:, 1].min(), a[:, 1].max(), int(fps)):
        p = a[a[:, 1] == f][:, 2:]
        if len(p) >= 8:
            near.append(cKDTree(p).query(p, k=2)[0][:, 1])
    sway = []
    for i in np.unique(a[:, 0]):
        t = a[a[:, 0] == i]
        t = t[np.argsort(t[:, 1])]
        if len(t) < 6 * fps or np.diff(t[:, 1]).max() > 1:
            continue
        p = t[:, 2:]
        fast = gaussian_filter1d(p, 0.08 * fps, axis=0) - gaussian_filter1d(p, 0.5 * fps, axis=0)
        e = int(fps)
        sway.append(np.sqrt((fast[e:-e] ** 2).sum(1).mean()))
    if len(near) < 5 or len(sway) < 8:
        return None
    near = np.concatenate(near)
    place, run, d = sm.load(job)
    return place, run, np.median(d[:, 0]) if len(d) else np.nan, np.median(sway), np.quantile(near, .05), np.median(near)


def main():
    jobs = []
    for z in sorted(sm.DATA.glob("juelich_*/*raj*txt*.zip")):
        try:
            jobs += [(str(z), n) for n in zipfile.ZipFile(z).namelist() if n.endswith(".txt") and "__MACOSX" not in n]
        except zipfile.BadZipFile:
            print("still downloading:", z.name)
    with ProcessPoolExecutor(8) as ex:
        r = [x for x in ex.map(rulers, jobs) if x and np.isfinite(x[2])]
    v, place = np.array([x[2:] for x in r]), np.array([x[0] for x in r])
    print(f"{'run':36}{'people/m2':>10}{'sway cm':>9}{'contact cm':>11}{'typical cm':>11}")
    for x in r:
        print(f"{(x[0][8:] + ' ' + x[1])[:35]:36}{x[2]:10.1f}{100 * x[3]:9.1f}{100 * x[4]:11.1f}{100 * x[5]:11.1f}")
    for label, group in [("leave one run out", np.arange(len(r)))] + ([("leave one experiment out", place)] if len(set(place)) > 1 else []):
        print(f"\n{label}: typical density error")
        for k, n in ((1, "sway"), (2, "contact"), (3, "typical")):
            e = [(v[i, k] / np.median(v[group != group[i], k])) ** -2 for i in range(len(r))]
            # ruler measured too long -> scale too small -> density misjudged by the square
            e = 1 / np.array(e)
            print(f"  {n:8} median {np.median(np.abs(e - 1)):4.0%}   worst tenth {np.quantile(np.abs(e - 1), .9):4.0%}"
                  f"   link with density {np.corrcoef(np.log(v[:, 0]), np.log(v[:, k]))[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
