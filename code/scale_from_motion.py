"""Can a camera find its own scale (metres per pixel) just by watching a crowd move?

Idea: crowds slow down in a known way as they get denser (Weidmann's curve). A camera measures density
per pixel^2 and speed in pixels per second; only one scale makes both fit the curve.
Test: take real tracks measured in metres, hide the unit, recover it. No video needed yet.
Settings fixed before results. Reported number: estimated density / true density (1.00 = perfect).
Methods
  walk      baseline: assume the fastest people (95th percentile) walk at 1.34 m/s
  jam       baseline: assume the densest spots (95th percentile) hold 4 people per m^2
  curve     fit everyone to the curve
  curve-top fit only the fastest people at each density (others may simply be waiting)
"""
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import Voronoi, ConvexHull, QhullError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STEP = 1.0  # seconds between sampled moments; speed is measured over one second


def weidmann(rho):
    return np.maximum(1.34 * (1 - np.exp(-1.913 * (1 / np.maximum(rho, 1e-3) - 1 / 5.4))), 0.01)


def load(job):
    """Return people's local density and speed for one run, in true metres."""
    path, name = job
    raw = zipfile.ZipFile(path).read(name).decode("utf-8", "ignore")
    head = raw[:1500]
    fps = re.search(r"framerate:?\s*([\d.]+)", head, re.I)
    fps = float(fps.group(1)) if fps else 25.0
    unit = 0.01 if (not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", head)) else 1.0
    a = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    a[:, 2:] *= unit
    lag = int(round(fps * STEP))
    pos = {(int(i), int(f)): (x, y) for i, f, x, y in a}
    out = []
    for f in range(int(a[:, 1].min()), int(a[:, 1].max()) - lag, lag):
        now = a[a[:, 1] == f]
        if len(now) < 8:
            continue
        p = now[:, 2:]
        try:
            v, hull = Voronoi(p), ConvexHull(p)
        except QhullError:
            continue
        eq = hull.equations
        for k, i in enumerate(now[:, 0].astype(int)):
            reg = v.regions[v.point_region[k]]
            q = pos.get((i, f + lag))
            if q is None or not reg or -1 in reg:
                continue
            c = v.vertices[reg]
            if (c @ eq[:, :2].T + eq[:, 2] > 1e-9).any():  # cell reaches outside the crowd
                continue
            area = ConvexHull(c).volume
            out.append((1 / area, np.hypot(q[0] - p[k, 0], q[1] - p[k, 1]) / STEP))
    return Path(path).parent.name, Path(name).stem, np.array(out).reshape(-1, 2)


def top_speeds(d, v):
    edges = np.quantile(d, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, 9)
    return (np.array([np.median(d[b == k]) for k in range(10) if (b == k).any()]),
            np.array([np.quantile(v[b == k], .85) for k in range(10) if (b == k).any()]))


def fit(d, v, d95):
    # try every scale for which the densest spots hold between 0.2 and 8 people per m^2
    s = np.sqrt(d95 / np.geomspace(0.2, 8, 400))
    rho, sp = d[None] / s[:, None] ** 2, v[None] * s[:, None]
    w = weidmann(rho)
    return s[(np.abs(sp - w) / (sp + w)).mean(1).argmin()]


def estimates(rho, speed):
    k = 137.0  # hidden unit: pixels per metre; the methods never see it
    d, v = rho / k ** 2, speed * k
    d95 = np.quantile(d, .95)
    s = {"walk": 1.34 / np.quantile(v, .95), "jam": np.sqrt(d95 / 4), "curve": fit(d, v, d95),
         "curve-top": fit(*top_speeds(d, v), d95)}
    return {m: (1 / (k * x)) ** 2 for m, x in s.items()}


def self_check():
    rng = np.random.default_rng(0)
    rho = rng.uniform(.3, 4, 3000)
    e = estimates(rho, weidmann(rho) * rng.lognormal(0, .1, 3000))
    assert abs(e["curve"] - 1) < .1, e
    print("self-check passed", {m: round(x, 2) for m, x in e.items()})


def main():
    self_check()
    jobs = []
    for z in sorted(DATA.glob("juelich_*/*raj*txt*.zip")):
        try:
            jobs += [(str(z), n) for n in zipfile.ZipFile(z).namelist() if n.endswith(".txt") and "__MACOSX" not in n]
        except zipfile.BadZipFile:
            print("still downloading:", z.name)
    with ProcessPoolExecutor(8) as ex:
        runs = [r for r in ex.map(load, jobs) if len(r[2]) >= 100]
    res = {}
    print(f"\n{'run':34}{'people-secs':>11}{'true p/m2':>10}{'true m/s':>9}   " + "".join(f"{m:>11}" for m in ("walk", "jam", "curve", "curve-top")))
    for place, name, a in runs:
        e = estimates(a[:, 0], a[:, 1])
        res.setdefault(place, []).append(e)
        print(f"{(place[8:] + ' ' + name)[:33]:34}{len(a):11d}{np.median(a[:, 0]):10.1f}{np.median(a[:, 1]):9.2f}   " + "".join(f"{x:11.2f}" for x in e.values()))
    print("\ntypical density error (median over runs)")
    for place, es in res.items():
        print(f"  {place:22}" + "".join(f"{m} {np.median([abs(e[m] - 1) for e in es]):5.0%}   " for m in es[0]))


if __name__ == "__main__":
    self_check() if "--self-check" in sys.argv else main()
