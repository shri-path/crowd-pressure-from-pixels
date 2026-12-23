"""Turn videos into the inputs used by the 2026 Scientific Reports detector (Farneback flow + 4 motion numbers).

As in the paper: 224x224 frames, flow averaged over the 3 colour channels, 16-frame clips overlapping by 12, 4 levels.
Smaller here for the CPU: flow maps are shrunk to 56x56 and only some 40-frame stretches of each video are used.
Labels (the paper labelled by hand and has not released them):
  measured crowds (queue, interrupted): median people per m^2 from head positions, exact in time with the video
  UCSD ped1/ped2: number of people from an existing counter (approximate)
Levels are quarters of each group's own values, matching the paper's equal-sized classes.
"""
import re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results" / "clips"
STRETCH = 41  # frames, giving 40 flow maps and 7 overlapping clips


def features(imgs):
    """imgs: consecutive 224x224 colour frames -> flow maps (n-1, 2, 56, 56) and 4 numbers per frame."""
    from numpy import histogram
    flows, nums, prev = [], [], None
    for a, b in zip(imgs[:-1], imgs[1:]):
        f = np.mean([cv2.calcOpticalFlowFarneback(a[..., c], b[..., c], None, .5, 3, 15, 3, 5, 1.2, 0) for c in range(3)], 0)
        acc = 0. if prev is None else np.linalg.norm(f - prev, axis=2).mean()
        div = np.abs(cv2.Sobel(f[..., 0], cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(f[..., 1], cv2.CV_32F, 0, 1, ksize=3)).mean()
        x, y = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32) for i in (a, b))
        g = lambda i: cv2.GaussianBlur(i, (11, 11), 1.5)
        mx, my = g(x), g(y)
        ssim = ((2 * mx * my + 6.5) * (2 * (g(x * y) - mx * my) + 58.5) / ((mx**2 + my**2 + 6.5) * (g(x*x) - mx**2 + g(y*y) - my**2 + 58.5))).mean()
        p = histogram(np.linalg.norm(f, axis=2), 32)[0] / f[..., 0].size
        nums.append((acc, div, 1 - ssim, -(p[p > 0] * np.log2(p[p > 0])).sum()))
        flows.append(cv2.resize(f, (56, 56), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
        prev = f
    return np.array(flows, np.float16), np.array(nums, np.float32)


def density_at(pos, f):
    from scipy.spatial import ConvexHull, QhullError, Voronoi
    p = pos.get(f)
    if p is None or len(p) < 8:
        return np.nan
    try:
        v, h = Voronoi(p), ConvexHull(p).equations
    except QhullError:
        return np.nan
    d = []
    for k in v.point_region:
        r = v.regions[k]
        if r and -1 not in r:
            c = v.vertices[r]
            if (c @ h[:, :2].T + h[:, 2] <= 1e-9).all():
                d.append(1 / ConvexHull(c).volume)
    return np.median(d) if len(d) >= 3 else np.nan


def juelich(job):
    import io, zipfile, av
    exp, run, tz, tn = job
    raw = zipfile.ZipFile(tz).read(tn).decode("utf-8", "ignore")
    a = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    pos = {int(f): a[a[:, 1] == f][:, 2:] for f in np.unique(a[:, 1])}
    step = 2 if exp == "interrupted" else 1  # both become 25 frames per second
    every = 41 * 5 if exp == "interrupted" else 41 * 2
    out, buf, n = [], [], -1
    for i, fr in enumerate(av.open(str(DATA / f"juelich_{exp}/videos/{run}.mp4")).decode(video=0)):
        if i % step:
            continue
        n += 1
        if n % every >= STRETCH:
            continue
        if n % every == 0:
            buf, start = [], i
        buf.append(cv2.resize(fr.to_ndarray(format="bgr24"), (224, 224), interpolation=cv2.INTER_LINEAR))
        if len(buf) == STRETCH:
            lab = [density_at(pos, start + step * (k + 8)) for k in range(0, 25, 4)]
            if np.isfinite(lab).all():
                out.append((*features(buf), lab))
    return exp, run, out


def ucsd(job):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "code"))
    import run_counter as rc
    from torchvision.transforms.functional import normalize, to_tensor
    place, clip, files = job
    model, out = ucsd.__dict__.setdefault("m", None) or rc.load_model(), []
    ucsd.m = model
    for s in range(0, len(files) - STRETCH + 1, 80):
        full = [cv2.imread(str(f)) for f in files[s:s + STRETCH]]
        lab = []
        for k in range(0, 25, 4):
            im = cv2.resize(full[k + 8], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            with torch.inference_mode():
                r = model(normalize(to_tensor(im[..., ::-1].copy()), rc.MEAN, rc.STD)[None])
            lab.append(float((r[-1] if isinstance(r, (tuple, list)) else r).sum()))
        out.append((*features([cv2.resize(i, (224, 224), interpolation=cv2.INTER_LINEAR) for i in full]), lab))
    return place, clip, out


def main():
    from inspect_videos import pairs
    OUT.mkdir(parents=True, exist_ok=True)
    j = [(p[0][8:], p[1], p[4], p[5]) for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
    base = DATA / "ucsd/extracted/UCSD_Anomaly_Dataset.v1p2"
    u = []
    for ped in ("UCSDped1", "UCSDped2"):
        for d in sorted(x for part in ("Train", "Test") for x in (base / ped / part).iterdir() if x.is_dir() and re.fullmatch(r"(Train|Test)\d+", x.name)):
            u.append((ped, d.name, sorted(f for f in d.glob("*.tif") if not f.name.startswith("._"))))
    with ProcessPoolExecutor(12) as ex:
        for name, fn, jobs in (("measured", juelich, j), ("ucsd", ucsd, u)):
            F, N, L, P, V, S = [], [], [], [], [], []
            for place, vid, stretches in ex.map(fn, jobs):
                for q, (f, m, lab) in enumerate(stretches):
                    F.append(f); N.append(m); L.append(lab); P.append(place); V.append(f"{place}/{vid}"); S.append(q)
            np.savez(OUT / f"{name}.npz", flow=np.array(F), nums=np.array(N), label=np.array(L), place=np.array(P), video=np.array(V))
            P = np.array(P)
            print(name, "stretches", len(F), "clips", 7 * len(F), {p: (int((P == p).sum()), np.round(np.quantile(np.array(L)[P == p], [0, .25, .5, .75, 1]), 1).tolist()) for p in sorted(set(P))}, flush=True)


if __name__ == "__main__":
    main()
