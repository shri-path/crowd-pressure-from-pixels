"""Time of every two-way clip on the clock of the measured positions (16 per second).

The distributed two-way videos do not keep an even clock, so one offset per video is wrong (see results/twoway_align.txt: independent clips agree on the
camera, scale 90 px/m and shift 597,519, but not on one offset). Each frame is therefore matched on its own; the 7 frames of a clip must lie on a line.
Kept: median match of at least 90% near the centre of view, and all frames within 1.5 position frames of the line. Rule set before the pressure was scored.
Only matching of heads is used here, never the pressure.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from detector_test import load, tracks
from head_size import basis
from inspect_videos import ROOT, pairs
A0 = lambda q: (q - (-.5, 2)) * (90, -90) + (597, 519)
CEN = lambda q: np.abs(q[:, 0] + .5) < 2.2


def poly(W): return lambda q: basis((q - (-.5, 2)) / 3, 3) @ W


def one(a):
    r, k, fr, B, p, W = a; T = tracks(p); f = A0 if W is None else poly(W); n = T.shape[1]; tr = [cKDTree(b[:, :2]) if len(b) > 12 else None for b in B]
    if any(t is None for t in tr): return r, k, None
    Z = {}
    def sc(j, m):
        if m not in Z: q = T[:, m]; q = q[np.isfinite(q[:, 0])]; q = q[CEN(q)]; Z[m] = f(q)
        return -1 if len(Z[m]) < 10 else (tr[j].query(Z[m])[0] < 90 * .13).mean() - np.minimum(tr[j].query(Z[m])[0], 30).mean() / 1000
    m0 = max(range(n), key=lambda m: sc(3, m)); m = [max(range(max(0, m0 - 24), min(n, m0 + 25)), key=lambda x: sc(j, x)) for j in range(7)]
    s, i = np.polyfit(range(7), m, 1); res = np.abs(np.array(m) - np.polyval((s, i), range(7))).max(); X, Y = [], []
    for j in range(7):
        q = T[:, m[j]]; q = q[np.isfinite(q[:, 0])]
        if len(q): z = f(q); d, o = tr[j].query(z); w = d < 90 * .15; X.append(q[w]); Y.append(B[j][o[w], :2])
    return r, k, (np.median([sc(j, m[j]) for j in range(7)]), s, i, res, np.concatenate(X), np.concatenate(Y), len(Z[m0]))


if __name__ == "__main__":
    P = {p[1]: p for p in pairs() if "twoway" in p[0]}; C = [(r, k, f, B, P[r]) for (e, r), v in load().items() if e == "twoway" for k, (f, B, _) in v.items() if k < 100 and len(B) == 7]; W = None
    with ProcessPoolExecutor(14) as ex:
        for step in range(3):                                              # one fixed camera: refine a single smooth map from all well-matched clips
            R = list(ex.map(one, [(*c, W) for c in C])); G = [(r, k, x) for r, k, x in R if x and x[0] >= .9 and x[3] <= 1.5 and x[1] > .5]
            X, Y = (np.concatenate([x[i] for *_, x in G]) for i in (4, 5)); W = np.linalg.lstsq(basis((X - (-.5, 2)) / 3, 3), Y, rcond=None)[0]
            print(f"pass {step}: {len(G)} of {len(C)} clips kept, {len(X)} matches, map misfit {np.median(np.linalg.norm(poly(W)(X) - Y, axis=1)):.1f} px, match {np.median([x[0] for *_, x in G]):.0%}")
    print("position frames per video frame:", np.round(np.percentile([x[1] for *_, x in G], [0, 25, 50, 75, 100]), 2), "| clips per video", {v[-4:]: sum(r == v for r, *_ in G) for v in P})
    np.savez(ROOT / "results/twoway_time.npz", W=W, video=[r for r, *_ in G], clip=[k for _, k, _ in G], slope=[x[1] for *_, x in G], start=[x[2] for *_, x in G])
