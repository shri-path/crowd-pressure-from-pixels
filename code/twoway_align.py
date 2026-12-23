"""Independent check of the two-way time alignment. Uses only the match between detected heads and measured positions, never the pressure results.
For every clip on its own: which time, orientation, scale and shift bring the middle-frame heads onto the measured positions near the centre of view?
If the answers are right, all clips agree on orientation, scale and shift (one fixed camera) and clips of a video agree on the time offset."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from detector_test import at, fin, load, tracks
from inspect_videos import pairs
def one(a):
    r, k, n, c, p = a; T = tracks(p); c = c[:, :2]; best = []; O = [np.array(o, float) for o in ([[1, 0], [0, 1]], [[-1, 0], [0, -1]], [[1, 0], [0, -1]], [[-1, 0], [0, 1]])]; tr = cKDTree(c)
    for b in range(-300, 1001, 2):
        q = fin(at(T, 2 * n + b))
        if len(q) < 30: continue
        q = q - (-.5, 2); q = q[np.abs(q[:, 0]) < 2.2]
        if len(q) < 20: continue
        for o, R in enumerate(O):
            for s in np.arange(60, 121, 5):
                z = q @ R.T * s; D = (c[:, None] - z[None]).reshape(-1, 2); h = s * .1; g = np.round(D / h).astype(int); g = g[(np.abs(g[:, 0] * h - 640) < 250) & (np.abs(g[:, 1] * h - 540) < 150)]
                if not len(g): continue
                key = (g[:, 0] + 500) * 1000 + g[:, 1] + 500; cnt = np.bincount(key); m = cnt.argmax(); t = np.array([m // 1000 - 500, m % 1000 - 500]) * h
                if cnt[m] < .25 * len(q): continue
                d, i = tr.query(z + t); w = d < .15 * s; best.append((w.mean(), b, o, s, *(t + (np.median((c[i] - z - t)[w], 0) if w.any() else 0)).round(), len(q)))
    best.sort(reverse=True); second = next((x[0] for x in best if abs(x[1] - best[0][1]) > 16), 0) if best else 0
    return r, k, n, best[0] if best else None, second
if __name__ == "__main__":
    P = {p[1]: p for p in pairs() if "twoway" in p[0]}; J = [(r, k, int(f[len(f) // 2]), B[len(B) // 2], P[r]) for (e, r), v in load().items() if e == "twoway" for k, (f, B, _) in v.items() if k < 100 and k in (1, 2, 3) and len(B[len(B) // 2]) > 40]
    with ProcessPoolExecutor(14) as ex:
        for r, k, n, b, s in ex.map(one, J): print(r, k, "video frame", n, "| none" if b is None else f"| match {b[0]:.0%} (next best {s:.0%}) offset {b[1]} orientation {b[2]} scale {b[3]} shift {b[4]:.0f},{b[5]:.0f} people {b[6]}", flush=True)
