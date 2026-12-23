"""Is the head_size.py result caused by the colour limits or by the videos left out? Repeats it with looser/stricter limits, all videos kept."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
import head_size as hs
from inspect_videos import pairs
LIM = {"as run": hs.HSV, "looser": {"queue": ((0, 110, 90), (20, 255, 255)), "interrupted": ((24, 60, 50), (55, 255, 255))},
       "stricter": {"queue": ((4, 180, 160), (14, 255, 255)), "interrupted": ((30, 115, 105), (45, 255, 255))}}
def go(a):
    hs.HSV = LIM[a[0]]; return a[0], hs.one(a[1])
if __name__ == "__main__":
    J = [(k, p) for k in LIM for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
    J.sort(key=lambda a: a[1][0])
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(go, J))
    for k in LIM:
        for only in (True, False):
            r = [x for n, x in R if n == k and x[2] is not None and len(x[2]) and (not only or (x[3][:, 4].mean() > .7 and np.median(x[3][:, 5]) < .08))]
            if len({x[0] for x in r}) < 2:
                print(k, 'too few videos matched', only); continue
            F = {e: np.concatenate([x[3] for x in r if x[0] == e]) for e in ("interrupted", "queue")}
            F = {e: f[np.isfinite(f[:, 1])] for e, f in F.items()}
            Z = {e: np.median(np.concatenate([x[2] for x in r if x[0] == e])[:, 3]) * 100 for e in F}
            K = {e: np.median(f[:, 1] / f[:, 2] ** 2) for e, f in F.items()}
            o = {"queue": "interrupted", "interrupted": "queue"}
            print(f"{k:9}{'good match' if only else 'all videos':11} size {Z['interrupted']:.1f} / {Z['queue']:.1f} cm" + "".join(f" | {e[:5]} n={len(f)} rank {spearmanr(f[:,2],f[:,1])[0]:.2f} err {np.median(abs(K[o[e]]*f[:,2]**2/f[:,1]-1)):.0%}" for e, f in F.items()))
