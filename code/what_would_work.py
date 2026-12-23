"""With perfect head positions, which measurement ranks crowding correctly? (exploratory; sets the ceiling)
Labels as in audit.py (median people per m^2 from each person's own cell). gap = distance to nearest neighbour.
blur s = density around the average person, smoothed over s metres (what a counter's blurry map can offer).
noise = heads misplaced at random by that many cm; missed = share of heads not found.
"""
import io, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from clips import density_at
from inspect_videos import pairs

def one(p):
    exp = p[0][8:]
    a = np.loadtxt(io.StringIO(zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3))
    rng, out = np.random.default_rng(0), []
    for f in np.unique(a[:, 1])[::100 if exp == "interrupted" else 50]:
        pos = a[a[:, 1] == f][:, 2:]
        y = density_at({0: pos}, 0)
        if not np.isfinite(y):
            continue
        gap = lambda q: -np.median(cKDTree(q).query(q, k=2)[0][:, 1])
        D = ((pos[:, None] - pos[None]) ** 2).sum(-1)
        r = [len(pos), gap(pos)] + [(np.exp(-D / (2 * s * s)).sum(1) / (2 * np.pi * s * s)).mean() for s in (.3, .6, 1.2)]
        r += [gap(pos + rng.normal(0, .05, pos.shape)), gap(pos + rng.normal(0, .10, pos.shape))]
        for m in (.1, .3):
            k = rng.random(len(pos)) > m
            r.append(gap(pos[k]) if k.sum() > 3 else np.nan)
        out.append((y, *r))
    return exp, np.array(out).reshape(-1, 10)

if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(one, [p for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]))
    names = ["true count", "gap", "blur 0.3 m", "blur 0.6 m", "blur 1.2 m", "gap, noise 5 cm", "gap, noise 10 cm", "gap, 10% missed", "gap, 30% missed"]
    A = {e: np.concatenate([r for x, r in R if x == e]) for e in ("interrupted", "queue")}
    print(f"{'measurement':20}" + "".join(f"{e:>14}" for e in A), {e: len(v) for e, v in A.items()})
    for k, n in enumerate(names, 1):
        print(f"{n:20}" + "".join(f"{spearmanr(v[:, k], v[:, 0], nan_policy='omit')[0]:14.2f}" for v in A.values()))
