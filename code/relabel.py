"""Recheck: the interrupted-crowd positions come from several cameras, the video from one. Which measured people are in view?

A spot on the floor counts as in view if caps were found there (within 40 cm) in any sampled frame of any video of that experiment.
Density labels are then recomputed from people in view only, for exactly the clips in measured.npz -> measured_inview.npz.
"""
import io, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import head_size as hs
from head_size_check import LIM
from clips import OUT, density_at
from inspect_videos import pairs


def look(p):
    hs.HSV = LIM["looser"]
    return hs.one(p, matched=True)


def labels(a):
    p, seen = a
    exp, run = p[0][8:], p[1]
    d = np.loadtxt(io.StringIO(zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3))
    pos = {int(f): d[d[:, 1] == f][:, 2:] for f in np.unique(d[:, 1])}
    t = cKDTree(seen); vis = {f: q[t.query(q)[0] < .4] for f, q in pos.items()}
    step, every = (2, 205) if exp == "interrupted" else (1, 82)
    out = []
    for start in range(0, int(d[:, 1].max()) + 400, every * step):
        fr = [start + step * (k + 8) for k in range(0, 25, 4)]
        old = [density_at(pos, f) for f in fr]
        if np.isfinite(old).all():
            out.append((f"{exp}/{run}", old, [density_at(vis, f) for f in fr], np.mean([len(vis[f]) / len(pos[f]) for f in fr])))
    return out


if __name__ == "__main__":
    J = [p for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
    with ProcessPoolExecutor(12) as ex:
        S = [r for r in ex.map(look, J) if r[2] is not None]
        reg = {}
        for e in ("interrupted", "queue"):
            a = np.concatenate([r[2] for r in S if r[0] == e]); reg[e] = a[a[:, 2] == 1][:, :2]
            near = cKDTree(reg[e]).query(a[:, :2])[0] < .4
            print(f"{e:12} measured people in view {near.mean():.0%}; caps found for those in view {a[near, 2].mean():.0%}; view covers x {reg[e][:,0].min():.1f} to {reg[e][:,0].max():.1f}, y {reg[e][:,1].min():.1f} to {reg[e][:,1].max():.1f} m; all people y {a[:,1].min():.1f} to {a[:,1].max():.1f} m")
        R = [x for r in ex.map(labels, [(p, reg[p[0][8:]]) for p in J]) for x in r]
    d = np.load(OUT / "measured.npz"); L = d["label"]
    # clips.py also needs the video to last long enough, so match row by row
    new, share, j = np.full(L.shape, np.nan), np.full(len(L), np.nan), 0
    for i in range(len(L)):
        while not (R[j][0] == d["video"][i] and np.allclose(R[j][1], L[i])): j += 1
        new[i], share[i] = R[j][2], R[j][3]; j += 1
    for e in ("interrupted", "queue"):
        m = d["place"] == e; g = m & np.isfinite(new).all(1)
        print(f"{e:12} {m.sum()} stretches, usable {g.sum()}, people in view {np.nanmedian(share[m]):.0%}; old median {np.median(L[m]):.2f} new {np.median(new[g]):.2f}; ranking old vs new {spearmanr(L[g].ravel(), new[g].ravel())[0]:.2f}; typical change {np.median(abs(new[g]/L[g]-1)):.0%}")
    ok = np.isfinite(new).all(1)
    np.savez(OUT / "measured_inview.npz", flow=d["flow"][ok], nums=d["nums"][ok], label=new[ok], place=d["place"][ok], video=d["video"][ok], old=L[ok])
