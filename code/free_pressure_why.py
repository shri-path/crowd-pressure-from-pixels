"""Exploratory, after free_pressure.py failed its rule: is the gap caused by the pixels, or by which people count as 'local' in the reference?
A. pixels against the SAME formula on measured positions.  B. on measured positions only: free formula against Helbing's at several radii R,
with and without the correction for few neighbours (a person's own velocity is part of the local average, which shrinks the variance)."""
import io, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from free_pressure import REG, ROOT, local
from inspect_videos import pairs
RS = (.7, 1., 1.4, 2.)
def helb(p, v, R, fix):
    w = np.exp(-((p[:, None] - p[None]) ** 2).sum(-1) / R**2); r = w.sum(1) / (np.pi * R * R); w /= w.sum(1, keepdims=True); V = w @ v
    s = (w * ((v[None] - V[:, None]) ** 2).sum(-1)).sum(1)
    return np.median(r * s / (np.maximum(1 - (w**2).sum(1), .05) if fix else 1))
def one(a):
    p, reg = a; e = p[0][8:]
    d = np.loadtxt(io.StringIO(zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3)); d[:, 1] = np.round(d[:, 1])
    fps = 50 if e == "interrupted" else 25; h = int(.2 * fps); fr = np.unique(d[:, 1]).astype(int); fr = fr[(fr > h) & (fr < fr.max() - h)]
    out, t = [], cKDTree(reg)
    for f in fr[np.linspace(0, len(fr) - 1, 62 if e == "interrupted" else 18).astype(int)[1:-1]]:
        A, B = ({int(r[0]): r[2:] for r in d[d[:, 1] == g]} for g in (f - h, f + h)); ids = [i for i in A if i in B]
        if len(ids) < 12: continue
        q = np.array([(A[i] + B[i]) / 2 for i in ids]); v = np.array([(B[i] - A[i]) / (2 * h / fps) for i in ids]); m = t.query(q)[0] < .4; q, v = q[m], v[m]
        if len(q) >= 12: out.append([local(q, v, True)[0]] + [helb(q, v, R, x) for x in (False, True) for R in RS])
    return e, np.array(out).reshape(-1, 9)
if __name__ == "__main__":
    z = np.load(ROOT / "results/free_pressure.npz")
    print("A. pixels vs same formula on measured positions")
    for e in ("interrupted", "queue"):
        v = z[e]; print(f"   {e:12} ranking {spearmanr(v[:,1], v[:,7])[0]:.2f}, typical error {np.median(abs(v[:,1]/v[:,7]-1)):.0%}, ratio {np.median(v[:,1]/v[:,7]):.2f} | tilted: {spearmanr(v[:,3], v[:,7])[0]:.2f}, {np.median(abs(v[:,3]/v[:,7]-1)):.0%} | density x var (pixels vs metres) {spearmanr(v[:,2], v[:,8])[0]:.2f}, {np.median(abs(v[:,2]/v[:,8]-1)):.0%}, tilted {np.median(abs(v[:,4]/v[:,8]-1)):.0%} | tracked {np.median(v[:,9]/v[:,10]):.0%} of people")
    g = np.load(REG)
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(one, [(p, g[p[0][8:]]) for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]))
    print("B. measured positions: free formula vs Helbing"); D = {e: np.concatenate([r for x, r in R if x == e]) for e in ("interrupted", "queue")}
    for j in range(8):
        print(f"   R={RS[j%4]:.1f} m {'corrected' if j > 3 else 'as published'}: " + "; ".join(f"{e} ranking {spearmanr(v[:,0], v[:,j+1], nan_policy='omit')[0]:.2f} ratio {np.nanmedian(v[:,0]/v[:,j+1]):.2f} error {np.nanmedian(abs(v[:,0]/v[:,j+1]-1)):.0%}" for e, v in D.items()))
    print("   Helbing R=0.7 vs Helbing R=1.4 (as published): " + ", ".join(f"{e} {spearmanr(v[:,1], v[:,3])[0]:.2f}" for e, v in D.items()))
