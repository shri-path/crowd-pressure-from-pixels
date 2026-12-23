"""Exploratory, after the street-camera test failed. (a) Which detector setting finds heads in angled video? One frame per video, so indicative only.
(b) How complete must detection be? Hand-labelled heads are removed at random and the zone reading is compared with that from all labels."""
import sys
import av, cv2, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from detector_test import fit
from street_test import DT, OUT, SRC, V, values
def labels(v):
    L = np.loadtxt(SRC / f"labels/HT21Labels/train/HT21-{v}/gt/gt.txt", delimiter=","); L = L[L[:, 7] <= 2]
    return {int(f): np.c_[(q[:, 2] + q[:, 4] / 2) / 2, (q[:, 3] + q[:, 5] / 2) / 2, q[:, 4] / 2, q[:, 1]] for f in np.unique(L[:, 0]) for q in [L[L[:, 0] == f]]}
def big(f, k):
    """detector on an enlarged picture, results in original pixels"""
    def g(im): b = f(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)); b[:, :4] /= k; return b
    return g
if sys.argv[1] == "detect":
    import heads
    K = {"rpee 1280": heads.rpee_fast(None, 1280, threads=4), "rpee 1280, conf 0.1": heads.rpee_fast(None, 1280, .1, threads=4), "rpee 1920": heads.rpee_fast(None, 1920, threads=4), "rpee 2560": heads.rpee_fast(None, 2560, threads=4),
         "distant": heads.distant(threads=6), "distant, enlarged 2x": big(heads.distant(threads=6), 2), "distant, enlarged 3x": big(heads.distant(threads=6), 3)}
    if len(sys.argv) > 2: K = {k: f for k, f in K.items() if k.startswith(sys.argv[2])}
    I = {}
    for v in V:
        for n, x in enumerate(av.open(str(SRC / f"HT21-{v}-raw.mp4")).decode(video=0)):
            if n == 200: I[v] = (x.to_ndarray(format="bgr24"), labels(v)[201]); break
    for k, f in K.items():
        o = []
        for v, (im, t) in I.items():
            b = f(im); d, i = cKDTree(b[:, :2]).query(t[:, :2]) if len(b) else (np.full(len(t), 1e9), None); e = cKDTree(t[:, :2]).query(b[:, :2])[0] if len(b) else np.zeros(0)
            o.append(f"{len(set(i[d < .5 * t[:, 2]])) / len(t) if len(b) else 0:.0%} (extra {(e > .5 * np.median(t[:, 2])).mean() if len(b) else 0:.0%})")
        print(f"{k:22}", " | ".join(o), flush=True)
else:
    rng = np.random.default_rng(0); D = []
    for v in V:
        L = labels(v)
        for g in sorted(OUT.glob(f"1280__{v}__*.npz")):
            fr = np.load(g)["frames"] + 1; m = L[int(fr[3])]; R = np.full((len(m), 7, 2), np.nan)
            for f, n in enumerate(fr):
                p = {int(q[3]): q[:2] for q in L[int(n)]}
                for a, q in enumerate(m[:, 3]): R[a, f] = p.get(int(q), (np.nan, np.nan))
            D.append((v, R))
    for keep in (.95, .9, .8, .6, .4, .2):
        Z = []
        for v, R in D:
            k = rng.random(len(R)) < keep; o = []
            for X in (R[k], R): p, w, _ = fit(X, DT); o.append((p, values(p, w)))
            for x in range(3):
                for y in range(2):
                    q = [a[(p[:, 0] // 320 == x) & (p[:, 1] // 270 == y) & np.isfinite(a)] for p, a in o]
                    if min(map(len, q)) >= 8: Z.append([np.median(a) for a in q])
        Z = np.array(Z); print(f"heads kept {keep:.0%}: {len(Z)} zones, ranking {spearmanr(*Z.T)[0]:.2f}, typical error {np.median(abs(Z[:, 0] / Z[:, 1] - 1)):.0%}, ratio {np.median(Z[:, 0] / Z[:, 1]):.2f}", flush=True)
