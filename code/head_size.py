"""Step 5: is head size a steady ruler? Caps are found by COLOUR (only possible in these experiments, not a real detector).

1. Find caps, size = diameter of a circle with the cap's area (pixels).
2. Match caps to measured positions (metres) with one smooth map per video; its local scale turns pixels into metres.
Rule fixed before running: density goes with size squared, so for 30% density error the size may be off by about 15%.
   PASS needs (a) the two places' typical cap size to agree within 15% and (b) frame-to-frame typical spread within 15%.
3. End to end: density = K * median(size/gap)^2, K taken from the OTHER place; also ranking. gap = nearest cap, pixels.
"""
import io, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import av, cv2, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import density_at
from inspect_videos import DATA, ROOT, pairs

HSV = {"queue": ((3, 150, 130), (16, 255, 255)), "interrupted": ((28, 90, 80), (48, 255, 255))}


def caps(im, exp):
    m = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), *map(np.array, HSV[exp]))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        A, h = cv2.contourArea(c), cv2.contourArea(cv2.convexHull(c))
        if A < 40:
            continue
        (x, y), (w, l), _ = cv2.minAreaRect(c)
        out.append((x, y, np.sqrt(4 * A / np.pi), A / max(h, 1), max(w, l) / max(min(w, l), 1)))
    o = np.array(out).reshape(-1, 5)
    if len(o) > 5:
        o = o[o[:, 2] > .5 * np.median(o[:, 2])]
    return o


def basis(p, deg):
    x, y = p[:, 0], p[:, 1]
    c = [np.ones_like(x), x, y]
    if deg > 1: c += [x * x, x * y, y * y]
    if deg > 2: c += [x**3, x * x * y, x * y * y, y**3]
    return np.stack(c, 1)


def register(P, C):
    """P, C: lists (per frame) of positions in metres and caps in pixels -> map metres to pixels."""
    mu = np.concatenate(P).mean(0); sd = 3.
    Q = [(p - mu) / sd for p in P]
    diag = np.ptp(np.concatenate(C), 0).max()
    best = (0, None)
    for flip in (1, -1):
        for ang in np.arange(0, 360, 90):
            a = np.radians(ang); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1, flip])
            for s in diag * np.geomspace(.08, .9, 28):
                D = np.concatenate([(c[:, None] - (q @ R.T * s)[None]).reshape(-1, 2) for q, c in zip(Q[::3], C[::3])])
                b = max(s * .05, 6); k = np.round(D / b).astype(int)
                u, n = np.unique(k, axis=0, return_counts=True); j = n.argmax()
                t = u[j] * b
                # matched share, both ways, so tiny scales cannot win by piling up
                f = np.mean([min((cKDTree(c).query(q @ R.T * s + t)[0] < b * 1.5).mean(), (cKDTree(q @ R.T * s + t).query(c)[0] < b * 1.5).mean()) for q, c in zip(Q[::3], C[::3])])
                if f > best[0]: best = (f, (R, s, t))
    if best[1] is None: return None
    R, s, t = best[1]
    f = lambda q: q @ R.T * s + t
    for deg, tol in ((1, .12), (1, .10), (2, .10), (2, .08), (3, .07), (3, .05), (3, .05), (3, .05)):
        X, Y = [], []
        for q, c in zip(Q, C):
            z = f(q); d, i = cKDTree(c).query(z); _, back = cKDTree(z).query(c)
            ok = (d < tol * s) & (back[i] == np.arange(len(z)))
            X.append(q[ok]); Y.append(c[i[ok]])
        X, Y = np.concatenate(X), np.concatenate(Y)
        if len(X) < 40: return None
        W = np.linalg.lstsq(basis(X, deg), Y, rcond=None)[0]
        f = lambda q, W=W, deg=deg: basis(q, deg) @ W
    return (lambda p: f((p - mu) / sd)), s / sd


def one(p, matched=False):
    exp, run = p[0][8:], p[1]
    a = np.loadtxt(io.StringIO(zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3))
    a[:, 1] = np.round(a[:, 1])
    cnt = {int(f): 0 for f in np.unique(a[:, 1])}
    fr = np.array(sorted(cnt)); fr = fr[np.linspace(0, len(fr) - 1, 42).astype(int)[1:-1] if exp == "interrupted" else np.linspace(0, len(fr) - 1, 14).astype(int)[1:-1]]
    c = av.open(str(DATA / p[0] / "videos" / f"{run}.mp4")); s = c.streams.video[0]; s.thread_type = "AUTO"; s.codec_context.thread_count = 2
    rate, t0, P, C, F = float(s.average_rate), s.start_time or 0, [], [], []
    for f in fr:
        c.seek(int(t0 + f / rate / s.time_base), stream=s)
        for x in c.decode(s):
            if round(float((x.pts - t0) * s.time_base) * rate) >= f: break
        k = caps(x.to_ndarray(format="bgr24"), exp); q = a[a[:, 1] == f][:, 2:]
        if len(k) > 7 and len(q) > 7: P.append(q); C.append(k); F.append(f)
    if len(P) < 4: return exp, run, None, None
    reg = register(P, [k[:, :2] for k in C])
    if reg is None: return exp, run, None, None
    f, s0 = reg; heads, frames, seen = [], [], []
    for q, k, fn in zip(P, C, F):
        z = f(q); d, i = cKDTree(k[:, :2]).query(z); _, back = cKDTree(z).query(k[:, :2])
        e = .01; J = np.stack([(f(q + [e, 0]) - f(q - [e, 0])) / (2 * e), (f(q + [0, e]) - f(q - [0, e])) / (2 * e)], 2)
        sc = np.sqrt(np.abs(np.linalg.det(J)))
        ok = (d < .15 * sc) & (back[i] == np.arange(len(q)))
        if ok.sum() < 8: continue
        seen.append(np.c_[q, ok])
        good = ok & (k[i, 3] > .85) & (k[i, 4] < 1.8)          # whole, single caps
        size = k[i, 2] / sc
        # density label only from people whose cap is in the picture; the reading uses caps alone
        in_view = q[ok]
        g = cKDTree(k[:, :2]).query(k[:, :2], k=2)[0][:, 1]
        near = cKDTree(k[:, :2]).query(k[:, :2], k=min(6, len(k)))[1]
        ratio = np.median(np.median(k[near, 2], 1) / g)
        heads += [(fn, *q[j], size[j], k[i[j], 2]) for j in np.flatnonzero(good)]
        frames.append((fn, density_at({0: in_view}, 0), ratio, np.median(size[good]) if good.sum() > 4 else np.nan, ok.mean(), np.median(d[ok] / sc[ok]), len(k), len(q),
                       np.median(cKDTree(in_view).query(in_view, k=2)[0][:, 1])))
    if matched: return exp, run, np.concatenate(seen)  # every position looked at: x, y, was its cap found
    return exp, run, np.array(heads), np.array(frames)


if __name__ == "__main__":
    jobs = [p for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
    jobs.sort(key=lambda p: p[0])
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, jobs))
    H, Fm = {}, {}
    print("video              found   offset  cap size (cm)")
    for e, r, h, f in R:
        if h is None or len(h) == 0: print(f"{e[:5]} {r:14} NOT MATCHED"); continue
        m, o = f[:, 4].mean(), np.median(f[:, 5])
        keep = m > .7 and o < .08
        print(f"{e[:5]} {r:14} {m:5.0%} {o*100:5.1f} cm {np.median(h[:,3])*100:6.1f}  {'' if keep else 'LEFT OUT (poor match)'}")
        if keep: H.setdefault(e, []).append(h); Fm.setdefault(e, []).append(f)
    H = {e: np.concatenate(v) for e, v in H.items()}; Fm = {e: np.concatenate(v) for e, v in Fm.items()}
    np.savez(ROOT / "results/head_size.npz", **{"heads_" + e: v for e, v in H.items()}, **{"frames_" + e: v for e, v in Fm.items()})
    print("\nRULER")
    for e in H:
        s, f = H[e][:, 3], Fm[e][:, 3]; md = np.median(s)
        print(f"{e:12} {len(s)} caps, typical {md*100:.1f} cm; person-to-person spread {np.median(abs(s/md-1)):.0%} (typical), frame-to-frame {np.nanmedian(abs(f/np.nanmedian(f)-1)):.0%} typical, {np.nanpercentile(abs(f/np.nanmedian(f)-1),90):.0%} worst tenth; size vs density ranking {spearmanr(f, Fm[e][:,1], nan_policy='omit')[0]:.2f}")
    if len(H) == 2:
        a, b = (np.median(H[e][:, 3]) for e in H); print(f"difference between places: {abs(a-b)/min(a,b):.0%}")
        print("\nEND TO END, colour-found caps (K from the other place)")
        for e, o in ((x, y) for x in H for y in H if x != y):
            f, g = (v[np.isfinite(v[:, 1])] for v in (Fm[e], Fm[o]))
            K = np.median(g[:, 1] / g[:, 2] ** 2); own = np.median(f[:, 1] / f[:, 2] ** 2)
            err = lambda p: np.median(abs(p / f[:, 1] - 1))
            print(f"{e:12} {len(f)} frames, true density {np.percentile(f[:,1],5):.1f}-{np.percentile(f[:,1],95):.1f}; ranking {spearmanr(f[:,2], f[:,1])[0]:.2f}; density error {err(K*f[:,2]**2):.0%} (own K {err(own*f[:,2]**2):.0%}, always guess other place's usual {err(np.full(len(f), np.median(g[:,1]))):.0%}); true-gap ranking {-spearmanr(f[:,8], f[:,1])[0]:.2f}")
