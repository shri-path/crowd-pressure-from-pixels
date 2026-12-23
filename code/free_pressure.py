"""Step 6: crowd pressure from pixels alone, with no calibration, no head size and no training.

Crowd pressure (Helbing 2007) = density x variance of velocity, in 1/s^2: the metres cancel. A camera seen locally is an affine map A:
  density -> density / |det A|,   Cov(v) -> A Cov(v) A^T,   so   density * sqrt(det Cov(v))   does not change at all.
  free pressure  F = 2 * density_px * sqrt(det Cov(v_px))      (equals Helbing's value when the spread is equal in all directions)
Density = people / area of their Delaunay triangles (areas scale exactly under A). Neighbourhood = neighbours of neighbours.
Heads are caps found by COLOUR and followed frame to frame for 0.4 s: a best case for detection, not a real detector.

TRUTH: Helbing's own form from measured tracks in metres: Gaussian weights, R = 0.7 m, people in the camera's view only. Frame value = median person.
RULE fixed before running: (1) ranking >= 0.5 in BOTH places, (2) typical error <= 30% in both with NO fitted constant,
  (3) simulated 50-degree camera tilt changes the typical value by <= 15%.
Compared with: spacing only, speed only (head sizes per second), and plain density x variance in pixels (cancels scale but not tilt).
"""
import io, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import av, numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.stats import spearmanr
import head_size as hs
from inspect_videos import DATA, ROOT, pairs

REG = ROOT / "results/view_region.npz"


def local(p, v, det):
    """median over people of density x velocity spread, own units; also median density."""
    try: T = Delaunay(p)
    except QhullError: return np.nan, np.nan
    s = p[T.simplices]; L = np.linalg.norm(s - np.roll(s, 1, 1), axis=2).max(1)
    keep = L < 3 * np.median(L); S = T.simplices[keep]; s = s[keep]
    a = np.abs(np.linalg.det(s[:, 1:] - s[:, :1])) / 2
    n = len(p); N = np.eye(n, dtype=bool); area, cnt = np.zeros(n), np.zeros(n)
    for t, x in zip(S, a):
        N[np.ix_(t, t)] = True; area[t] += x / 3; cnt[t] += 1
    # angle sum tells whether a person is surrounded by triangles; edge people have no full cell
    ang = np.zeros(n)
    for t in S:
        q = p[t]
        for i in range(3):
            u, w = q[(i + 1) % 3] - q[i], q[(i + 2) % 3] - q[i]
            ang[t[i]] += np.arctan2(abs(u[0] * w[1] - u[1] * w[0]), u @ w)
    full = ang > 2 * np.pi - 1e-3
    N2 = (N.astype(int) @ N.astype(int)) > 0; P, R = [], []
    for i in np.flatnonzero(full):
        j = np.flatnonzero(N2[i]); f = j[full[j]]
        if len(j) < 7: continue
        r = len(f) / area[f].sum(); C = np.cov(v[j].T)
        P.append(r * (2 * np.sqrt(max(np.linalg.det(C), 0)) if det else np.trace(C))); R.append(r)
    return (np.median(P), np.median(R)) if len(P) >= 5 else (np.nan, np.nan)


def helbing(p, v, R=.7):
    w = np.exp(-((p[:, None] - p[None]) ** 2).sum(-1) / R**2)
    r = w.sum(1) / (np.pi * R * R); w /= w.sum(1, keepdims=True); V = w @ v
    return np.median(r * (w * ((v[None] - V[:, None]) ** 2).sum(-1)).sum(1))


def tilt(p, v, w, h, deg=50):
    """The same points and velocities as seen by a camera tilted by deg from straight down."""
    a, d = np.radians(deg), 1.5 * max(w, h)
    def f(q):
        x, y = q[:, 0] - w / 2, q[:, 1] - h / 2
        z = d - y * np.sin(a)
        return np.c_[d * x / z, d * y * np.cos(a) / z]
    return f(p), (f(p + v * .01) - f(p - v * .01)) / .02


def one(a):
    p, reg = a
    exp, run = p[0][8:], p[1]; hs.HSV = hs.HSV
    d = np.loadtxt(io.StringIO(zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3))
    d[:, 1] = np.round(d[:, 1]); fps = 50 if exp == "interrupted" else 25; h = int(.2 * fps); st = fps // 25
    at = lambda f: {int(r[0]): r[2:] for r in d[d[:, 1] == f]}
    fr = np.unique(d[:, 1]).astype(int); fr = fr[(fr > h) & (fr < fr.max() - h)]
    fr = fr[np.linspace(0, len(fr) - 1, 62 if exp == "interrupted" else 18).astype(int)[1:-1]]
    c = av.open(str(DATA / p[0] / "videos" / f"{run}.mp4")); s = c.streams.video[0]; s.thread_type = "AUTO"; s.codec_context.thread_count = 1
    rate, t0, tree, out = float(s.average_rate), s.start_time or 0, cKDTree(reg), []
    for f in fr:
        A, B = at(f - h), at(f + h); ids = [i for i in A if i in B]
        if len(ids) < 8: continue
        q = np.array([(A[i] + B[i]) / 2 for i in ids]); v = np.array([(B[i] - A[i]) / (2 * h / fps) for i in ids])
        m = tree.query(q)[0] < .4; q, v = q[m], v[m]
        if len(q) < 12: continue
        c.seek(int(t0 + (f - h) / rate / s.time_base), stream=s); K = []
        for x in c.decode(s):
            n = round(float((x.pts - t0) * s.time_base) * rate)
            if n >= f - h and (n - f + h) % st == 0: K.append(hs.caps(x.to_ndarray(format="bgr24"), exp)[:, :3])
            if n >= f + h: break
        if len(K) != 2 * h // st + 1 or min(map(len, K)) < 12: continue
        i0 = np.arange(len(K[0])); cur = i0.copy(); ok = np.ones(len(i0), bool)
        for u, w in zip(K[:-1], K[1:]):          # nearest cap in the next frame, both ways, less than half a cap away
            dd, j = cKDTree(w[:, :2]).query(u[cur, :2]); _, b = cKDTree(u[:, :2]).query(w[j, :2])
            ok &= (dd < .5 * u[cur, 2]) & (b == cur); cur = j
        a0, a1 = K[0][i0[ok]], K[-1][cur[ok]]
        if ok.sum() < 12: continue
        P, V, z = (a0[:, :2] + a1[:, :2]) / 2, (a1[:, :2] - a0[:, :2]) / (2 * h / fps), np.median(a0[:, 2])
        F, r = local(P, V, True); G, _ = local(P, V, False); tp, tv = tilt(P, V, s.width, s.height)
        out.append((helbing(q, v), F, G, local(tp, tv, True)[0], local(tp, tv, False)[0], r * z * z, np.median(np.linalg.norm(V, axis=1)) / z,
                    local(q, v, True)[0], local(q, v, False)[0], len(P), len(q)))
    return exp, run, np.array(out).reshape(-1, 11)


def main():
    J = [p for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
    J.sort(key=lambda p: p[0])
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        if not REG.exists():
            from relabel import look
            S = [r for r in ex.map(look, J) if r[2] is not None]
            np.savez(REG, **{e: (lambda a: a[a[:, 2] == 1][:, :2])(np.concatenate([r[2] for r in S if r[0] == e])) for e in ("interrupted", "queue")})
        g = np.load(REG); R = list(ex.map(one, [(p, g[p[0][8:]]) for p in J]))
    D = {e: np.concatenate([r for x, _, r in R if x == e]) for e in ("interrupted", "queue")}
    D = {e: v[np.isfinite(v).all(1)] for e, v in D.items()}
    np.savez(ROOT / "results/free_pressure.npz", **D, **{f"runs_{e}": np.array([f"{n}:{len(r)}" for x, n, r in R if x == e]) for e in D})
    print("frames", {e: len(v) for e, v in D.items()}, " true pressure (1/s2), 5-95%:", {e: np.round(np.percentile(v[:, 0], [5, 50, 95]), 3).tolist() for e, v in D.items()})
    print(f"{'measurement':44}{'ranking':>18}{'typical error':>18}{'typical ratio to truth':>24}\n{'':44}" + "  interr.  queue " * 2 + "      interr.  queue")
    for k, n, e in ((1, "FREE PRESSURE, pixels only", 1), (2, "density x variance, pixels", 1), (3, "FREE PRESSURE, view tilted 50 deg", 1), (4, "density x variance, view tilted 50 deg", 1),
                    (5, "spacing only", 0), (6, "speed only (heads per second)", 0), (7, "ceiling: free formula on true positions", 1), (8, "ceiling: density x var on true positions", 1)):
        V = list(D.values())
        print(f"{n:44}" + "".join(f"{spearmanr(v[:, k], v[:, 0])[0]:8.2f}" for v in V) + ("  " + "".join(f"{np.median(abs(v[:, k] / v[:, 0] - 1)):9.0%}" for v in V) + "       " + "".join(f"{np.median(v[:, k] / v[:, 0]):9.2f}" for v in V) if e else ""))
    for a, b, n in ((1, 3, "free pressure"), (2, 4, "density x variance")):
        print(f"change caused by 50-degree tilt, {n}: " + ", ".join(f"{e} {np.median(abs(v[:, b] / v[:, a] - 1)):.0%}" for e, v in D.items()))


if __name__ == "__main__":
    # self-check: invariance to any affine map, and the right value for a random isotropic crowd
    r = np.random.default_rng(0); p = r.uniform(0, 10, (400, 2)); v = r.normal(0, .2, (400, 2)); A = np.array([[30, 8], [-5, 12.]])
    x, y = local(p, v, True)[0], local(p @ A.T, v @ A.T, True)[0]
    print(f"self-check: metres {x:.3f}, after affine map {y:.3f}, expected about {4 * 2 * .04:.3f}, Helbing {helbing(p, v):.3f}")
    assert abs(y / x - 1) < .12
    main()
