"""Step 7: free pressure on tracks not used to design it (two-way flow, semicircle entrance, Lyon festival = a real crowd outdoors).

Measured tracks are seen through a SIMULATED camera (their videos are not time-checked or not released): tilted 50 degrees, random heading,
real perspective, 1 cm position noise at each end of the 0.4 s step, 10% of heads missed at random. Only image coordinates reach the method.
RULES fixed before running, needed in ALL THREE crowds:
  H1 calibration is not needed: against the same formula on clean tracks in metres, ranking >= 0.8 and typical error <= 30%
  H2 it stands for crowd pressure: against Helbing's (R = 0.7 m, few-neighbour correction, people not at the edge), ranking >= 0.5
Comparison: density x variance (cancels scale, not tilt). Ranges: 90%, resampling blocks of 20 consecutive moments.
"""
import io, re, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
from free_pressure import ROOT, local
DATA = ROOT / "data"


def inner(p):
    from scipy.spatial import ConvexHull
    h = ConvexHull(p).equations; return (p @ h[:, :2].T + h[:, 2]).max(1) < -.35


def helb(p, v, R=.7):
    w = np.exp(-((p[:, None] - p[None]) ** 2).sum(-1) / R**2); r = w.sum(1) / (np.pi * R * R); w /= w.sum(1, keepdims=True); V = w @ v
    s = (w * ((v[None] - V[:, None]) ** 2).sum(-1)).sum(1) / np.maximum(1 - (w**2).sum(1), .05); i = inner(p)
    return np.median((r * s)[i]) if i.sum() > 4 else np.nan


def camera(p, rng_a, deg=50):
    """metres -> image pixels, camera 12 m away along its axis."""
    a = np.radians(deg); R = np.array([[np.cos(rng_a), -np.sin(rng_a)], [np.sin(rng_a), np.cos(rng_a)]]); x, y = (p @ R.T).T
    z = 12 - y * np.sin(a); return 1200 * np.c_[x / z, y * np.cos(a) / z]


def one(job):
    name, path, n, k = job
    raw = zipfile.ZipFile(path).read(n).decode("utf-8", "ignore"); m = re.search(r"framerate:?\s*([\d.]+)|recorded at (\d+)", raw[:1500], re.I)
    fps = float(m[1] or m[2]) if m else 25.; d = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    if not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", raw[:1500]): d[:, 2:] *= .01
    d[:, 1] = np.round(d[:, 1]); d = d[np.argsort(d[:, 1], kind="stable")]; h = int(round(.2 * fps)); F = np.unique(d[:, 1])
    at = lambda f: {int(r[0]): r[2:] for r in d[np.searchsorted(d[:, 1], f):np.searchsorted(d[:, 1], f, "right")]}
    rng, out = np.random.default_rng(k), []
    F = F[(F > F[0] + h) & (F < F[-1] - h)]
    for f in F[np.linspace(0, len(F) - 1, min(150, len(F))).astype(int)]:
        A, B = at(f - h), at(f + h); ids = [i for i in A if i in B]
        if len(ids) < 20: continue
        a, b = np.array([A[i] for i in ids]), np.array([B[i] for i in ids]); q, v = (a + b) / 2, (b - a) / (2 * h / fps)
        c = np.median(q, 0); near = np.abs(q - c).max(1) < 4; q, v, a, b = q[near], v[near], a[near] - c, b[near] - c   # an 8 m x 8 m view
        if len(q) < 20: continue
        t = rng.uniform(0, 2 * np.pi); see = rng.random(len(q)) > .1; o = lambda x: camera(x[see] + rng.normal(0, .01, (see.sum(), 2)), t); u, w = o(a), o(b)
        P, V = (u + w) / 2, (w - u) / (2 * h / fps)
        out.append((local(q, v, True)[0], helb(q, v), local(P, V, True)[0], local(P, V, False)[0], local(q, v, False)[0], len(q), local(q, v, True)[1]))
    return name, np.array(out).reshape(-1, 7)


if __name__ == "__main__":
    J = []
    for name, g, pat in (("two-way", "juelich_twoway/*raj*.zip", r"\.txt$"), ("semicircle", "juelich_semicircle/*raj*.zip", r"\.txt$"), ("Lyon festival", "lyon/*.zip", r"TopView_\d\w\.txt$")):
        z = next(DATA.glob(g)); J += [(name, z, n, len(J) + i) for i, n in enumerate(x for x in zipfile.ZipFile(z).namelist() if re.search(pat, x) and "__MACOSX" not in x)]
    print({n: sum(j[0] == n for j in J) for n in ("two-way", "semicircle", "Lyon festival")}, "track files")
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(one, J))
    ok1 = ok2 = True; rng = np.random.default_rng(0); S = {}
    for n in ("two-way", "semicircle", "Lyon festival"):
        v = np.concatenate([r for x, r in R if x == n]); v = v[np.isfinite(v).all(1)]; S[n] = v
        def sc(x): return spearmanr(x[:, 2], x[:, 0])[0], np.median(abs(x[:, 2] / x[:, 0] - 1)), spearmanr(x[:, 2], x[:, 1])[0]
        bl = np.array_split(np.arange(len(v)), max(2, len(v) // 20)); bs = np.array([sc(v[np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])]) for _ in range(400)])
        r1, e1, r2 = sc(v); lo, hi = np.percentile(bs, [5, 95], 0); ok1 &= r1 >= .8 and e1 <= .3; ok2 &= r2 >= .5
        print(f"{n:14} {len(v)} moments, median {np.median(v[:,5]):.0f} people, density {np.median(v[:,6]):.1f}/m2 | H1 ranking {r1:.2f} ({lo[0]:.2f}-{hi[0]:.2f}), error {e1:.0%} ({lo[1]:.0%}-{hi[1]:.0%}) | H2 ranking {r2:.2f} ({lo[2]:.2f}-{hi[2]:.2f}), ratio {np.median(v[:,2]/v[:,1]):.2f} | density x var vs its own metres: error {np.median(abs(v[:,3]/v[:,4]-1)):.0%}")
    print("H1", "PASS" if ok1 else "FAIL", "| H2", "PASS" if ok2 else "FAIL"); np.savez(ROOT / "results/free_pressure_fresh.npz", **S)
