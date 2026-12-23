"""Step 8: free pressure when head positions are uncertain.

Position error adds a false velocity spread N to the true one: observed Cov(v) = C + N. Every frame of the track is used:
  velocity = slope of a straight line fitted over a window W,
  N        = estimated from the same track, in pixels, and removed from the spread before the determinant is taken.
Two estimates of N:  res = scatter about the fitted line;  d3 = third differences between frames (blind to smooth motion).
Under a local camera map A, N becomes A N A^T, exactly like C, so the corrected value is still unchanged by zoom and tilt.
Eigenvalues of C^-1 N above 1 (all spread explained by noise) are set to 1, i.e. the reading becomes 0.

DESIGN FIXED BEFORE RUNNING
 tune : queue and interrupted crowds only. Among W = 0.4, 0.8, 1.2 s and none / res / d3 choose the smallest worst-case typical error at 2 cm
        over the two crowds and two kinds of noise (independent per frame; persistent, correlation time 0.2 s).
 test : one run on two-way, semicircle and Lyon with that choice.
   N1 typical error <= 30% at 2 cm independent noise in ALL THREE;  N2 the same with persistent noise;
   N3 no harm: typical error <= 30% with no noise in all three.
Reference: the original formula (0.4 s) on clean tracks in metres. Camera as before: simulated, 50 degrees, 10% of heads missed.
Usage: noise_fix.py tune | test W METHOD
"""
import io, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import Delaunay, QhullError
from scipy.stats import spearmanr
from free_pressure import DATA, ROOT, local
from free_pressure_fresh import camera
WS, MS = (.4, .8, 1.2), ("none", "res", "d3")


def corrected(X, dt, methods=MS):
    """X: people x frames x 2, any unit. Returns {method: free pressure}."""
    nan = {m: np.nan for m in methods}; k = X.shape[1]; t = (np.arange(k) - (k - 1) / 2) * dt; Stt = (t**2).sum(); p = X.mean(1)
    if len(p) < 12: return nan
    v = np.einsum("nki,k->ni", X, t) / Stt; e = X - p[:, None] - v[:, None] * t[None, :, None]; d = np.diff(X, 3, axis=1)
    N = {"none": np.zeros((len(p), 2, 2)), "res": np.einsum("nki,nkj->nij", e, e) / (k - 2) / Stt, "d3": np.einsum("nki,nkj->nij", d, d) / (20 * d.shape[1]) / Stt}
    try: S = Delaunay(p).simplices
    except QhullError: return nan
    s = p[S]; L = np.linalg.norm(s - np.roll(s, 1, 1), axis=2).max(1); q = L < 3 * np.median(L); S, s = S[q], s[q]
    a = np.abs(np.linalg.det(s[:, 1:] - s[:, :1])) / 2; n = len(p); G = np.eye(n, dtype=bool); area = np.zeros(n); ang = np.zeros(n)
    for i in range(3):
        j, l = S[:, (i + 1) % 3], S[:, (i + 2) % 3]; G[S[:, i], j] = G[S[:, i], l] = True; u, w = p[j] - p[S[:, i]], p[l] - p[S[:, i]]
        np.add.at(area, S[:, i], a / 3); np.add.at(ang, S[:, i], np.arctan2(abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), (u * w).sum(1)))
    full = ang > 2 * np.pi - 1e-3; G2 = (G.astype(int) @ G.astype(int)) > 0; out = {m: [] for m in methods}
    for i in np.flatnonzero(full):
        j = np.flatnonzero(G2[i]); f = j[full[j]]
        if len(j) < 7: continue
        r = len(f) / area[f].sum(); C = np.cov(v[j].T); D = np.linalg.det(C)
        for m in methods:
            lam = np.linalg.eigvals(np.linalg.solve(C, N[m][j].mean(0))).real if D > 0 else np.ones(2)
            out[m].append(2 * r * np.sqrt(max(D, 0) * np.prod(1 - np.clip(lam, 0, 1))))
    return {m: np.median(x) if len(x) >= 5 else np.nan for m, x in out.items()}


def noise(kind, shape, dt, rng):
    e = rng.normal(0, 1, shape)
    if kind == "persistent":
        r = np.exp(-dt / .2)
        for k in range(1, shape[1]): e[:, k] = r * e[:, k - 1] + np.sqrt(1 - r * r) * e[:, k]
    return e


def one(job):
    name, path, n, seed, ws, ms, levels, M = job
    raw = zipfile.ZipFile(path).read(n).decode("utf-8", "ignore"); m = re.search(r"framerate:?\s*([\d.]+)|recorded at (\d+)", raw[:1500], re.I)
    fps = float(m[1] or m[2]) if m else (50. if name == "interrupted" else 25.)
    d = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    if name not in ("queue", "interrupted") and (not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", raw[:1500])): d[:, 2:] *= .01
    F = np.round(d[:, 1]).astype(int); F -= F.min(); ids, I = np.unique(d[:, 0], return_inverse=True); T = np.full((len(ids), F.max() + 1, 2), np.nan, np.float32); T[I, F] = d[:, 2:]
    H = int(round(max(WS) / 2 * fps)); h0 = int(round(.2 * fps)); cand = np.arange(H, T.shape[1] - H); cand = cand[np.isfinite(T[:, cand, 0]).sum(0) >= 20]; rng, out = np.random.default_rng(seed), []
    for f in cand[np.linspace(0, len(cand) - 1, min(M, len(cand))).astype(int)] if len(cand) else []:
        X = T[:, f - H:f + H + 1].astype(float); X = X[np.isfinite(X[:, [H - h0, H, H + h0], 0]).all(1)]
        if len(X) < 20: continue
        X = X - np.median(X[:, H], 0); X = X[np.abs(X[:, H]).max(1) < 4]
        if len(X) < 20: continue
        A, B = X[:, H - h0], X[:, H + h0]; row = [local((A + B) / 2, (B - A) / (2 * h0 / fps), True)[0], np.median(np.linalg.norm(B - A, axis=1)) / (2 * h0 / fps)]
        th = rng.uniform(0, 2 * np.pi); see = X[rng.random(len(X)) > .1]; E = {k: noise(k, see.shape, 1 / fps, rng) for k in ("independent", "persistent")}
        for s, kind in levels:
            Y = see + s * E[kind]; Y = camera(Y.reshape(-1, 2), th).reshape(Y.shape); a, b = Y[:, H - h0], Y[:, H + h0]
            row.append(local((a + b) / 2, (b - a) / (2 * h0 / fps), True)[0])
            for W in ws:
                h = int(round(W / 2 * fps)); y = Y[:, H - h:H + h + 1]; y = y[np.isfinite(y).all((1, 2))]; r = corrected(y, 1 / fps, ms); row += [r[k] for k in ms]
        out.append(row)
    return name, np.array(out).reshape(-1, 2 + len(levels) * (1 + len(ws) * len(ms)))


def jobs(sets, *a):
    J = []
    for name, g, pat in sets:
        z = next(p for p in DATA.glob(g)); J += [(name, z, n, len(J) + i, *a) for i, n in enumerate(x for x in zipfile.ZipFile(z).namelist() if re.search(pat, x) and "__MACOSX" not in x)]
    return J


if __name__ == "__main__":
    r = np.random.default_rng(0); p = r.uniform(0, 8, (300, 2)); v = r.normal(0, .1, (300, 2)); t = (np.arange(11) - 5) * .04   # self-check
    X = p[:, None] + v[:, None] * t[None, :, None]; Y = X + r.normal(0, .01, X.shape); A = np.array([[30, 8], [-5, 12.]])
    c, y, z = corrected(X, .04)["none"], corrected(Y, .04), corrected(Y @ A.T, .04); print("self-check: clean", round(c, 3), "| 1 cm noise", {k: round(x, 3) for k, x in y.items()}, "| after camera map", {k: round(x, 3) for k, x in z.items()})
    assert abs(y["res"] / c - 1) < .15 and abs(z["res"] / y["res"] - 1) < .15
    tune = sys.argv[1] == "tune"; ws, ms = (WS, MS) if tune else ((float(sys.argv[2]),), (sys.argv[3],))
    lev = [(0, "independent"), (.02, "independent"), (.02, "persistent")] if tune else [(0, "independent"), (.01, "independent"), (.02, "independent"), (.01, "persistent"), (.02, "persistent")]
    sets = (("queue", "juelich_queue/*raj*.zip", r"\.txt$"), ("interrupted", "juelich_interrupted/*raj*.zip", r"\.txt$")) if tune else (("two-way", "juelich_twoway/*raj*.zip", r"\.txt$"), ("semicircle", "juelich_semicircle/*raj*.zip", r"\.txt$"), ("Lyon festival", "lyon/*.zip", r"TopView_\d\w\.txt$"))
    J = jobs(sets, ws, ms, lev, 25 if tune else 150)
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(one, J))
    D = {n: np.concatenate([x for m, x in R if m == n]) for n, *_ in sets}; names = ["original 0.4 s"] + [f"W {w} {m}" for w in ws for m in ms]; k = len(names)
    print({n: f"{len(v)} moments, speed {np.nanmedian(v[:, 1]):.2f} m/s" for n, v in D.items()}); err = lambda v, c: np.nanmedian(abs(v[:, c] / v[:, 0] - 1))
    print(f"{'typical error (ranking)':18}" + "".join(f"{f'{100*s:.0f} cm {q[:5]}.':^{15 * len(D)}}" for s, q in lev) + "\n" + " " * 18 + "".join(f"{n[:13]:>15}" for _ in lev for n in D)); W = {}
    for i, n in enumerate(names):
        L = [(l, e, 2 + l * k + i) for l in range(len(lev)) for e in D]; W[n] = max(err(D[e], c) for l, e, c in L if lev[l][0] == .02)
        print(f"{n:18}" + "".join(f"{f'{err(D[e], c):.0%} ({spearmanr(D[e][:, c], D[e][:, 0], nan_policy=chr(111)+chr(109)+chr(105)+chr(116))[0]:.2f})':>15}" for l, e, c in L) + f"   worst at 2 cm {W[n]:.0%}   no reading {max(np.isnan(D[e][:, c]).mean() for l, e, c in L):.0%}")
    if tune: print("chosen:", min(W, key=W.get))
    else:
        np.savez(ROOT / "results/noise_fix.npz", **D)
        for c, l in (("N1 independent 2 cm", 2), ("N2 persistent 2 cm", 4), ("N3 no noise", 0)): x = [err(v, 2 + l * k + 1) for v in D.values()]; print(c, "PASS" if max(x) <= .3 else "FAIL", [f"{q:.0%}" for q in x])
