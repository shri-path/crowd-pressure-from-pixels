"""Step 9b: free pressure from a real head detector (RPEE-Heads YOLOv11x) on videos it was not trained on.

RULES FIXED BEFORE ANY DETECTION WAS SCORED. Two-way flow is the main test (no training overlap found); queue and interrupted are supporting.
  D1 at least 80% of measured heads in view are found (median clip, middle frame)
  D2 corrected free pressure in pixels against the same formula on measured positions in metres, same 0.8 s window: ranking >= 0.8, typical error <= 30%
  D3 the same reading against Helbing's crowd pressure from measured positions: ranking >= 0.5
  D4 kind of position error: true error of the fitted velocity / error predicted from scatter about the line. About 1 = independent, handled by the
     correction. Called persistent if the ratio (variance) is above 2.
Method (nothing fitted to these data): detections are linked from the middle frame outwards with a constant-velocity guess, gate 0.8 head widths, mutual nearest.
People followed in at least 60% of frames give a velocity; every head in the middle frame counts for density. Confidence 0.25, picture size 1280: defaults.
Measured positions are used only to line up time and place, to mark the area of interest, and as the truth. They come from the same videos (tracked caps).
"""
import io, re, sys, zipfile
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.stats import spearmanr
from free_pressure_fresh import helb
from head_size import register
from inspect_videos import ROOT, pairs
from noise_fix import corrected


def core(p, v, N):
    """Free pressure (plain, corrected). People without a velocity (nan) count for density only."""
    try: S = Delaunay(p).simplices
    except (QhullError, ValueError): return np.nan, np.nan
    s = p[S]; L = np.linalg.norm(s - np.roll(s, 1, 1), axis=2).max(1); q = L < 3 * np.median(L); S, s = S[q], s[q]
    a = np.abs(np.linalg.det(s[:, 1:] - s[:, :1])) / 2; n = len(p); G = np.eye(n, dtype=bool); area = np.zeros(n); ang = np.zeros(n)
    for i in range(3):
        j, l = S[:, (i + 1) % 3], S[:, (i + 2) % 3]; G[S[:, i], j] = G[S[:, i], l] = True; u, w = p[j] - p[S[:, i]], p[l] - p[S[:, i]]
        np.add.at(area, S[:, i], a / 3); np.add.at(ang, S[:, i], np.arctan2(abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), (u * w).sum(1)))
    full = ang > 2 * np.pi - 1e-3; G2 = (G.astype(int) @ G.astype(int)) > 0; ok = np.isfinite(v[:, 0]); A, B = [], []
    for i in np.flatnonzero(full):
        j = np.flatnonzero(G2[i]); f = j[full[j]]; g = j[ok[j]]
        if len(g) < 7: continue
        r = len(f) / area[f].sum(); C = np.cov(v[g].T); D = max(np.linalg.det(C), 0)
        lam = np.linalg.eigvals(np.linalg.solve(C, N[g].mean(0))).real if D > 0 else np.ones(2)
        A.append(2 * r * np.sqrt(D)); B.append(2 * r * np.sqrt(D * np.prod(1 - np.clip(lam, 0, 1))))
    return (np.median(A), np.median(B)) if len(A) >= 5 else (np.nan, np.nan)


def link(B):
    """B: detections per frame. Returns people x frames x 2 (nan where not found), rows = heads of the middle frame."""
    m = len(B) // 2; n = len(B[m]); X = np.full((n, len(B), 2), np.nan); X[:, m] = B[m][:, :2]; w = np.sqrt(B[m][:, 2] * B[m][:, 3])
    for d in (1, -1):
        for f in range(m + d, len(B) if d > 0 else -1, d):
            c = B[f][:, :2]
            if not len(c): continue
            g = X[:, m].copy()
            for i in range(n):                                             # guess from what has been followed so far
                k = np.flatnonzero(np.isfinite(X[i, :, 0]))
                g[i] = X[i, k[0]] if len(k) == 1 else X[i, k].mean(0) + np.polyfit(k - k.mean(), X[i, k], 1)[0] * (f - k.mean()) if abs(f - k).min() <= 3 else np.nan
            e = np.isfinite(g[:, 0]); r = np.flatnonzero(e); dd, j = cKDTree(c).query(g[e]); _, b = cKDTree(g[e]).query(c)
            ok = (dd < .8 * w[e]) & (b[j] == np.arange(len(r))); X[r[ok], f] = c[j[ok]]
    return X


def fit(X, dt):
    """Line through each person's positions: centre, velocity, covariance of velocity from the scatter."""
    n, k, _ = X.shape; t = (np.arange(k) - k // 2) * dt; p, v, N = X[:, k // 2].copy(), np.full((n, 2), np.nan), np.zeros((n, 2, 2))
    for i in range(n):
        q = np.isfinite(X[i, :, 0])
        if q.sum() < max(4, .6 * k): continue
        s, y = t[q] - t[q].mean(), X[i, q]; S = (s**2).sum(); v[i] = s @ y / S; p[i] = y.mean(0) - v[i] * t[q].mean(); e = y - y.mean(0) - np.outer(s, v[i]); N[i] = e.T @ e / (q.sum() - 2) / S
    return p, v, N


def tracks(p):
    raw = zipfile.ZipFile(p[4]).read(p[5]).decode("utf-8", "ignore"); d = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3)); d[:, 1] = np.round(d[:, 1])
    if "twoway" in p[0]: d[:, 2:] *= .01
    F = d[:, 1].astype(int); u, I = np.unique(d[:, 0], return_inverse=True); T = np.full((len(u), F.max() + 2, 2), np.nan); T[I, F] = d[:, 2:]; return T


def at(T, f):
    """positions at a time given in position frames; between frames by straight line"""
    i = int(np.floor(f)); w = f - i
    if i < 0 or i + (w > 1e-9) >= T.shape[1]: return np.full((len(T), 2), np.nan)
    return T[:, i] if w <= 1e-9 else (1 - w) * T[:, i] + w * T[:, i + 1]
def fin(x): return x[np.isfinite(x[:, 0])]
def share(f, q, c, tol=.25):
    """matched share both ways, tolerance in metres"""
    if len(q) < 8 or len(c) < 8: return np.nan
    z = f(q); s = np.sqrt(abs(np.linalg.det(np.stack([(f(q.mean(0)[None] + e) - f(q.mean(0)[None] - e))[0] / .02 for e in np.eye(2) * .01])))); lo, hi = z.min(0) - .3 * s, z.max(0) + .3 * s
    c = c[((c > lo) & (c < hi)).all(1)]
    return np.nan if len(c) < 8 else min((cKDTree(c).query(z)[0] < tol * s).mean(), (cKDTree(z).query(c)[0] < tol * s).mean())


def load():
    D = {}
    for g in sorted((ROOT / "results/heads").glob("*.npz")):
        e, r, k = g.stem.split("__"); z = np.load(g); D.setdefault((e, r), {})[int(k)] = (z["frames"], np.split(z["boxes"], np.cumsum(z["n"])[:-1]), float(z["rate"]))
    return D


if __name__ == "__main__":
    P = {(p[0][8:], p[1]): p for p in pairs() if p[5]}; D = load(); f0 = best = None
    r = np.random.default_rng(0); q = r.uniform(0, 8, (200, 2)); X = q[:, None] + r.normal(0, .1, (200, 1, 2)) * ((np.arange(11) - 5) * .08)[None, :, None] + r.normal(0, .01, (200, 11, 2))
    a, b = core(*fit(X, .08))[1], corrected(X, .08, ("res",))["res"]; print("self-check: this version", round(a, 3), "noise_fix version", round(b, 3)); assert abs(a / b - 1) < .05
    ROWS, ERR = {}, {}; dt = {"twoway": 1 / 8, "queue": 3 / 25, "interrupted": 6 / 50}; M = {}
    print({e: sum(k < 100 for (x, _), v in D.items() if x == e for k in v) for e in dt}, "clips")
    from head_size import basis
    Z = np.load(ROOT / "results/twoway_time.npz"); WT = Z["W"]; TW = {(r, int(k)): (m, c) for r, k, m, c in zip(Z["video"], Z["clip"], Z["slope"], Z["start"])}   # see twoway_time.py
    ftw = lambda q: basis((q - (-.5, 2)) / 3, 3) @ WT
    when = lambda e, r, c, fr: np.polyval(TW[r, c], np.arange(len(fr))) if e == "twoway" else np.asarray(fr, float)
    step = lambda e, r, c: TW[r, c][0] / 16 if e == "twoway" else dt[e]       # true seconds between frames
    for (e, r_), clips in D.items():                                        # line up time and place, video by video
        T = tracks(P[e, r_]); K = {k: v for k, v in clips.items() if k < 100 and len(v[1]) == 7}
        if e == "twoway": M[e, r_] = (T, ftw, 0, any(r == r_ for r, _ in TW)); continue
        Q = [(fin(at(T, f[j])), B[j][:, :2]) for f, B, _ in K.values() if len(B) == 7 for j in (0, 3, 6)]; Q = [(q, c) for q, c in Q if len(q) > 7 and len(c) > 7]
        g = register([q for q, _ in Q], [c for _, c in Q]) if len(Q) >= 3 else None; fit_ = np.nanmean([share(g[0], q, c) for q, c in Q]) if g else 0
        print(f"{e:12}{r_:18} matched {fit_:.0%}" + ("" if fit_ >= .6 else "  LEFT OUT")); M[e, r_] = (T, g and g[0], 0, fit_ >= .6)
    for e in dt:
        V = [k for k in M if k[0] == e and M[k][3]]
        if not V: continue
        seen = []                                                           # floor area where the camera can see heads
        for k in V:
            T, f, b, _ = M[k]
            for c, (fr, B, _) in D[k].items():
                if c >= 100 or len(B) != 7 or (e == "twoway" and (k[1], c) not in TW): continue
                q = fin(at(T, when(e, k[1], c, fr)[3]))
                if len(q) and len(B[len(B) // 2]): z = f(q); w = np.median(B[len(B) // 2][:, 2]); seen.append(q[cKDTree(B[len(B) // 2][:, :2]).query(z)[0] < .6 * w])
        area = cKDTree(np.concatenate(seen))
        for k in V:
            T, f, b, _ = M[k]
            for c, (fr, B, _) in D[k].items():
                if c >= 100 or len(B) != 7 or (e == "twoway" and (k[1], c) not in TW): continue
                h = step(e, k[1], c)
                R = np.stack([at(T, n) for n in when(e, k[1], c, fr)], 1); R = R[np.isfinite(R[:, 3, 0])]
                if len(R) < 12: continue
                R = R[area.query(R[:, 3])[0] < .4]
                if len(R) < 12: continue
                m = R[:, 3]; z = f(m); J = np.stack([(f(m + d) - f(m - d)) / .02 for d in np.eye(2) * .01], 2); sc = np.sqrt(abs(np.linalg.det(J)))
                det = [x[cKDTree(z).query(x[:, :2])[0] < 1.0 * np.median(sc)] for x in B]                 # heads inside the area of interest
                if len(det[3]) < 12: continue
                X = link(det); p, v, N = fit(X, h); plain, corr = core(p, v, N); rp, rv, rN = fit(R, h); ref = core(rp, rv, rN)[0]; o = np.isfinite(rv[:, 0])
                d_, i = cKDTree(det[3][:, :2]).query(z); _, back = cKDTree(z).query(det[3][:, :2]); ok = (d_ < .25 * sc) & (back[i] == np.arange(len(z)))
                ROWS.setdefault(e, []).append((ref, helb(rp[o], rv[o]), plain, corr, ok.mean(), 1 - np.mean(cKDTree(z).query(det[3][:, :2])[0] < .25 * np.median(sc)), np.isfinite(v[:, 0]).mean(), len(R), np.median(np.linalg.norm(rv[o], axis=1)), 1 / np.median(cKDTree(m).query(m, k=2)[0][:, 1]) ** 2))
                t = (np.arange(7) - 3) * h; H = []
                for a in np.flatnonzero(ok):
                    q = np.isfinite(X[i[a], :, 0]) & np.isfinite(R[a, :, 0])
                    if q.sum() < 7: continue
                    y = np.linalg.solve(J[a], (X[i[a]] - f(R[a])).T).T; y = y - y.mean(0); u = t @ y / (t**2).sum(); y = y - np.outer(t, u); H.append((*u, (y**2).sum() / 2 / 5, *(y[1:] * y[:-1]).sum(0)))
                if len(H) > 7: H = np.array(H); ERR.setdefault(e, []).append((((H[:, :2] - np.median(H[:, :2], 0)) ** 2).mean(1), H[:, 2] / (t**2).sum(), H[:, 2]))
    rng = np.random.default_rng(0); print()
    for e, x in ROWS.items():
        x = np.array(x); n0 = len(x); y = x[np.isfinite(x).all(1)]; S = lambda a, b: spearmanr(a, b)[0]; err = lambda c: np.median(abs(y[:, c] / y[:, 0] - 1))
        bs = np.array([(S(q[:, 3], q[:, 0]), S(q[:, 3], q[:, 1])) for q in (y[rng.integers(0, len(y), len(y))] for _ in range(1000))]); lo, hi = np.percentile(bs, [5, 95], 0)
        a, b, s2 = (np.concatenate(v) for v in zip(*ERR[e])); ratio = np.mean(a) / np.mean(b); med = np.median(a) / np.median(b)
        d1, r1, e1, r2 = np.median(x[:, 4]), S(y[:, 3], y[:, 0]), err(3), S(y[:, 3], y[:, 1])
        print(f"{e.upper()}: {n0} clips, {len(y)} with a reading; {np.median(x[:, 7]):.0f} people, {np.median(x[:, 8]):.2f} m/s, spacing density {np.median(x[:, 9]):.1f}")
        print(f"  D1 heads found {d1:.0%} {'PASS' if d1 >= .8 else 'FAIL'}; extra detections {np.median(x[:, 5]):.0%}; followed {np.median(x[:, 6]):.0%}")
        print(f"  D2 against metres: ranking {r1:.2f} ({lo[0]:.2f}-{hi[0]:.2f}), error {e1:.0%}, ratio {np.median(y[:, 3] / y[:, 0]):.2f} {'PASS' if r1 >= .8 and e1 <= .3 else 'FAIL'}   | without correction: ranking {S(y[:, 2], y[:, 0]):.2f}, error {err(2):.0%}, ratio {np.median(y[:, 2] / y[:, 0]):.2f}")
        print(f"  D3 against Helbing: ranking {r2:.2f} ({lo[1]:.2f}-{hi[1]:.2f}) {'PASS' if r2 >= .5 else 'FAIL'}")
        print(f"  D4 position scatter {np.sqrt(np.median(s2)) * 100:.1f} cm (typical); velocity error {np.sqrt(np.median(a)) * 100:.1f} cm/s; true/predicted variance {ratio:.1f} (mean), {med:.1f} (typical) -> {'persistent' if ratio > 2 else 'independent'}")
        np.savez(ROOT / f"results/detector_{e}.npz", rows=x)
