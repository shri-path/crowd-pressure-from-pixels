"""Step 10: do head detection, following and free pressure hold up on ordinary angled street cameras (CroHD / Head Tracking 21, videos 01-04)?

These videos have hand-labelled heads with identities but no measurements in metres, so the test asks whether the automatic reading equals the
reading from hand labels. It cannot show that either reading is the true pressure.
RULES FIXED BEFORE ANY RESULT WAS SEEN (picture size 1280, confidence 0.25, method unchanged from detector_test.py):
  S1 at least 80% of labelled heads found (median clip; centre within half a head width)
  S2 at least 90% of followed heads end on the person they started on (median clip)
  S3 reading per picture zone (3 x 2) against hand labels: ranking >= 0.8 over all zones, typical error <= 30%, and ranking >= 0.5 in at least 3 of 4 videos
Size 1920 is a secondary, descriptive run. Ten clips per video, 7 frames 0.12 s apart. Zones need 8 people with a reading in both versions.
Usage: street_test.py run | street_test.py score
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import av, numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import spearmanr
from inspect_videos import ROOT
SRC = ROOT / "data/ht21"; OUT = ROOT / "results/street"; V = ("01", "02", "03", "04"); STEP, DT = 3, 3 / 25; F = {}


def start():
    import heads; F.update({s: heads.rpee_fast(None, s, threads=4) for s in (1280, 1920)})


def clip(a):
    s, v, k, mid = a; out = OUT / f"{s}__{v}__{k:02d}.npz"
    if out.exists(): return
    want = [mid + STEP * i for i in range(-3, 4)]; c = av.open(str(SRC / f"HT21-{v}-raw.mp4")); st = c.streams.video[0]; r, t0 = float(st.average_rate), st.start_time or 0
    c.seek(int(t0 + max(want[0] - 1, 0) / r / st.time_base), stream=st); B, got = [], []
    for x in c.decode(st):
        n = round(float((x.pts - t0) * st.time_base) * r)
        if n in want: im = x.to_ndarray(format="bgr24"); B.append(F[s](im)); got.append(n)
        if n >= want[-1]: break
    np.savez(out, frames=got, n=[len(b) for b in B], boxes=np.concatenate(B), shape=im.shape[:2])


def values(p, v):
    """free pressure of every person (nan where undefined); same steps as detector_test.core, without its median"""
    S = Delaunay(p).simplices; s = p[S]; L = np.linalg.norm(s - np.roll(s, 1, 1), axis=2).max(1); q = L < 3 * np.median(L); S, s = S[q], s[q]
    a = np.abs(np.linalg.det(s[:, 1:] - s[:, :1])) / 2; n = len(p); G = np.eye(n, dtype=bool); area, ang, out = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    for i in range(3):
        j, l = S[:, (i + 1) % 3], S[:, (i + 2) % 3]; G[S[:, i], j] = G[S[:, i], l] = True; u, w = p[j] - p[S[:, i]], p[l] - p[S[:, i]]
        np.add.at(area, S[:, i], a / 3); np.add.at(ang, S[:, i], np.arctan2(abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), (u * w).sum(1)))
    full = ang > 2 * np.pi - 1e-3; G2 = (G.astype(int) @ G.astype(int)) > 0; ok = np.isfinite(v[:, 0])
    for i in np.flatnonzero(full):
        j = np.flatnonzero(G2[i]); f = j[full[j]]; g = j[ok[j]]
        if len(g) >= 7: out[i] = 2 * len(f) / area[f].sum() * np.sqrt(max(np.linalg.det(np.cov(v[g].T)), 0))
    return out


def score(s):
    from detector_test import core, fit, link
    Z, C = [], []
    for v in V:
        L = np.loadtxt(SRC / f"labels/HT21Labels/train/HT21-{v}/gt/gt.txt", delimiter=","); by = {f: L[L[:, 0] == f] for f in np.unique(L[:, 0])}
        for g in sorted(OUT.glob(f"{s}__{v}__*.npz")):
            z = np.load(g); B = np.split(z["boxes"], np.cumsum(z["n"])[:-1]); fr = z["frames"]
            if len(fr) != 7: print("short clip", g.name); continue
            H, W = z["shape"]; k = W / 1920                                  # labels are drawn for 1920 x 1080; the distributed videos are smaller
            T = [by.get(f + 1, np.zeros((0, 9))) for f in fr]; T = [np.c_[(t[:, 2] + t[:, 4] / 2) * k, (t[:, 3] + t[:, 5] / 2) * k, t[:, 4] * k, t[:, 1], t[:, 7]] for t in T]
            real = [t[t[:, 4] <= 2] for t in T]; m = real[3]; d, i = cKDTree(B[3][:, :2]).query(m[:, :2]); _, b = cKDTree(m[:, :2]).query(B[3][:, :2]); hit = (d < .5 * m[:, 2]) & (b[i] == np.arange(len(m)))
            da, ia = cKDTree(T[3][:, :2]).query(B[3][:, :2]); extra = (da > .5 * T[3][ia, 2]).mean()
            R = np.full((len(m), 7, 2), np.nan)
            for f, t in enumerate(real):
                pos = {int(q[3]): q[:2] for q in t}
                for a, q in enumerate(m[:, 3]): R[a, f] = pos.get(int(q), (np.nan, np.nan))
            X = link(B); same = []
            for a in np.flatnonzero(hit):                                    # same person at the last frames either side?
                for f in (0, 6):
                    if np.isfinite(X[i[a], f, 0]) and np.isfinite(R[a, f, 0]):
                        t = real[f]; same.append(t[cKDTree(t[:, :2]).query(X[i[a], f])[1], 3] == m[a, 3])
            pp, vv, N = fit(X, DT); rp, rv, _ = fit(R, DT); A, E = values(pp, vv), values(rp, rv)
            o = core(pp, vv, N)[0]; assert not np.isfinite(o) or np.isclose(np.nanmedian(A), o)   # agrees with the published function, which needs 5 readings
            C.append((v, hit.mean(), extra, np.isfinite(vv[:, 0]).mean(), np.mean(same), len(m), np.median(m[:, 2])))
            for x in range(3):
                for y in range(2):
                    I = lambda p: (p[:, 0] // (W / 3) == x) & (p[:, 1] // (H / 2) == y); a, e = A[I(pp)], E[I(rp)]; a, e = a[np.isfinite(a)], e[np.isfinite(e)]
                    if min(len(a), len(e)) >= 8: Z.append((v, np.median(a), np.median(e), x + 3 * y))
    c = np.array([x[1:] for x in C]); cv = np.array([x[0] for x in C]); zv = np.array([x[0] for x in Z]); z = np.array([x[1:] for x in Z]).reshape(-1, 3); S = lambda q: spearmanr(q[:, 0], q[:, 1])[0]; er = lambda q: np.median(abs(q[:, 0] / q[:, 1] - 1))
    print(f"\n=== picture size {s}: {len(C)} clips, {len(Z)} zones"); per = []
    if len(Z) < 3: print(f"  heads found {np.median(c[:, 0]):.0%}; too few zones with a reading to compare"); return
    for v in V:
        q, w = c[cv == v], z[zv == v]
        if len(q): per.append(S(w) if len(w) > 7 else np.nan); print(f"  video {v}: {np.median(q[:, 4]):.0f} heads of {np.median(q[:, 5]):.0f} px | found {np.median(q[:, 0]):.0%}, extra {np.median(q[:, 1]):.0%}, followed {np.median(q[:, 2]):.0%}, same person {np.nanmedian(q[:, 3]):.0%} | {len(w)} zones: ranking {per[-1]:.2f}, error {er(w):.0%}, ratio {np.median(w[:, 0] / w[:, 1]):.2f}")
    rng = np.random.default_rng(0); clipid = np.arange(len(z)); bs = np.percentile([S(z[rng.integers(0, len(z), len(z))]) for _ in range(1000)], [5, 95]); r1, r2, r3, e = np.median(c[:, 0]), np.nanmedian(c[:, 3]), S(z), er(z)
    print(f"  S1 found {r1:.0%} {'PASS' if r1 >= .8 else 'FAIL'}\n  S2 same person {r2:.0%} {'PASS' if r2 >= .9 else 'FAIL'}\n  S3 ranking {r3:.2f} ({bs[0]:.2f}-{bs[1]:.2f}), error {e:.0%}, videos at 0.5 or better {sum(x >= .5 for x in per)} of 4 {'PASS' if r3 >= .8 and e <= .3 and sum(x >= .5 for x in per) >= 3 else 'FAIL'}")
    np.savez(ROOT / f"results/street_{s}.npz", zones=z, video=zv, clips=c, clip_video=cv)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        OUT.mkdir(exist_ok=True); J = []
        for s in (1280, 1920):
            for v in V: n = av.open(str(SRC / f"HT21-{v}-raw.mp4")).streams.video[0].frames; J += [(s, v, k, int(f)) for k, f in enumerate(np.linspace(12, n - 13, 10))]
        with ProcessPoolExecutor(3, initializer=start) as ex: list(ex.map(clip, J))
    else:
        for s in (1280, 1920):
            if list(OUT.glob(f"{s}__*")): score(s)
