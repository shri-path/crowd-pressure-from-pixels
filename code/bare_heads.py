"""Step 11: overhead video of people WITHOUT caps (Cchead, two school parking lot recordings, CC BY-NC 4.0, https://www.kaggle.com/datasets/sunkailai/cchead).

Heads are labelled by hand with identities; there are no measurements in metres, so the reading is compared with the same reading from hand labels.
RULES FIXED BEFORE ANY RESULT WAS SEEN. Method unchanged from detector_test.py: RPEE-Heads, picture size 1280, confidence 0.25, 7 frames 0.12 s apart.
  B1 at least 80% of labelled heads found (median clip; centre within half a head width, at least 8 px)
  B2 whole-picture reading against hand labels: ranking >= 0.8 and typical error <= 30% over all clips, and ranking >= 0.5 within each recording
Secondary, descriptive only: sizes 1920 and 2560 (labelled heads are only about 16 px wide in the 1920 x 1080 originals), and the Distant Viewing detector on a doubled picture.
Usage: bare_heads.py get | run | score
"""
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import cv2, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from inspect_videos import ROOT
D = ROOT / "data/cchead"; OUT = ROOT / "results/bare"; URL = "https://www.kaggle.com/api/v1/datasets/download/sunkailai/cchead?fileName="; N = {"test": 2001, "train": 3501}
KIND = ("1280", "1920", "2560", "distant2x"); F = {}
mids = lambda s: [round(12 + (N[s] - 26) * k / 14) for k in range(15)]


def get():
    J = [(D / "test/gt.txt", "overhead_25fps_test/overhead_25fps_test/gt/gt.txt")]
    for s in N:
        for m in mids(s):
            for f in range(m - 9, m + 10, 3):
                J.append((D / s / f"img/{f}.jpg", f"overhead_25fps_{s}/overhead_25fps_{s}/img/{f}.jpg"))
                if s == "train": J.append((D / s / f"lab/{f}.txt", f"labels_with_ids/labels_with_ids/train/overhead_25fps_train/img/{f}.txt"))
    def one(j):
        j[0].parent.mkdir(parents=True, exist_ok=True)
        return j[0].exists() or subprocess.run(["curl", "-fsSL", "--retry", "4", "-m", "90", "-o", str(j[0]), URL + j[1]]).returncode == 0
    with ThreadPoolExecutor(4) as ex: ok = list(ex.map(one, J))
    print(sum(ok), "of", len(J), "files present")


def start():
    import heads
    for k in KIND[:3]: F[k] = heads.rpee_fast(None, int(k), threads=4)
    g = heads.distant(threads=4)
    def big(im): b = g(cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)); b[:, :4] /= 2; return b
    F["distant2x"] = big


def clip(a):
    k, s, m = a; out = OUT / f"{k}__{s}__{m:04d}.npz"
    if out.exists(): return
    B = [F[k](cv2.imread(str(D / s / f"img/{f}.jpg"))) for f in range(m - 9, m + 10, 3)]; np.savez(out, n=[len(b) for b in B], boxes=np.concatenate(B))


def labels(s, f):
    """x, y, width, identity in pixels of the 1920 x 1080 picture"""
    if s == "train": q = np.loadtxt(D / s / f"lab/{f}.txt", ndmin=2); return np.c_[q[:, 2] * 1920, q[:, 3] * 1080, q[:, 4] * 1920, q[:, 1]]
    global GT
    if "GT" not in globals(): GT = np.loadtxt(D / "test/gt.txt", delimiter=",")
    q = GT[GT[:, 0] == f + 1]; return np.c_[q[:, 2] + q[:, 4] / 2, q[:, 3] + q[:, 5] / 2, q[:, 4], q[:, 1]]


def score():
    from detector_test import core, fit, link
    S = lambda a: spearmanr(a[:, 0], a[:, 1])[0]
    for k in KIND:
        R = []
        for g in sorted(OUT.glob(f"{k}__*.npz")):
            _, s, m = g.stem.split("__"); m = int(m); z = np.load(g); B = np.split(z["boxes"], np.cumsum(z["n"])[:-1]); T = [labels(s, f) for f in range(m - 9, m + 10, 3)]; t = T[3]; tol = np.maximum(.5 * t[:, 2], 8)
            if len(B[3]) < 5: R.append((s == "test", 0, np.nan, np.nan, np.nan, np.nan, len(t), np.median(t[:, 2]))); continue
            d, i = cKDTree(B[3][:, :2]).query(t[:, :2]); _, b = cKDTree(t[:, :2]).query(B[3][:, :2]); hit = (d < tol) & (b[i] == np.arange(len(t))); extra = (cKDTree(t[:, :2]).query(B[3][:, :2])[0] > 8).mean()
            X = np.full((len(t), 7, 2), np.nan)
            for f, q in enumerate(T):
                pos = {int(r[3]): r[:2] for r in q}
                for a, n in enumerate(t[:, 3]): X[a, f] = pos.get(int(n), (np.nan, np.nan))
            R.append((s == "test", hit.mean(), extra, core(*fit(link(B), .12))[1], core(*fit(X, .12))[0], np.nanmedian(np.linalg.norm(X[:, 6] - X[:, 0], axis=1)), len(t), np.median(t[:, 2])))
        if not R: continue
        R = np.array(R); q = R[np.isfinite(R[:, 3:5]).all(1)]; print(f"\n=== {k}: {len(R)} clips, {len(q)} with both readings; {np.median(R[:, 6]):.0f} people, heads {np.median(R[:, 7]):.0f} px wide in the original")
        for n, v in (("recording 1 (train)", 0), ("recording 2 (test)", 1)):
            a, b = R[R[:, 0] == v], q[q[:, 0] == v]
            if len(a): print(f"  {n}: found {np.median(a[:, 1]):.0%}, extra {np.nanmedian(a[:, 2]):.0%}" + (f"; ranking {S(b[:, 3:5]):.2f}, error {np.median(abs(b[:, 3] / b[:, 4] - 1)):.0%}, ratio {np.median(b[:, 3] / b[:, 4]):.2f}, {len(b)} clips" if len(b) > 3 else "; too few readings"))
        if len(q) < 8: print("  too few readings overall"); continue
        rng = np.random.default_rng(0); bs = np.nanpercentile([S(q[rng.integers(0, len(q), len(q)), 3:5]) for _ in range(1000)], [5, 95]); r, e = S(q[:, 3:5]), np.median(abs(q[:, 3] / q[:, 4] - 1)); each = [S(q[q[:, 0] == v, 3:5]) if (q[:, 0] == v).sum() > 3 else np.nan for v in (0, 1)]; f = np.median(R[:, 1])
        tag = (lambda c: "PASS" if c else "FAIL") if k == "1280" else (lambda c: "(descriptive)")
        print(f"  B1 found {f:.0%} {tag(f >= .8)}\n  B2 ranking {r:.2f} ({bs[0]:.2f}-{bs[1]:.2f}), error {e:.0%}, within recordings {each[0]:.2f} and {each[1]:.2f} {tag(r >= .8 and e <= .3 and min(each) >= .5)}")
        np.savez(ROOT / f"results/bare_{k}.npz", rows=R)


if __name__ == "__main__":
    if sys.argv[1] == "get": get()
    elif sys.argv[1] == "score": score()
    else:
        OUT.mkdir(exist_ok=True); J = [(k, s, m) for k in KIND for s in N for m in (mids(s) if k in ("1280", "1920") else mids(s)[1::3])]
        with ProcessPoolExecutor(3, initializer=start) as ex: list(ex.map(clip, J))
