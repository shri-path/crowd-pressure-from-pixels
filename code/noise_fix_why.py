"""Exploratory, after noise_fix.py missed its criterion: is the remaining error noise, or the longer window measuring smoother movement?
Semicircle only. Reference A: clean tracks in metres, 0.4 s (as in the test). Reference B: clean tracks in metres, 0.8 s, same window as the method."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import io, re, zipfile
from scipy.stats import spearmanr
from noise_fix import DATA, camera, corrected, local, noise
def one(a):
    X, dt, s = a; r = np.random.default_rng(s); H = X.shape[1] // 2; h = int(round(.2 / dt)); A, B = X[:, H - h], X[:, H + h]
    o = [local((A + B) / 2, (B - A) / (2 * h * dt), True)[0], corrected(X, dt, ("none",))["none"]]; th = r.uniform(0, 6.28); see = X[r.random(len(X)) > .1]
    for sd, k in ((0, "independent"), (.02, "independent"), (.02, "persistent")):
        Y = see + sd * noise(k, see.shape, dt, r); o.append(corrected(camera(Y.reshape(-1, 2), th).reshape(Y.shape), dt, ("res",))["res"])
    return o
if __name__ == "__main__":
    z = zipfile.ZipFile(next((DATA / "juelich_semicircle").glob("*raj*.zip"))); n = [x for x in z.namelist() if x.endswith(".txt") and "__MACOSX" not in x][0]; raw = z.read(n).decode("utf-8", "ignore")
    fps = float(re.search(r"framerate:?\s*([\d.]+)", raw[:1500], re.I)[1]) if re.search(r"framerate:?\s*([\d.]+)", raw[:1500], re.I) else 25.; d = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3)); d[:, 2:] *= .01
    F = np.round(d[:, 1]).astype(int); F -= F.min(); u, I = np.unique(d[:, 0], return_inverse=True); T = np.full((len(u), F.max() + 1, 2), np.nan); T[I, F] = d[:, 2:]; H = int(round(.4 * fps)); J = []
    for f in np.linspace(H, T.shape[1] - H - 1, 150).astype(int):
        X = T[:, f - H:f + H + 1]; X = X[np.isfinite(X).all((1, 2))]
        if len(X) >= 20: X = X - np.median(X[:, H], 0); X = X[np.abs(X[:, H]).max(1) < 4]; J.append((X, 1 / fps, int(f)))
    with ProcessPoolExecutor(8) as ex: v = np.array(list(ex.map(one, J)))
    v = v[np.isfinite(v).all(1)]; print(len(v), "moments,", fps, "frames/s")
    for c, t in enumerate(("no noise", "2 cm independent", "2 cm persistent"), 2): print(f"{t:18}" + "".join(f" | against {w} s: error {np.median(abs(v[:, c] / v[:, r] - 1)):.0%}, ratio {np.median(v[:, c] / v[:, r]):.2f}, ranking {spearmanr(v[:, c], v[:, r])[0]:.2f}" for r, w in ((0, .4), (1, .8))))
