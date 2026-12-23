"""Exploratory: does position noise explain the 32% error in the semicircle crowd? Same moments, camera and missed heads, noise 0 / 0.5 / 1 / 2 cm."""
import io, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from free_pressure import local
from free_pressure_fresh import DATA, camera
def one(a):
    f, d, h, fps = a; A, B = ({int(r[0]): r[2:] for r in d[d[:, 1] == f + s]} for s in (-h, h)); I = [i for i in A if i in B]
    if len(I) < 20: return None
    a, b = np.array([A[i] for i in I]), np.array([B[i] for i in I]); c = np.median((a + b) / 2, 0); m = np.abs((a + b) / 2 - c).max(1) < 4; a, b = a[m] - c, b[m] - c
    T = 2 * h / fps; v = (b - a) / T; rng = np.random.default_rng(int(f)); t = rng.uniform(0, 6.28); see = rng.random(len(a)) > .1; e = rng.normal(0, 1, (2, len(a), 2)); o = [local((a + b) / 2, v, True)[0], np.median(np.linalg.norm(v, axis=1))]
    for s in (0, .005, .01, .02):
        u, w = camera((a + s * e[0])[see], t), camera((b + s * e[1])[see], t); o.append(local((u + w) / 2, (w - u) / T, True)[0])
    return o
if __name__ == "__main__":
    z = zipfile.ZipFile(next((DATA / "juelich_semicircle").glob("*raj*.zip"))); n = [x for x in z.namelist() if x.endswith(".txt") and "__MACOSX" not in x][0]; raw = z.read(n).decode("utf-8", "ignore")
    import re; m = re.search(r"framerate:?\s*([\d.]+)", raw[:1500], re.I); fps = float(m[1]) if m else 25.
    d = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3)); d[:, 2:] *= .01 if (not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", raw[:1500])) else 1
    h = int(round(.2 * fps)); F = np.unique(d[:, 1]); F = F[h + 1:-h - 1]
    with ProcessPoolExecutor(4) as ex: v = np.array([x for x in ex.map(one, [(f, d, h, fps) for f in F[np.linspace(0, len(F) - 1, 80).astype(int)]]) if x])
    v = v[np.isfinite(v).all(1)]; print(len(v), "moments, typical speed", round(float(np.median(v[:, 1])), 3), "m/s")
    for k, s in enumerate((0, .5, 1, 2)): print(f"noise {s} cm: typical error {np.median(abs(v[:, k + 2] / v[:, 0] - 1)):.0%}, ratio {np.median(v[:, k + 2] / v[:, 0]):.2f}")
