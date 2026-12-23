"""Draws every figure from the saved results. Usage: figures.py [name ...]"""
import csv, io, sys, zipfile
from pathlib import Path
import cv2, matplotlib, matplotlib.ticker, numpy as np
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from free_pressure import DATA, ROOT, hs, local
from free_pressure_fresh import camera, helb
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
INK, MUTE, BLUE, ORANGE, GRID = "#1f2933", "#7b8794", "#2563a8", "#d9622b", "#e4e7eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 160, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})
save = lambda f, n: (f.savefig(OUT / f"{n}.png", bbox_inches="tight"), plt.close(f), print(n))


def audit():
    r = list(csv.DictReader(open(ROOT / "results/audit_runs_3seeds.csv"))); K = ["random", "stretch", "video", "place"]
    f, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, n, t in zip(ax, ("measured_inview", "ucsd"), ("Crowds with measured density", "UCSD campus videos")):
        for x, k in enumerate(K):
            v = [np.mean([float(q["network"]) for q in r if q["data"] == n and q["split"] == k and q["seed"] == s]) * 100 for s in "012"]
            a.bar(x, np.mean(v), .62, color=ORANGE if k == "random" else BLUE); a.plot([x] * 3, v, "o", ms=4, color=INK, zorder=3)
            a.text(x, max(v) + 2.5, f"{np.mean(v):.0f}%", ha="center", weight="bold")
        a.axhline(25, color=MUTE, ls="--", lw=1); a.text(3.42, 26, "chance", color=MUTE, ha="left", fontsize=9); a.set_xlim(-.5, 3.95)
        a.set_xticks(range(4), ["Random\nclips", "New\nmoments", "New\nvideos", "New\nlocation"]); a.set_title(t); a.set_ylim(0, 100); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    ax[0].set_ylabel("Test clips classified correctly (%)"); save(f, "audit")


def signals():
    # ranking in an unseen location; numbers from add_counter_inview.txt and head_size.txt / what_would_work.txt
    rows = [("Movement", -.16, -.01), ("Crowd counter", .69, .22), ("Counter + movement", .30, .35), ("True head count", .70, .07), ("Gap / head size", .87, .84)]
    f, a = plt.subplots(figsize=(8.6, 4))
    for i, (n, x, y) in enumerate(rows[::-1]):
        a.plot([x, y], [i, i], color=GRID, lw=5, zorder=1, solid_capstyle="round"); a.scatter(x, i, s=95, color=BLUE, zorder=3); a.scatter(y, i, s=95, color=ORANGE, zorder=3, marker="D")
    a.set_yticks(range(5), [r[0] for r in rows[::-1]]); a.axvline(.5, color=MUTE, ls="--", lw=1); a.text(.505, 4.45, "pass mark", color=MUTE, fontsize=9); a.axvline(0, color=MUTE, lw=.8)
    a.set_xlim(-.3, 1); a.set_xlabel("Agreement with measured crowding, in an unseen location (1 = perfect order)")
    a.scatter([], [], color=BLUE, label="Interrupted crowd"); a.scatter([], [], color=ORANGE, marker="D", label="Queue"); a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2); a.set_ylim(-.6, 4.8); save(f, "signals")


def scatter(ax, x, y, t, lab):
    lo, hi = np.percentile(np.r_[x, y], [.5, 99.5]); ax.plot([lo, hi], [lo, hi], color=INK, lw=1); ax.fill_between([lo, hi], [lo * .7, hi * .7], [lo * 1.3, hi * 1.3], color=GRID, zorder=0)
    ax.scatter(x, y, s=9, color=BLUE, alpha=.35, lw=0); ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=t)
    ax.text(.04, .96, f"ranking {spearmanr(x, y)[0]:.2f}\ntypical error {np.median(abs(y / x - 1)):.0%}", transform=ax.transAxes, va="top"); ax.set_xlabel(lab); ax.set_aspect("equal")
    for i in (ax.xaxis, ax.yaxis): i.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5))); i.set_major_formatter("{x:g}"); i.set_minor_formatter("")


def pixels():
    z = np.load(ROOT / "results/free_pressure.npz"); g = np.load(ROOT / "results/free_pressure_fresh.npz")
    f, ax = plt.subplots(1, 5, figsize=(18, 4)); L = "Metres, calibrated (1/s²)"
    for a, (v, x, y, t) in zip(ax, [(z["interrupted"], 7, 1, "Interrupted crowd\n(real video)"), (z["queue"], 7, 1, "Queue\n(real video)")] + [(g[n], 0, 2, f"{n[0].upper() + n[1:]}\n(simulated tilted camera)") for n in g.files]): scatter(a, v[:, x], v[:, y], t, L)
    ax[0].set_ylabel("Pixels only, uncalibrated (1/s²)"); f.tight_layout(); save(f, "pixels_vs_metres")


def detector():
    f, ax = plt.subplots(1, 3, figsize=(11.5, 4.1))
    for a, (n, t) in zip(ax, (("twoway", "Two-way flow (main test)"), ("queue", "Queue"), ("interrupted", "Interrupted crowd"))):
        z = np.load(ROOT / f"results/detector_{n}.npz")["rows"]; z = z[np.isfinite(z).all(1)]; scatter(a, z[:, 0], z[:, 3], t, "Measured tracks, metres (1/s²)"); a.collections[-1].set(alpha=.7, sizes=[20])
    ax[0].set_ylabel("Detected heads, pixels (1/s²)"); f.tight_layout(); save(f, "detector")


def helbing():
    z = np.load(ROOT / "results/free_pressure.npz"); g = np.load(ROOT / "results/free_pressure_fresh.npz")
    R = [("Interrupted crowd", z["interrupted"][:, 0], z["interrupted"][:, 1], 0), ("Queue", z["queue"][:, 0], z["queue"][:, 1], 0)] + [(n[0].upper() + n[1:], g[n][:, 1], g[n][:, 2], 1) for n in g.files]
    f, a = plt.subplots(figsize=(8.6, 3.8))
    for i, (n, x, y, fresh) in enumerate(R[::-1]):
        s = spearmanr(x, y)[0]; a.barh(i, s, .6, color=BLUE if s >= .5 else ORANGE); a.text(s + .015, i, f"{s:.2f}", va="center", weight="bold")
    a.set_yticks(range(5), [n + ("  (fresh test)" if h else "  (first test)") for n, _, _, h in R[::-1]]); a.axvline(.5, color=MUTE, ls="--", lw=1); a.text(.505, 4.5, "pass mark", color=MUTE, fontsize=9)
    a.set_xlim(0, 1); a.set_ylim(-.5, 4.9); a.set_xlabel("Ranking agreement with Helbing's crowd pressure"); save(f, "helbing")


def cancel():
    n = "Data_Madras/TopView_trajectories/TopView_1A.txt"; d = np.loadtxt(io.StringIO(zipfile.ZipFile(DATA / "lyon/Data_Madras.zip").read(n).decode()), comments="#", usecols=(0, 1, 2, 3))
    F = np.unique(d[:, 1]); k = max(F[200:-200:150], key=lambda f: (d[:, 1] == f).sum()); A, B = ({int(r[0]): r[2:] for r in d[d[:, 1] == k + s]} for s in (-6, 6)); I = [i for i in A if i in B]
    a, b = np.array([A[i] for i in I]), np.array([B[i] for i in I]); c = np.median(a, 0); m = np.abs(a - c).max(1) < 4; a, b = a[m] - c, b[m] - c
    f, ax = plt.subplots(1, 3, figsize=(14, 5.4)); T = 12 / 30
    views = [("From above, in metres", a, b, "m"), ("Zoomed camera, pixels", a * 90, b * 90, "px"), ("Camera tilted 50°, pixels", camera(a, .4), camera(b, .4), "px")]
    for x, (t, p, q, u) in zip(ax, views):
        v = (q - p) / T; o = (p + q) / 2; P, r = local(o, v, True); G = local(o, v, False)[0]; s = np.ptp(o) * .10 / np.percentile(np.linalg.norm(v, axis=1), 90)
        x.quiver(o[:, 0], o[:, 1], v[:, 0] * s, v[:, 1] * s, angles="xy", scale_units="xy", scale=1, color=ORANGE, width=.004); x.scatter(o[:, 0], o[:, 1], s=26, color=BLUE, zorder=3)
        x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); x.set_title(t); x.spines[:].set_visible(False); x.set_anchor("N")
        x.text(0, -.05, f"density   {r:.3g} per {u}²\nvelocity spread   {G / r:.3g} {u}²/s²", transform=x.transAxes, va="top", color=MUTE); x.text(0, -.34 if "tilted" in t else -.23, f"pressure   {P:.3f} per s²", transform=x.transAxes, va="top", weight="bold", fontsize=13)
        print(t, len(p), P, G, r)
    save(f, "metres_cancel")


def frame():
    import av
    from scipy.spatial import cKDTree
    c = av.open(str(DATA / "juelich_queue/videos/030_c_56_h0.mp4")); s = c.streams.video[0]; t0 = s.start_time or 0; c.seek(int(t0 + 466 / 25 / s.time_base), stream=s); K, im = [], None
    for x in c.decode(s):
        n = round(float((x.pts - t0) * s.time_base) * 25)
        if 466 <= n <= 476:
            z = x.to_ndarray(format="bgr24"); K.append(hs.caps(z, "queue")[:, :3]); im = z if n == 471 else im
        if n >= 476: break
    cur = np.arange(len(K[0])); ok = np.ones(len(cur), bool)
    for u, w in zip(K[:-1], K[1:]):
        d, j = cKDTree(w[:, :2]).query(u[cur, :2]); ok &= d < .5 * u[cur, 2]; cur = j
    a, b = K[0][ok, :2], K[-1][cur[ok], :2]; p, v = (a + b) / 2, (b - a) / .4; P = local(p, v, True)[0]
    # small and softened: people should not be recognisable
    k = .5; im = cv2.GaussianBlur(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.6)
    f, ax = plt.subplots(figsize=(8, 6)); ax.imshow(im[..., ::-1]); ax.scatter(*(p * k).T, s=70, facecolors="none", edgecolors="white", lw=1.4); ax.quiver(*(p * k).T, *(v * k).T, angles="xy", scale_units="xy", scale=1.0, color="#ffe14d", width=.003)
    ax.axis("off"); ax.text(12, 690, f"{len(p)} heads tracked for 0.4 s  ·  pressure {P:.3f} per s²  ·  no calibration used", color="white", fontsize=10.5, weight="bold", bbox=dict(fc=INK, ec="none", pad=5)); save(f, "real_frame")


if __name__ == "__main__":
    for n in sys.argv[1:] or ("audit", "signals", "pixels", "detector", "helbing", "cancel", "frame"): globals()[n]()
