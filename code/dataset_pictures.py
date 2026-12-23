"""Two pictures per data source for DATASETS.md, written to dataset_pictures/.

Video frames are reduced and softened so that people are not recognisable. The Lyon archive holds no video, so its measured positions are plotted.
UCSD states no licence, so its frames are not reproduced: a schematic is drawn from the positions of moving people instead.
"""
import glob, sys, zipfile
from pathlib import Path
import av, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1]; OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "dataset_pictures"; OUT.mkdir(exist_ok=True)
HT = next((p for p in (R / "data/ht21", R / "data/ht21") if p.exists()), None); W, H = 640, 420


def frame(path, share, name, soft=.9):
    c = av.open(str(path)); s = c.streams.video[0]; r = float(s.average_rate); t = share * s.frames / r; c.seek(int(t / s.time_base) + (s.start_time or 0), stream=s)
    for x in c.decode(s):
        if float((x.pts - (s.start_time or 0)) * s.time_base) >= t: break
    im = x.to_ndarray(format="bgr24"); h, w = im.shape[:2]; k = max(W / w, H / h); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
    im = im[(h - H) // 2:(h - H) // 2 + H, (w - W) // 2:(w - W) // 2 + W]; cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.GaussianBlur(im, (0, 0), soft), [cv2.IMWRITE_JPEG_QUALITY, 88])


def canvas(): f, a = plt.subplots(figsize=(W / 100, H / 100), dpi=100); f.patch.set_facecolor("white"); return f, a


def lyon(track, share, name, title):
    z = zipfile.ZipFile(glob.glob(str(R / "data/lyon/*.zip"))[0]); d = np.loadtxt(z.open(f"Data_Madras/TopView_trajectories/{track}.txt"), comments="#", usecols=(0, 1, 2, 3)); n = np.quantile(d[:, 1], share).round(); f, a = canvas()
    for i in np.unique(d[d[:, 1] == n, 0]):
        q = d[(d[:, 0] == i) & (d[:, 1] <= n) & (d[:, 1] > n - 45)]; q = q[q[:, 1].argsort()]; a.plot(q[:, 2], q[:, 3], color="#2f6db3", lw=1.3, alpha=.6); a.plot(*q[-1, 2:], "o", color="#1f2933", ms=5)
    a.set_aspect("equal", "datalim"); a.set(title=title, xlabel="metres", ylabel="metres"); f.tight_layout(); f.savefig(OUT / f"{name}.jpg"); plt.close(f)


def ucsd(ped, clip, n, name, title):
    d = next(R.glob(f"data/ucsd/extracted/**/{ped}/Test/{clip}")); P = sorted(d.glob("*.tif")); S = np.array([cv2.imread(str(p), 0) for p in P[::4]]); im = cv2.imread(str(P[n]), 0); h, w = im.shape
    m = cv2.morphologyEx((cv2.absdiff(im, np.median(S, 0).astype(np.uint8)) > 28).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8)); _, _, st, _ = cv2.connectedComponentsWithStats(m); f, a = canvas(); a.set_facecolor("#e9edf1")
    st = [q for q in st[1:] if q[4] >= 45]; top = 1.25 * np.median([q[3] for q in st])
    for x, y, bw, bh, _ in st:
        bh = min(bh, top)                                                 # tall shapes are people behind one another
        for j in range(max(1, round(bw / (bh * .55)))):                    # wide shapes hold several people side by side
            c = x + (j + .5) * bw / max(1, round(bw / (bh * .55))); r = bh * .13; a.add_patch(plt.Circle((c, y + r), r, color="#1f2933")); a.add_patch(matplotlib.patches.Ellipse((c, y + bh * .62), bh * .3, bh * .72, color="#2f6db3"))
    a.set(xlim=(0, w), ylim=(h, 0), xticks=[], yticks=[], title=title); a.set_aspect("equal"); f.tight_layout(); f.savefig(OUT / f"{name}.jpg"); plt.close(f)


J = R / "data"
for a in ((J / "juelich_queue/videos/110_c_12_h0.mp4", .3, "1a_queue_narrow"), (J / "juelich_queue/videos/030_c_56_h0.mp4", .3, "1b_queue_wide"),
          (J / "juelich_interrupted/videos/3C070.mp4", .5, "2a_interrupted_sparse"), (J / "juelich_interrupted/videos/3C120.mp4", .3, "2b_interrupted_dense"),
          (J / "juelich_twoway/videos/bi_corr_400_a_03.mp4", .15, "3a_twoway_start"), (J / "juelich_twoway/videos/bi_corr_400_b_08.mp4", .5, "3b_twoway_dense"),
          (J / "juelich_semicircle/videos/entrance_1.mp4", .1, "4a_semicircle_early"), (J / "juelich_semicircle/videos/entrance_1.mp4", .5, "4b_semicircle_later"),
          (HT / "HT21-01-raw.mp4", .5, "7a_station", 1.7), (HT / "HT21-03-raw.mp4", .5, "7b_crossing", 1.4)): frame(*a)
lyon("TopView_1A", .5, "5a_lyon", "One moment, with paths over the last 1.5 s"); lyon("TopView_2A", .5, "5b_lyon", "Another sequence, same display")
ucsd("UCSDped1", "Test001", 100, "6a_ucsd_ped1", "Schematic: Ped1, walkway seen at an angle"); ucsd("UCSDped2", "Test001", 90, "6b_ucsd_ped2", "Schematic: Ped2, walkway seen from the side")
