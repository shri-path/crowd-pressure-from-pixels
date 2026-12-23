"""Exploratory, after the bare-head test failed: are small heads enough to explain it? Overhead video WITH caps is reduced until heads are as small as in
Cchead at picture size 1280 (about 10 px). Reported: share of the heads found at the usual size that are still found. Six frames per experiment."""
import av, cv2, numpy as np, heads
from scipy.spatial import cKDTree
from inspect_videos import DATA
full = heads.rpee_fast(None, 1280, threads=4)
for v in ("juelich_twoway/videos/bi_corr_400_b_08", "juelich_twoway/videos/bi_corr_400_a_03", "juelich_interrupted/videos/3C100", "juelich_interrupted/videos/3C120", "juelich_queue/videos/110_c_12_h0", "juelich_queue/videos/030_c_56_h0"):
    R = {}
    for t in (.35, .5, .65):
        c = av.open(str(DATA / f"{v}.mp4")); s = c.streams.video[0]; c.seek(int(s.duration * t), stream=s); im = next(c.decode(s)).to_ndarray(format="bgr24"); a = full(im)
        if len(a) < 5: continue
        w = np.median(np.sqrt(a[:, 2] * a[:, 3])) * 1280 / im.shape[1]
        for px in (14, 10):
            if px > w: continue
            k = px / w; r = 1280 / im.shape[1] * k; q = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA); p = np.full((max(q.shape[0], 64), 1280, 3), 114, np.uint8); p[:q.shape[0], :q.shape[1]] = q   # same picture size, smaller content
            b = full(p); b[:, :4] /= r; d = cKDTree(b[:, :2]).query(a[:, :2])[0] if len(b) else np.full(len(a), 1e9); R.setdefault(px, []).append((d < .5 * np.sqrt(a[:, 2] * a[:, 3])).mean())
    print(f"{v.split('/')[-1]:18} heads {w:.0f} px at usual size |", ", ".join(f"at {p} px still found {np.mean(x):.0%}" for p, x in R.items()), flush=True)
