"""Step 9a: run the RPEE-Heads detector on short clips and save every detection (results/heads/*.npz).

Videos used to train the detector are left out: queue 120, 250, 280; interrupted 3C080; the whole semicircle experiment.
No two-way video appears in its published training list, so two-way is the fair place. Clips are spread evenly over each video.
Each clip covers about 0.75 s: 7 frames at about 8 per second. Two-way and interrupted: only the band of rows that holds the crowd area is searched, at unchanged scale.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import av, numpy as np
from inspect_videos import DATA, ROOT, pairs
OUT = ROOT / "results/heads"; SEEN = ("120_c_12_h-", "250_q_45_h0", "280_c_34_h-", "3C080")
PLAN = {"juelich_twoway": (5, 1, 3), "juelich_queue": (3, 3, 3), "juelich_interrupted": (10, 6, 3)}   # clips, frame step, frames either side
ROWS = {"juelich_twoway": (288, 832), "juelich_interrupted": (100, 740), "juelich_queue": None}
F = {}


def start():
    import heads; F.update({e: heads.rpee_fast(ROWS[e], threads=4) for e in ROWS})


def clip(a):
    exp, run, k, mid, step, side = a; out = OUT / f"{exp[8:]}__{run}__{k:03d}.npz"
    if out.exists(): return
    c = av.open(str(DATA / exp / "videos" / f"{run}.mp4")); s = c.streams.video[0]; rate, t0 = float(s.average_rate), s.start_time or 0
    want = [mid + step * i for i in range(-side, side + 1)]; c.seek(int(t0 + max(want[0] - 1, 0) / rate / s.time_base), stream=s); B, got = [], []
    for x in c.decode(s):
        n = round(float((x.pts - t0) * s.time_base) * rate)
        if n in want: im = x.to_ndarray(format="bgr24"); B.append(F[exp](im)); got.append(n)
        if n >= want[-1]: break
    np.savez(out, frames=got, n=[len(b) for b in B], boxes=np.concatenate(B) if B else np.zeros((0, 5)), rate=rate, shape=im.shape[:2])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); J = []
    for p in pairs():
        if p[0] not in PLAN or p[1] in SEEN: continue
        m, step, side = PLAN[p[0]]; n = av.open(str(DATA / p[0] / "videos" / f"{p[1]}.mp4")).streams.video[0].frames; e = step * side + 2
        J += [(p[0], p[1], k, int(f), step, side) for k, f in enumerate(np.linspace(max(e, .12 * n), min(n - e, .8 * n), m))]
        if p[1] == "bi_corr_400_a_01": J += [(p[0], p[1], 100 + k, int(f), 1, 0) for k, f in enumerate(np.linspace(5, n - 5, 60))]   # to line up time and place
    J = J[:int(sys.argv[1])] if len(sys.argv) > 1 else J; print(len(J), "clips", flush=True)
    with ProcessPoolExecutor(3, initializer=start) as ex:
        for i, _ in enumerate(ex.map(clip, J), 1):
            if i % 20 == 0: print(i, "done", flush=True)
