"""Step 4: does an existing crowd counter restore the ranking in an unseen place?

Measured crowds only: the UCSD labels came from this same counter. Same clips and labels as audit.py.
Counter numbers do not depend on where people are in the picture:
  count     people in the whole picture        crowding  density around the average person (sum d^2 / sum d)
Rule fixed beforehand: continue only if ranking (Spearman) is at least 0.5 in BOTH places when unseen.
Ranges are 90% intervals from resampling whole videos.
"""
import io, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import DATA, ROOT, STRETCH, density_at

OUT = ROOT / "results/clips/counter.npz"


def count(job):
    import av, torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "code"))
    import run_counter as rc
    from torchvision.transforms.functional import normalize, to_tensor
    exp, run, tz, tn = job
    model = rc.load_model()
    a = np.loadtxt(io.StringIO(zipfile.ZipFile(tz).read(tn).decode("utf-8", "ignore")), comments="#", usecols=(0, 1, 2, 3))
    pos = {int(f): a[a[:, 1] == f][:, 2:] for f in np.unique(a[:, 1])}
    step, every = (2, 205) if exp == "interrupted" else (1, 82)
    last, want, labels = int(a[:, 1].max()) + 400, {}, []
    for start in range(0, last, every * step):
        lab = [density_at(pos, start + step * (k + 8)) for k in range(0, 25, 4)]
        if np.isfinite(lab).all():
            for c in (0, 3, 6):
                want[start + step * (4 * c + 8)] = (start, c)
            labels.append((start, lab))
    got = {}
    for i, fr in enumerate(av.open(str(DATA / f"juelich_{exp}/videos/{run}.mp4")).decode(video=0)):
        if i in want:
            im, r = fr.to_ndarray(format="rgb24"), []
            for s in (1., .5):
                x = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
                with torch.inference_mode():
                    d = model(normalize(to_tensor(x.copy()), rc.MEAN, rc.STD)[None])
                d = (d[-1] if isinstance(d, (tuple, list)) else d)[0, 0].clamp(min=0).numpy()
                b = cv2.GaussianBlur(d, (0, 0), 4 * s) * s * s  # people per block of the full-size picture
                r += [d.sum(), (b * d).sum() / max(d.sum(), 1e-6)]
            got[want[i]] = r + [len(pos[i])]
        if want and i > max(want):
            break
    return [(run, lab, [got[(st, c)] for c in (0, 3, 6)]) for st, lab in labels if all((st, c) in got for c in (0, 3, 6))]


def main():
    d = np.load(ROOT / "results/clips/measured.npz")
    if not OUT.exists():
        from inspect_videos import pairs
        jobs = [(p[0][8:], p[1], p[4], p[5]) for p in pairs() if p[0] in ("juelich_queue", "juelich_interrupted")]
        with ProcessPoolExecutor(12) as ex:
            rows = [r for x in ex.map(count, jobs) for r in x]
        assert len(rows) == len(d["label"]) and np.allclose([r[1] for r in rows], d["label"]), "clips do not match audit.py"
        np.savez(OUT, x=np.array([r[2] for r in rows]))
    x, new = np.load(OUT)["x"], np.load(ROOT / "results/clips/measured_inview.npz")
    # corrected labels (relabel.py): same stretches minus the few without enough people in view
    row = {(v, *np.round(l, 6)): i for i, (v, l) in enumerate(zip(d["video"], d["label"]))}
    x, d = x[[row[(v, *np.round(l, 6))] for v, l in zip(new["video"], new["old"])]], new
    n, keep = len(x), np.array([0, 3, 6])
    y = np.log(d["label"][:, keep]).reshape(-1)
    place, video = np.repeat(d["place"], 3), np.repeat(d["video"], 3)
    c = x.reshape(-1, 5)
    print("check: counted / people with a measured position (median)", {p: [round(float(np.median(c[place == p, k] / c[place == p, 4])), 2) for k in (0, 2)] for p in sorted(set(place))}, "(full, half size)")
    mv = np.abs(d["flow"].astype(np.float32)).mean((2, 3, 4))
    M = np.array([np.r_[mv[a, 4*b:4*b+16].mean(), d["nums"][a, 4*b:4*b+16].mean(0)] for a in range(n) for b in keep])
    L = lambda v: np.log(np.maximum(v, 1e-4))
    sets = {"movement only": L(M)}
    for k, s in ((0, "full"), (2, "half")):
        sets[f"count, {s} size"] = L(c[:, [k]])
        sets[f"crowding, {s} size"] = L(c[:, [k + 1]])
        sets[f"both + movement, {s} size"] = np.c_[L(c[:, [k, k + 1]]), L(M)]
    sets["TRUE count (reference)"] = L(c[:, [4]])
    rng = np.random.default_rng(0)
    print(f"\n{'inputs':30}{'unseen place':14}{'ranking':>8}{'   90% range':16}{'density error':>14}{'after one fix':>14}")
    for name, X in sets.items():
        ok = []
        for p in sorted(set(place)):
            te = place == p; tr = ~te
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            A = np.c_[(X[tr] - mu) / sd, np.ones(tr.sum())]
            pred = np.c_[(X[te] - mu) / sd, np.ones(te.sum())] @ np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ y[tr])
            t, v = y[te], video[te]; vs = sorted(set(v)); r = spearmanr(pred, t)[0]
            bs = []
            for _ in range(500):
                i = np.concatenate([np.flatnonzero(v == q) for q in rng.choice(vs, len(vs))])
                bs.append(spearmanr(pred[i], t[i])[0])
            e = pred - t; ok.append(r >= .5)
            lo, hi = np.nanquantile(bs, [.05, .95])
            print(f"{name:30}{p:14}{r:8.2f}   {lo:5.2f} to {hi:4.2f}{np.expm1(np.median(abs(e))):14.0%}{np.expm1(np.median(abs(e - np.median(e)))):14.0%}")
        print(f"{'':30}rule: {'PASS' if all(ok) else 'fail'}")


if __name__ == "__main__":
    main()
