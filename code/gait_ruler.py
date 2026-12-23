"""Third attempt: tell walking from standing first, then use the matching sway length as the ruler.

speed / sway has no length unit, so an uncalibrated camera can measure it. The link from that ratio to the
true sway length is learned from other experiments. Test: leave one whole experiment out.
Stop rule set beforehand: drop the idea if typical density error on an unseen experiment is above 30%.
Reported: estimated / true density per run (1.00 = perfect).
"""
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

import scale_from_motion as sm


def segments(job):
    path, name = job
    raw = zipfile.ZipFile(path).read(name).decode("utf-8", "ignore")
    m = re.search(r"framerate:?\s*([\d.]+)", raw[:1500], re.I)
    fps = float(m.group(1)) if m else 25.0
    a = np.loadtxt(io.StringIO(raw), comments="#", usecols=(0, 1, 2, 3))
    if (not raw.startswith("#") or re.search(r"x\s*/\s*cm|in cm", raw[:1500])):
        a[:, 2:] *= 0.01
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    out, n = [], int(2 * fps)
    for t in np.split(a, np.flatnonzero(np.diff(a[:, 0])) + 1):
        if len(t) < 4 * fps or np.diff(t[:, 1]).max() > 1:
            continue
        g = lambda s: gaussian_filter1d(t[:, 2:], s * fps, axis=0)
        slow = g(.5)
        sway2 = ((g(.08) - slow) ** 2).sum(1)
        v = np.hypot(*np.gradient(slow, axis=0).T) * fps
        for k in range(int(fps), len(t) - int(fps) - n + 1, n):
            out.append((np.sqrt(sway2[k:k + n].mean()), v[k:k + n].mean()))
    place, run, d = sm.load(job)
    return place, run, d, np.array(out).reshape(-1, 2), fps


def ratio(s):
    return np.log(np.maximum(s[:, 1], 1e-9) / np.maximum(s[:, 0], 1e-9))


def main():
    jobs = [(str(z), n) for z in sorted(sm.DATA.glob("juelich_*/*raj*txt*.zip")) for n in zipfile.ZipFile(z).namelist()
            if n.endswith(".txt") and "__MACOSX" not in n]
    with ProcessPoolExecutor(8) as ex:
        R = [r for r in ex.map(segments, jobs) if len(r[2]) >= 100 and len(r[3]) >= 30]
    places = sorted({r[0] for r in R})
    print("experiment              runs  people/m2 (range)   speed m/s   sway cm   fps")
    for p in places:
        q = [r for r in R if r[0] == p]
        d = [np.median(r[2][:, 0]) for r in q]
        print(f"{p:22}{len(q):6}   {min(d):4.1f} - {max(d):4.1f}      {np.median([np.median(r[3][:, 1]) for r in q]):7.2f}"
              f"{100 * np.median([np.median(r[3][:, 0]) for r in q]):10.1f}   {sorted({r[4] for r in q})}")
    res = {p: [] for p in places}
    for p in places:
        train = [q for q in places if q != p]
        # each training experiment counts equally; median sway length for each band of speed/sway
        pool = [np.concatenate([r[3] for r in R if r[0] == q]) for q in train]
        edges = np.quantile(np.concatenate([ratio(s) for s in pool]), np.linspace(0, 1, 9)[1:-1])
        table = []
        for b in range(8):
            m = [np.median(np.log(s[np.digitize(ratio(s), edges) == b, 0])) for s in pool if (np.digitize(ratio(s), edges) == b).sum() >= 20]
            table.append(np.mean(m) if m else np.nan)
        table = np.array(table)
        table[np.isnan(table)] = np.nanmean(table)
        plain = np.mean([np.median(np.log(s[:, 0])) for s in pool])
        usual = np.exp(np.mean([np.mean([np.log(np.median(r[2][:, 0])) for r in R if r[0] == q]) for q in train]))
        for r in [r for r in R if r[0] == p]:
            s = r[3] * 137.0  # hidden unit
            true = np.median(r[2][:, 0])
            metres = np.exp(np.median(table[np.digitize(ratio(s), edges)] - np.log(s[:, 0])))
            simple = np.exp(plain - np.median(np.log(s[:, 0])))
            res[p].append((true, (1 / (137 * metres)) ** 2, (1 / (137 * simple)) ** 2, usual / true))
    print("\ntypical density error on an experiment never seen")
    print(f"{'':22}{'walk/stand ruler':>18}{'plain sway':>12}{'always guess usual density':>28}{'   estimated/true, ruler':>26}")
    allr = []
    for p, x in res.items():
        x = np.array(x)
        e = np.median(np.abs(x[:, 1:] - 1), 0)
        allr.append(e)
        print(f"{p:22}{e[0]:18.0%}{e[1]:12.0%}{e[2]:28.0%}{np.median(x[:, 1]):26.2f}")
    e = np.mean(allr, 0)
    print(f"{'average':22}{e[0]:18.0%}{e[1]:12.0%}{e[2]:28.0%}")
    print("STOP RULE:", "passed" if e[0] <= .30 else "failed", "(limit 30%)")


if __name__ == "__main__":
    main()
