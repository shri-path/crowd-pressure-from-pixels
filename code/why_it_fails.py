"""How does it fail in a new place: right order but wrong scale, or no signal at all? (exploratory)
Uses the simple model, which scored about the same as the network. Predicts log density / log count.
order   = rank agreement with the truth inside the test place (1 perfect, 0 none)
raw     = typical error as is;  shifted = typical error after removing one constant offset (best case for a quick on-site fix)
levels  = share in the right level when levels are quarters of the test place's own values (guess 25%)
"""
import numpy as np
from scipy.stats import spearmanr
from audit import load, split
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

for name in ("measured_inview", "ucsd"):
    flow, nums, y, s, video, place = load(name)
    t = np.log(np.load(ROOT / f"results/clips/{name}.npz")["label"].reshape(-1))
    k = np.arange(len(s)) % 7
    f = np.abs(flow.astype(np.float32)).reshape(len(flow), 40, 2, 7, 8, 7, 8).mean((2, 4, 6)).reshape(len(flow), 40, 49)
    motion = np.array([np.r_[f[a, 4*b:4*b+16].mean(0), nums[a, 4*b:4*b+16].mean(0)] for a, b in zip(s, k)])
    summary = np.array([np.r_[np.sort(f[a, 4*b:4*b+16].mean(0))[::8], nums[a, 4*b:4*b+16].mean(0)] for a, b in zip(s, k)])
    print(f"\n{name}\n{'inputs':28}{'test':8}{'place':13}{'order':>7}{'raw':>7}{'shifted':>9}{'levels':>8}")
    for label, X in (("motion map (where)", motion), ("motion amounts (no where)", summary)):
        X = np.log(X + 1e-3)
        own = np.zeros_like(X)
        for p in set(place):
            m = place == p
            own[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
        for lab, Z in ((label, X), (label.split(" (")[0] + ", own normal", own)):
            for kind in ("video", "place"):
                pred = np.full(len(t), np.nan)
                for fold in range(2 if kind == "place" else 3):
                    te = split(kind, fold, s, video, place); tr = ~te
                    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
                    A = np.c_[(Z[tr] - mu) / sd, np.ones(tr.sum())]
                    w = np.linalg.solve(A.T @ A + 30 * np.eye(A.shape[1]), A.T @ t[tr])
                    pred[te] = np.c_[(Z[te] - mu) / sd, np.ones(te.sum())] @ w
                for p in sorted(set(place)):
                    m = place == p; e = pred[m] - t[m]
                    q = lambda v: np.digitize(v, np.quantile(v, [.25, .5, .75]))
                    print(f"{lab:28}{kind:8}{p:13}{spearmanr(pred[m], t[m])[0]:7.2f}{np.expm1(np.median(abs(e))):7.0%}"
                          f"{np.expm1(np.median(abs(e - np.median(e)))):9.0%}{(q(pred[m]) == q(t[m])).mean():8.0%}")
