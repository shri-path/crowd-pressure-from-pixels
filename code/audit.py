"""Part 1: does the 2026 Scientific Reports detector generalise when the test clips are truly new?

Same clips, same network, four ways of choosing the test clips:
  random   any clip (neighbours share 12 of 16 frames with training clips)
  stretch  whole 41-frame stretches, but from videos also used for training
  video    whole videos never trained on, from known places
  place    a place never trained on
Network: their layers (conv 32/64/128, LSTM 256/128, dense 64, 32-bit coded motion numbers), smaller 28x28 flow maps,
8 passes. Fixed beforehand. Drop the claim if random minus video is under 10 points on these public data.
Also a simple check: logistic regression on average flow and motion numbers.
"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = 3


def load(name):
    d = np.load(ROOT / f"results/clips/{name}.npz")
    n = len(d["flow"])
    lab = d["label"]
    y = np.digitize(lab, np.quantile(lab, [.25, .5, .75])).reshape(-1)
    s = np.repeat(np.arange(n), 7)
    return d["flow"], d["nums"], y, s, d["video"][s], d["place"][s]


def split(kind, fold, s, video, place, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "place":
        return place == sorted(set(place))[fold]
    if kind == "random":
        return rng.permutation(len(s)) % FOLDS == fold
    key = s if kind == "stretch" else video
    test = np.zeros(len(s), bool)
    for p in sorted(set(place)):  # every place appears in both training and test
        g = rng.permutation(sorted(set(key[place == p])))
        test |= np.isin(key, g[np.arange(len(g)) % FOLDS == fold]) & (place == p)
    return test


def run(job):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    name, kind, fold, seed = job
    torch.manual_seed(seed)
    flow, nums, y, s, video, place = load(name)
    test = split(kind, fold, s, video, place, seed)
    flow = torch.tensor(flow.astype(np.float32)).flatten(0, 1)
    flow = nn.functional.avg_pool2d(flow, 2).reshape(-1, 40, 2, 28, 28)
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    ts = np.unique(s[tr])
    hi = np.quantile(nums[ts].reshape(-1, 4), .995, axis=0)
    q = (np.clip(nums / hi, 0, 1) * 255).astype(np.uint8)
    bits = torch.tensor(np.unpackbits(q[..., None], axis=-1).reshape(len(q), 40, 32).astype(np.float32))
    flow = (flow / torch.quantile(flow[ts].abs().flatten()[::97][:1_000_000], .99)).clamp(-1, 1)
    clip = lambda x, i: torch.stack([x[s[k], 4 * (k % 7):4 * (k % 7) + 16] for k in i])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = []
            for a, b in ((2, 32), (32, 64), (64, 128)):
                c += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(b), nn.MaxPool2d(2)]
            self.c = nn.Sequential(*c, nn.Flatten())
            self.l1, self.l2 = nn.LSTM(128 * 9 + 32, 256, batch_first=True), nn.LSTM(256, 128, batch_first=True)
            self.d, self.o = nn.Dropout(.3), nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Linear(64, 4))

        def forward(self, f, b):
            z = torch.cat([self.c(f.flatten(0, 1)).reshape(len(f), 16, -1), b], 2)
            return self.o(self.d(self.l2(self.d(self.l1(z)[0]))[0][:, -1]))

    net, Y = Net(), torch.tensor(y)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(8):
        net.train()
        for b in np.array_split(np.random.default_rng(100 * seed + _).permutation(tr), len(tr) // 8):
            opt.zero_grad()
            nn.functional.cross_entropy(net(clip(flow, b), clip(bits, b)), Y[b]).backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        P = lambda i: torch.cat([net(clip(flow, b), clip(bits, b)).argmax(1) for b in np.array_split(i, max(1, len(i) // 64))]).numpy()
        pt, pr = P(te), P(tr[::5])
    # simple check
    X = np.stack([np.r_[flow[s[k], 4*(k%7):4*(k%7)+16].abs().mean((0, 1))[::4, ::4].flatten().numpy(), nums[s[k], 4*(k%7):4*(k%7)+16].mean(0) / hi] for k in range(len(s))])
    X = torch.tensor((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6), dtype=torch.float32)
    w = torch.zeros(X.shape[1], 4, requires_grad=True); c = torch.zeros(4, requires_grad=True)
    o = torch.optim.LBFGS([w, c], max_iter=200, line_search_fn="strong_wolfe")
    def step():
        o.zero_grad(); l = nn.functional.cross_entropy(X[tr] @ w + c, Y[tr]) + 1e-2 * (w ** 2).sum(); l.backward(); return l
    o.step(step)
    ps = (X[te] @ w + c).argmax(1).numpy()
    common = np.bincount(y[tr], minlength=4).argmax()
    (ROOT / "results/pred").mkdir(exist_ok=True)
    np.savez(ROOT / f"results/pred/{name}_{kind}_{fold}_{seed}.npz", test=te, truth=y[te], network=pt, simple=ps, place=place[te], video=video[te])
    return name, kind, fold, seed, (pt == y[te]).mean(), (pr == y[tr[::5]]).mean(), (ps == y[te]).mean(), (y[te] == common).mean(), len(te)


def main():
    t = time.time()
    jobs = [(n, k, f, sd) for sd in range(3) for k in ("random", "stretch", "video", "place") for n in ("measured_inview", "ucsd") for f in range(2 if k == "place" else FOLDS)]
    with ProcessPoolExecutor(12) as ex:
        R = []
        for r in ex.map(run, jobs):
            R.append(r); print(len(R), "of", len(jobs), *r[:4], f"{r[4]:.2f} {time.time()-t:.0f} s", flush=True)
    np.savetxt(ROOT / "results/audit_runs_3seeds.csv", [[str(v) for v in r] for r in R], fmt="%s", delimiter=",", header="data,split,fold,seed,network,network_on_training,simple,most_common_level,test_clips", comments="")
    out = []
    for n in ("measured_inview", "ucsd"):
        out.append(f"\n{n}: share of test clips given the right level, mean over folds and 3 seeds (lowest-highest seed)\n{'split':9}{'network':>9}{'  by seed':14}{'on training':>12}{'simple':>8}{'most common level':>19}")
        for k in ("random", "stretch", "video", "place"):
            r = np.array([[x[3], *x[4:8]] for x in R if x[0] == n and x[1] == k]); m = r[:, 1:].mean(0)
            b = [r[r[:, 0] == q, 1].mean() for q in range(3)]
            out.append(f"{k:9}{m[0]:9.1%}  {min(b):.0%}-{max(b):.0%}   {m[1]:12.0%}{m[2]:8.1%}{m[3]:19.0%}")
    out.append(f"\n{time.time() - t:.0f} s")
    print("\n".join(out)); (ROOT / "results/audit_3seeds.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
