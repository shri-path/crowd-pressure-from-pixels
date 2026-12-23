"""Step 1: run the ready-trained ZIP-N counter on ShanghaiTech Part A test images (CPU)
and save predicted and true counts to results/counts.csv."""
import csv
import sys
import time
import types
from functools import partial
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "ZIP"))

import timm

# Register "models" as an empty package so its __init__ (which imports unused CLIP models) is skipped.
pkg = types.ModuleType("models")
pkg.__path__ = [str(ROOT / "third_party" / "ZIP" / "models")]
sys.modules["models"] = pkg
import models.ebc.timm_models as timm_models  # from the ZIP repository

# The checkpoint already holds every weight, so do not download ImageNet weights.
timm_models.create_model = partial(
    lambda name, **kw: timm.create_model(name, **{**kw, "pretrained": False}))

from models.ebc import _ebc

WEIGHTS = ROOT / "weights" / "zip_n_sha_best_mae.pth"
DATA = ROOT / "data" / "sht" / "part_A_final" / "test_data"
OUT = ROOT / "results" / "counts.csv"
MEAN = (0.48145466, 0.4578275, 0.40821073)  # same values as the ZIP repository
STD = (0.26862954, 0.26130258, 0.27577711)
MIN_SIDE = 224  # smaller images are upscaled, as in the ZIP evaluate.py


def load_model():
    # weights_only=True: never unpickle arbitrary code from a downloaded file.
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = _ebc(**ckpt["config"])
    model.load_state_dict(ckpt["weights"])
    return model.eval()


def prepare(path):
    x = normalize(to_tensor(Image.open(path).convert("RGB")), MEAN, STD).unsqueeze(0)
    h, w = x.shape[-2:]
    if min(h, w) < MIN_SIDE:
        s = MIN_SIDE / min(h, w)
        x = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bicubic", align_corners=False)
    return x


def true_count(image_path):
    mat = scipy.io.loadmat(DATA / "ground_truth" / f"GT_{image_path.stem}.mat")
    return len(mat["image_info"][0, 0][0, 0][0])


def main():
    model = load_model()
    images = sorted((DATA / "images").glob("*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
    rows = []
    with torch.inference_mode():
        for i, path in enumerate(images, 1):
            x = prepare(path)
            start = time.perf_counter()
            pred = model(x).sum().item()
            secs = time.perf_counter() - start
            rows.append((path.name, true_count(path), round(pred, 2), round(secs, 3)))
            if i % 20 == 0 or i == len(images):
                print(f"{i}/{len(images)}", flush=True)

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "seconds"])
        w.writerows(rows)

    y = np.array([r[1] for r in rows], float)
    p = np.array([r[2] for r in rows], float)
    print(f"images: {len(rows)}")
    print(f"average error (MAE): {np.abs(y - p).mean():.2f}   (authors report 58.86 for this model)")
    print(f"RMSE: {np.sqrt(((y - p) ** 2).mean()):.2f}")
    print(f"median seconds per image on this CPU: {np.median([r[3] for r in rows]):.2f}")


if __name__ == "__main__":
    main()
