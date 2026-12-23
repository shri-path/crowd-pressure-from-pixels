"""Demonstration without datasets: one synthetic crowd observed by three cameras. Density and speed change greatly; free pressure does not."""
import numpy as np
from free_pressure import local, tilt

rng = np.random.default_rng(1)
p = rng.uniform(0, 8, (180, 2))                                   # 180 people on 8 m x 8 m
print(f"{'crowd':12}{'camera':26}{'density':>12}{'typical speed':>15}{'FREE PRESSURE':>16}")
for name, spread in (("calm", .05), ("agitated", .35)):
    v = np.array([.3, 0]) + rng.normal(0, spread, p.shape)        # walking right, plus individual movement in m/s
    views = [("from above, metres", p, v), ("zoomed in, pixels", p * 90, v * 90), ("tilted 50 degrees, pixels", *tilt(p * 90, v * 90, 720, 720))]
    for cam, q, w in views:
        f, d = local(q, w, True)
        print(f"{name:12}{cam:26}{d:12.4g}{np.median(np.linalg.norm(w, axis=1)):15.3g}{f:12.3f} /s2")
