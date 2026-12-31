import csv
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator

from dense import noise
from model import OUT, clean, ground, measures, partition

header = ["trial", "strength", "energy", "residual", "overlap", "xi1", "xi2", "gap"]


def sweep(name, count, widths, grid, H, generator, offset):
    path = OUT / (name + ".csv")
    done = set()
    if path.exists():
        with path.open() as f:
            done = {
                (int(row["trial"]), float(row["strength"])) for row in csv.DictReader(f)
            }
    E, g, r = ground(H)
    print(name, len(g), E, r, measures(g, g, grid))
    with path.open("a", buffering=1) as f:
        out = csv.writer(f)
        if path.stat().st_size == 0:
            out.writerow(header)
            out.writerow([-1, 0, E, r, *measures(g, g, grid)])
        for trial in range(count):
            todo = [w for w in widths if (trial, w) not in done]
            if not todo:
                continue
            t = time.time()
            V = generator(offset + trial)
            for w in todo:
                if isinstance(V, np.ndarray) and V.ndim == 2:
                    Hdis = LinearOperator(
                        H.shape,
                        matvec=lambda x, V=V, w=w: H @ x + w * (V @ x),
                        dtype=float,
                    )
                else:
                    Hdis = H + w * V
                e, u, r = ground(Hdis, offset + 10000 + trial)
                out.writerow([trial, w, e, r, *measures(u, g, grid)])
                del Hdis
            print(name, trial, round(time.time() - t, 2), flush=True)
            del V


if __name__ == "__main__":
    B, H = clean(12)
    sweep(
        "dense12",
        20,
        [0.0015, 0.0025, 0.005],
        partition(B, 12, 36),
        H,
        lambda seed: noise(len(B), seed),
        20261231,
    )
