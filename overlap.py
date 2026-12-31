"""Figure 5 overlap benchmark, exact Moore-Read reference in the singlet subspace."""

import csv
import math
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from dense import noise
from model import OUT, clean, ground


def moore_read(B, N):
    # J_+ maps M=0 to M=1. Enforce a zero for the highest-weight R3=3 triple
    # on the singlet subspace, so the same constraint holds for every rotation.
    dim = 2 * N - 2
    rows = {}
    rr = []
    cc = []
    vv = []
    for j, k in enumerate(map(int, B)):
        for i in range(dim - 1):
            if (k >> i) & 3 == 1:
                dest = k + (1 << i)
                rr.append(rows.setdefault(dest, len(rows)))
                cc.append(j)
                vv.append(math.sqrt((dim - 1 - i) * (i + 1)))
    P = sp.coo_matrix((vv, (rr, cc)), shape=(len(rows), len(B))).tocsr()
    triple = (B >> (dim - 3)) == 7
    singlets = la.null_space(P.toarray(), rcond=1e-10)
    state = singlets @ la.null_space(singlets[triple], rcond=1e-10)
    assert (
        state.shape[1] == 1
        and np.linalg.norm(P @ state) < 1e-10
        and np.linalg.norm(state[triple]) < 1e-10
    )
    return state[:, 0]


if __name__ == "__main__":
    B, H = clean(10)
    E, g, r = ground(H)
    mr = moore_read(B, 10)
    print("clean", E, abs(g @ mr))
    path = OUT / "overlap10.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(int(a["trial"]), float(a["strength"])) for a in csv.DictReader(f)}
    with path.open("a", buffering=1) as f:
        out = csv.writer(f)
        if path.stat().st_size == 0:
            out.writerow(
                ["trial", "strength", "energy", "residual", "overlap", "mr_overlap"]
            )
            out.writerow([-1, 0, E, r, 1.0, abs(g @ mr)])
        for trial in range(100):
            t = time.time()
            todo = [j / 1000 for j in range(1, 20) if (trial, j / 1000) not in done]
            if not todo:
                continue
            V = noise(len(B), 4100000 + trial)
            for w in todo:
                A = LinearOperator(
                    H.shape, matvec=lambda x, V=V, w=w: H @ x + w * (V @ x), dtype=float
                )
                e, u, res = ground(A, 4200000 + trial)
                out.writerow([trial, w, e, res, abs(g @ u), abs(mr @ u)])
            print(trial, time.time() - t, flush=True)
