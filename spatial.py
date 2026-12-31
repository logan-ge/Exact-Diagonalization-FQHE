"""White scalar potential projected to one shell. W in Coulomb energy x magnetic length."""

import itertools
import math

import numpy as np
import scipy.sparse as sp

from model import W, clean, partition
from sweep import sweep


def harmonics(N, axial=False):
    # Real random scalar expanded in normalized Y_kq. Use complex coefficients for
    # q>0 and their reality partners. k=0 is a uniform shift. k>2l projects to zero.
    l = N - 1.5
    Q = l - 1
    size = 2 * N - 2
    operators = []
    for k in range(1, size):
        pref = (
            (2 * l + 1)
            * math.sqrt((2 * k + 1) / (4 * math.pi * Q))
            * W(l, k, l, -Q, 0, Q)
        )
        for q in range(1 if axial else k + 1):
            a = np.zeros((size, size))
            for col in range(size - q):
                m = col - l
                a[col + q, col] = (
                    pref * (-1) ** int(Q - m - q) * W(l, k, l, -m - q, q, m)
                )
            if q == 0:
                operators.append(a)
            else:
                operators.extend(
                    [(a + a.T) / math.sqrt(2), 1j * (a - a.T) / math.sqrt(2)]
                )
    ops = np.array(operators)
    assert np.allclose(ops, ops.conj().transpose(0, 2, 1))
    assert np.allclose(np.trace(ops, axis1=1, axis2=2), 0)
    if not axial:
        # Completeness of the projected harmonics after removing Y00.
        assert np.allclose(
            np.einsum("aij,ajk->ik", ops, ops),
            np.eye(size) * (size - 1) / (4 * np.pi * Q),
        )
    return ops


def potential(N, B, axial=False):
    ops = harmonics(N, axial)
    occ = ((B[:, None] >> np.arange(2 * N - 2)) & 1).astype(float)

    def onebody(seed):
        rng = np.random.default_rng(seed)
        return np.einsum("a,aij->ij", rng.normal(size=len(ops)), ops)

    if axial:
        return lambda seed: sp.diags(occ @ np.diag(onebody(seed)), format="csr")
    row = []
    col = []
    signs = []
    orb = []
    for i, j in itertools.combinations(range(2 * N - 2), 2):
        src = np.flatnonzero((occ[:, j] == 1) & (occ[:, i] == 0))
        target = B[src] ^ ((1 << i) + (1 << j))
        dest = np.searchsorted(B, target)
        assert np.array_equal(B[dest], target)
        signs.append(
            1
            - 2
            * (np.bitwise_count(B[src] & ((1 << j) - (1 << (i + 1)))).astype(int) % 2)
        )
        row.append(dest)
        col.append(src)
        orb.append((i, j))
    rows = np.concatenate(row)
    cols = np.concatenate(col)

    def project(seed):
        a = onebody(seed)
        values = np.concatenate([s * a[i, j] for s, (i, j) in zip(signs, orb)])
        t = sp.csr_matrix((values, (rows, cols)), shape=(len(B), len(B)))
        return (t + t.conj().T + sp.diags(occ @ np.diag(a))).tocsr()

    return project


if __name__ == "__main__":
    import sys

    mode = sys.argv[1]
    N = 12 if mode == "axial" else 8
    B, H = clean(N, full=mode == "full")
    grid = partition(B, N, 36 if N == 12 else None)
    make = potential(N, B, axial=N == 12)
    sweep(
        mode + str(N),
        20,
        [0.0025, 0.005, 0.03, 0.1, 0.3, 1.0],
        grid,
        H,
        make,
        3100000 + N * 100,
    )
