"""Spin-polarized active Landau level, spherical geometry, magnetic length units."""

import collections
import itertools
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sympy import Rational
from sympy.physics.wigner import wigner_3j

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT = ROOT / "results"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


@lru_cache(None)
def W(*args):
    return float(wigner_3j(*(Rational(round(2 * x), 2) for x in args)))


def eq5(l, n, a, b, c, d, softening=0.0):
    """Wooten & Macek Eq. 5. Optional softening in magnetic lengths uses
    1/sqrt(chord**2 + softening**2), not a fitted quantum well form factor.
    """
    q = l - n
    if q <= 0 or softening < 0:
        raise ValueError("Require Q>0 and nonnegative softening")
    # Legendre generating function, A=1+d^2/(2Q), t=A-sqrt(A^2-1).
    A = 1 + softening**2 / (2 * q)
    t = 1 / (A + math.sqrt(A * A - 1))
    if a + b != c + d:
        return 0.0
    a, b, c, d = [v - l for v in [a, b, c, d]]
    m = c - a
    prefactor = (2 * l + 1) ** 2 * (-1) ** int(2 * q + b + c + 4 * l) / math.sqrt(q)
    return prefactor * sum(
        t ** (k + 0.5)
        * W(l, k, l, -a, -m, c)
        * W(l, k, l, -b, m, d)
        * W(l, k, l, -q, 0, q) ** 2
        for k in range(int(2 * l + 1))
    )


def clean(N, full=False, softening=0.0):
    """2l=2N-3 is the active shell label, not physical monopole flux in n=1."""
    name = f"{N}-{'full' if full else 'zero'}"
    if softening:
        name += f"-soft-{softening}"
    filename = CACHE / (name + ".npz")
    phi = 2 * N - 3
    l = phi / 2
    B = np.array(
        sorted(
            sum(1 << i for i in c)
            for c in itertools.combinations(range(phi + 1), N)
            if full or sum(c) == N * phi // 2
        ),
        dtype=np.int32,
    )
    if filename.exists():
        return B, sp.load_npz(filename)
    sets = collections.defaultdict(list)
    for a, d in itertools.combinations(range(phi + 1), 2):
        sets[a + d].append((a, d))
    rows = []
    cols = []
    vals = []
    for pairs in sets.values():
        for a, d in pairs:
            mask = (1 << a) + (1 << d)
            J = np.flatnonzero((B & mask) == mask)
            mid = B[J] ^ mask
            for x, y in pairs:
                out = (1 << x) + (1 << y)
                ok = (mid & out) == 0
                M = mid[ok]
                if not len(M):
                    continue
                parity = (
                    ((1 << x) - 1) ^ ((1 << y) - 1) ^ ((1 << a) - 1) ^ ((1 << d) - 1)
                )
                sign = 1 - 2 * (np.bitwise_count(M & parity).astype(int) % 2)
                v = eq5(l, 1, x, y, a, d, softening) - eq5(l, 1, x, y, d, a, softening)
                rows.append(np.searchsorted(B, M | out))
                cols.append(J[ok])
                vals.append(sign * v)
    H = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(B), len(B)),
    ).tocsr()
    assert sp.linalg.norm(H - H.T) < 1e-10
    sp.save_npz(filename, H)
    return B, H


def ground(H, seed=7):
    e, u = eigsh(
        H,
        k=1,
        which="SA",
        tol=2e-10,
        ncv=64,
        v0=np.random.default_rng(seed).normal(size=H.shape[0]),
    )
    residual = np.linalg.norm(H @ u[:, 0] - e[0] * u[:, 0])
    assert residual < 1e-8, residual
    return e[0], u[:, 0], residual


def partition(B, N, m=None):
    """Lookup for fixed NA=N/2 on highest N orbitals. m=None pools all subsystem momenta."""
    split = N - 2
    A = B >> split
    D = B % (1 << split)
    use = np.bitwise_count(A) == N // 2
    if m is not None:
        use &= (
            sum((2 * j - (2 * N - 3)) * ((B >> j) & 1) for j in range(split, 2 * N - 2))
            == 2 * m
        )
    ix = np.flatnonzero(use)
    a, ia = np.unique(A[ix], return_inverse=True)
    b, ib = np.unique(D[ix], return_inverse=True)
    assert len(ix) == len(a) * len(b) > 0
    grid = np.full((len(a), len(b)), -1)
    grid[ia, ib] = ix
    assert np.all(grid >= 0)
    return grid


def spectrum(psi, grid):
    s = np.linalg.svd(psi[grid], compute_uv=False)
    return -2 * np.log(s[s > s.max() * max(grid.shape) * np.finfo(float).eps])


def measures(psi, reference, grid):
    xi = spectrum(psi, grid)
    return [abs(np.vdot(reference, psi)), xi[0], xi[1], xi[1] - xi[0]]
