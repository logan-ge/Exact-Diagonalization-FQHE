"""Deterministic acceptance checks. No original thesis inputs are required."""

import csv
import itertools
import math

import numpy as np
from scipy.sparse.linalg import eigsh, norm
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan, wigner_6j

from dense import noise
from model import OUT, W, clean, eq5, ground, partition, spectrum
from overlap import moore_read
from spatial import harmonics, potential


def compare_eq10(l, n):
    # Independent coupled-basis transformation for comparison with Eq. 5.
    q = l - n
    V = []
    for L in range(int(2 * l) + 1):
        v = sum(
            float(wigner_6j(L, l, l, k, l, l)) * W(l, k, l, -q, 0, q) ** 2
            for k in range(int(2 * l) + 1)
        )
        V.append(v * (-1) ** int(2 * q + L) * (2 * l + 1) ** 2 / math.sqrt(float(q)))
    cg = {}
    for i, j, L in itertools.product(range(len(V)), repeat=3):
        cg[i, j, L] = float(clebsch_gordan(l, l, L, i - l, j - l, i + j - 2 * l))
    err = max(
        abs(
            eq5(float(l), n, a, b, c, d)
            - sum(V[L] * cg[a, b, L] * cg[c, d, L] for L in range(len(V)))
        )
        for a, b, c, d in itertools.product(range(len(V)), repeat=4)
        if a + b == c + d
    )
    assert err < 1e-12
    print("Eq. 5 vs Eq. 10", l, n, err)


def tests():
    for n in (0, 1):
        compare_eq10(Rational(5, 2), n)
    a = noise(403, 0)
    assert np.array_equal(a, a.T)
    print("Real symmetric triangular noise, including partial tiles: OK")
    B, H = clean(6)
    _, soft = clean(6, softening=1.0)
    assert norm(H - soft) > 0 and norm(H @ soft - soft @ H) > 1e-9
    print("Optional softened interaction is not a scalar rescaling: OK")
    B, H = clean(10)
    E, u, r = ground(H)
    mr = moore_read(B, 10)
    assert np.isclose(abs(u @ mr), 0.8376397790534, rtol=1e-8)
    print("N10 E0, MR overlap, residual", E, abs(u @ mr), r)
    B, H = clean(12)
    E, u, r = ground(H)
    grid = partition(B, 12, 36)
    assert grid.shape == (39, 18)
    xi = spectrum(u, grid)
    assert abs(xi[1] - xi[0] - 2.774811731) < 1e-7
    print("N12 E0, gap, residual", E, xi[1] - xi[0], r)
    rows = []
    for m in range(24, 49):
        for rank, v in enumerate(spectrum(u, partition(B, 12, m))):
            rows.append((m, rank + 1, v))
    assert len(rows) == 210
    with (OUT / "clean12.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["Lz_A", "rank", "xi"])
        writer.writerows(rows)
    # All total angular momenta are integers. Each clean multiplet includes
    # M=0. The first excited energy bounds all other M sectors from below
    # when the ground state is a singlet. Check the singlet by applying L+.
    plus = {}
    for k, amp in zip(map(int, B), u):
        for j in range(21):
            if ((k >> j) & 3) == 1:
                dest = k + (1 << j)
                plus[dest] = plus.get(dest, 0) + amp * math.sqrt((21 - j) * (j + 1))
    assert np.linalg.norm(list(plus.values())) < 1e-6
    e2 = np.sort(
        eigsh(
            H,
            which="SA",
            k=2,
            tol=1e-11,
            return_eigenvectors=False,
            v0=np.random.default_rng(511).normal(size=len(u)),
        )
    )[1]
    ops = harmonics(12, True)
    lowers = []
    for seed in range(3101200, 3101220):
        v = np.diag(
            np.einsum(
                "a,aij->ij", np.random.default_rng(seed).normal(size=len(ops)), ops
            )
        )
        lowers.append(e2 - E + 0.005 * sum(np.sort(v)[:12]))
    # Traceless one-body disorder has zero expectation in the singlet, so
    # E is an upper bound on the M=0 disordered ground energy.
    print(
        "N12 clean excitation gap, minimum other-sector margin at axial W=.005",
        e2 - E,
        min(lowers),
    )
    assert min(lowers) > 0
    for N in (8, 10):
        B, H = clean(N, True)
        A = potential(N, B)(3100000 + N * 100)
        assert norm(A - A.getH()) < 1e-12
        b, h = clean(N)
        ix = np.searchsorted(B, b)
        assert norm(H[ix][:, ix] - h) < 1e-11
        # All orbital terms for the potential should have free-fermion energies.
        ops = harmonics(N)
        rng = np.random.default_rng(3100000 + N * 100)
        v = np.einsum("a,aij->ij", rng.normal(size=len(ops)), ops)
        exact = np.linalg.eigvalsh(v)[:N].sum()
        e, _, _ = ground(A)
        assert abs(e - exact) < 1e-8
        print(
            "N",
            N,
            "Hermiticity, M=0 restriction, projected free-particle minimum error",
            abs(e - exact),
        )


if __name__ == "__main__":
    tests()
