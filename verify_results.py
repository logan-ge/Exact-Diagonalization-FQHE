"""Recompute representative samples independently of the sweep solver."""

import numpy as np
import scipy.linalg as la

from dense import noise
from model import OUT, clean, partition, spectrum
from spatial import potential


def row(name, w):
    data = np.genfromtxt(OUT / (name + ".csv"), delimiter=",", names=True)
    return data[(data["trial"] == 0) & (data["strength"] == w)][0]


def check():
    # Compare iterative eigenpairs against direct dense diagonalization at N=10.
    B, H = clean(10)
    _, u = la.eigh(H.toarray(), subset_by_index=[0, 0])
    V = noise(len(B), 4100000)
    for w in (0.001, 0.005, 0.019):
        r = row("overlap10", w)
        e, v = la.eigh(H.toarray() + w * V, subset_by_index=[0, 0])
        err = abs(r["overlap"] - abs(u[:, 0] @ v[:, 0]))
        print(
            "N10 dense eigh vs iterative, w, energy error, overlap error",
            w,
            abs(e[0] - r["energy"]),
            err,
        )
        assert err < 1e-6 and abs(e[0] - r["energy"]) < 1e-9

    # Compare singular values to the nonzero eigenvalues of a Hermitian Gram
    # matrix in a complex spatial sample with no total-M constraint.
    B, H = clean(8, full=True)
    A = H + 0.1 * potential(8, B)(3100800)
    e, v = la.eigh(A.toarray(), subset_by_index=[0, 0])
    p = partition(B, 8)
    M = v[:, 0][p]
    vals = la.eigvalsh(M.conj().T @ M)
    gap = np.log(vals[-1] / vals[-2])
    r = row("full8", 0.1)
    print(
        "N8 complex dense eigh + Gram vs iterative + SVD, energy error, gap error",
        abs(e[0] - r["energy"]),
        abs(gap - r["gap"]),
    )
    assert abs(gap - r["gap"]) < 1e-6 and abs(e[0] - r["energy"]) < 1e-9
    assert np.allclose(-np.log(vals[::-1][:2]), spectrum(v[:, 0], p)[:2])


if __name__ == "__main__":
    check()
