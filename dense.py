"""Real symmetric random-matrix control. One independent matrix per trial."""

import numpy as np


def noise(n, seed):
    rng = np.random.default_rng(seed)
    A = np.empty((n, n))
    for i in range(n):
        rng.standard_normal(i + 1, out=A[i, : i + 1])
    for i in range(0, n, 192):
        for j in range(0, i, 192):
            A[j : j + 192, i : i + 192] = A[i : i + 192, j : j + 192].T
        block = A[i : i + 192, i : i + 192]
        upper = np.triu_indices(len(block), 1)
        block[upper] = block.T[upper]
    return A
