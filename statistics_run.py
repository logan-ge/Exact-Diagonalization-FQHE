"""Summaries resample independent trial IDs, not neighboring strengths."""

import csv
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent / "results"
specs = {
    "dense12": (20, 3),
    "overlap10": (100, 19),
    "axial12": (20, 6),
    "full8": (20, 6),
    "full10": (20, 4),
}


def interval(x, rng):
    if len(x) == 1:
        return x[0], x[0]
    resampled = x[rng.integers(len(x), size=(20000, len(x)))].mean(axis=1)
    return tuple(np.quantile(resampled, [0.025, 0.975]))


def null_reference():
    # A uniform real sphere direction is a normalized standard Gaussian.
    # Common normalization cancels in the ratio of the leading singular values.
    rng = np.random.default_rng(8080)
    blocks = []
    for _ in range(25):
        sv = np.linalg.svd(rng.normal(size=(1000, 39, 18)), compute_uv=False)
        blocks.append(2 * np.log(sv[:, 0] / sv[:, 1]))
    gaps = np.concatenate(blocks)
    gapmeans = gaps[rng.integers(len(gaps), size=(50000, 20))].mean(axis=1)
    return gaps, gapmeans


def summarize():
    rng = np.random.default_rng(213)
    null, means = null_reference()
    table = []
    paired = []
    diagnostics = []
    for name, (trials, points) in specs.items():
        a = np.genfromtxt(out / (name + ".csv"), names=True, delimiter=",")
        a.sort(order=["strength", "trial"])
        assert len(a) == 1 + trials * points
        assert all(np.all(np.isfinite(a[k])) for k in a.dtype.names)
        assert np.max(a["residual"]) < 1e-8
        assert np.max(a["overlap"]) < 1 + 1e-10
        assert len(np.unique(a["strength"])) == points + 1
        metrics = a.dtype.names[4:]
        if "gap" in metrics:
            assert np.all(a["gap"] >= 0) and np.allclose(a["gap"], a["xi2"] - a["xi1"])
        diagnostics.append([name, len(a), a["residual"].max()])
        prev = None
        for w in np.unique(a["strength"]):
            b = a[a["strength"] == w]
            assert list(b["trial"]) == (list(range(trials)) if w else [-1])
            for k in metrics:
                x = b[k]
                low, high = interval(x, rng)
                table.append(
                    [
                        name,
                        w,
                        k,
                        len(x),
                        x.mean(),
                        low,
                        high,
                        np.median(x),
                        x.min(),
                        x.max(),
                    ]
                )
                if prev is not None:
                    delta = x - prev[k]
                    paired.append(
                        [
                            name,
                            k,
                            prev["strength"][0],
                            w,
                            delta.mean(),
                            *interval(delta, rng),
                        ]
                    )
            prev = b
    for filename, heads, records in [
        (
            "summary",
            "model strength metric samples mean ci_low ci_high median minimum maximum",
            table,
        ),
        (
            "paired",
            "model metric from_strength to_strength mean_change ci_low ci_high",
            paired,
        ),
        ("checks", "model solves max_residual", diagnostics),
        (
            "random_reference",
            "draws mean single_low single_high mean20_low mean20_high",
            [
                [
                    len(null),
                    null.mean(),
                    *np.quantile(null, [0.025, 0.975]),
                    *np.quantile(means, [0.025, 0.975]),
                ]
            ],
        ),
    ]:
        with (out / (filename + ".csv")).open("w") as f:
            writer = csv.writer(f)
            writer.writerow(heads.split())
            writer.writerows(records)


if __name__ == "__main__":
    summarize()
