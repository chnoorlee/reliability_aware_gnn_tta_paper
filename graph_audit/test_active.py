"""Check optimized active sampling against direct per-node posterior calculation."""
import numpy as np
import pytest
from active import acquire, entropy, partitions, EPS


def direct(pred, hits, eps):
    posterior = np.array([((1-eps)/eps)**(hits + (pred == label)) for label in pred])
    posterior /= posterior.sum(1, keepdims=True)
    return -(posterior*np.log(posterior)).sum(1).mean()


@pytest.mark.parametrize("eps", EPS)
def test_every_query(eps):
    rng = np.random.default_rng(45)
    pred = rng.integers(0, 4, (6, 12))
    pred[:, 4] = 1
    pred[:, 6] = pred[:, 7]
    valid = rng.integers(0, 4, 12)
    correct = (pred == valid).astype(int)
    parts = partitions(pred)
    scores, ids = acquire(parts, correct, eps, rng, reps=4, budget=12)
    for path, end in zip(ids, scores, strict=True):
        hits = np.zeros(6)
        unqueried = set(range(12))
        for j in path:
            values = [direct(pred[:, i], hits, eps) for i in range(12)]
            approx = entropy(hits[None, :], *parts[:2], np.log((1-eps)/eps))[0, parts[2]]
            np.testing.assert_allclose(approx, values, atol=1e-13)
            assert values[j] <= min(values[k] for k in unqueried) + 1.1e-12
            hits += correct[:, j]
            unqueried.remove(j)
        np.testing.assert_array_equal(hits, end)


def test_unanimous():
    pred = np.ones((6, 11), dtype=int)
    hits, ids = acquire(partitions(pred), pred, .4, np.random.default_rng(73), reps=32, budget=10)
    assert (hits == 10).all()
    assert np.unique(ids[:, 0]).size > 1
    assert (hits.argmax(1) == 0).all()
