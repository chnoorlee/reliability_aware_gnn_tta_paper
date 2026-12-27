"""Verify the integrated nomination probabilities by enumerating union samples."""
from itertools import combinations

import numpy as np
import pytest

import audit
from decompose import BONF, integrate, replay


@pytest.mark.parametrize("binary", [True, False])
def test_union_power(binary):
    # Cells with no hits, no decisive labels, ties and a census all occur.
    cells = [(0, 0, 0, 0), (6, 0, 0, 0), (6, 2, 2, 2), (10, 9, 9, 6),
             (10, 10, 10, 5), (12, 11, 11, 9)]
    if not binary:
        cells.extend([(9, 8, 0, 0), (12, 9, 7, 4), (12, 11, 8, 7), (10, 8, 4, 4)])
    for u, d, decisive, wins in cells:
        for b in range(u + 2):
            samples = np.array(list(combinations(range(u), min(b, u))), dtype=np.int64)
            h = (samples < d).sum(1)
            m = (samples < decisive).sum(1)
            k = (samples < wins).sum(1)
            p = audit.pvalues(d, h, m, k, binary)
            for cutoff in (audit.LEVEL, BONF):
                expected = (p <= cutoff).mean()
                actual = integrate(u, d, decisive, wins, b, binary, cutoff)
                assert actual == pytest.approx(expected, abs=1e-12)


def test_holm_relief_and_rank_competition():
    # First candidate wins a census of 5. Second candidate wins 5/5 in
    # a large population, p~.03. With only 2/5 Holm rejects no extra null.
    y = np.zeros((100, 2), dtype=np.int8)
    y[:, 1] = 1
    pred = np.zeros((6, len(y)), dtype=int)
    pred[1, :5] = 1
    pred[2] = 1
    ids = np.arange(5)[None, :]
    _, paths = replay(pred, y, ids, 2)
    assert paths["nominal"][0] and not paths["holm"][0]
    # Now four census wins allow the final comparison at .05.
    pred[3:] = pred[1]
    chosen, paths = replay(pred, y, ids, 2)
    assert paths["relief"][0] and paths["selected"][0] and chosen[0] == 2
    _, first = replay(pred, y, ids, 1)
    assert first["rank_loss"][0] and not first["selected"][0]
    # Labels outside the sample must not affect the simulated decision.
    y[5:] = [1, 0]
    assert replay(pred, y, ids, 2)[0][0] == 2


def test_invalid_inputs():
    with pytest.raises(ValueError):
        integrate(6, 7, 7, 7, 5, True, BONF)
    with pytest.raises(ValueError):
        integrate(8, 7, 4, 4, 5, True, BONF)
