import numpy as np
from census import inspect


def test_overlap_and_tie():
    pred = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]])
    assert inspect(pred, np.ones(4), [3, 2, 1], cap=2) == ([2, 2], 2, 2)
    assert inspect(pred, np.array([1, 0, 1, 1]), [2], cap=2) == ([0, 0], 2, 1)
    assert inspect(pred, np.ones(4), [3], cap=1) == ([0, 0], 0, 0)


def test_dropping_a_true_positive():
    pred = np.array([[1, 1, 1, 1], [0, 0, 0, 1], [1, 0, 1, 1]])
    assert inspect(pred, np.array([1, 0, 0, 1]), [1], cap=3) == ([1, 0], 3, 1)
    assert inspect(pred, np.array([1, 0, 0, 1]), [1, 2], cap=3) == ([2, 2], 3, 2)
