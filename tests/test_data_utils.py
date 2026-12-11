import numpy as np

from vtl.data import class_weight_from_labels


def test_class_weight_balances_minority():
    labels = np.array([0] * 90 + [1] * 10)
    w = class_weight_from_labels(labels, 2)
    assert w[1] > w[0]
    # weighted counts become equal
    assert abs(w[0] * 90 - w[1] * 10) < 1e-6
