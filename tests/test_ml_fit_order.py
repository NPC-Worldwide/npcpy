"""fit_model must return its models in the order of the matrix."""

import time

import pytest

from npcpy import ml_funcs


class SlowModel:
    def __init__(self):
        self.delay = 0

    def fit(self, X, y=None):
        time.sleep(self.delay)
        if self.delay == 0.1:
            raise ValueError("can't fit")
        return self

    def score(self, X, y):
        return self.delay


@pytest.mark.parametrize("parallel", [True, False])
def test_results_keep_the_order_of_the_matrix(monkeypatch, parallel):
    monkeypatch.setattr(ml_funcs, "_is_available", lambda name: True)

    result = ml_funcs.fit_model([[0]], [0], SlowModel(), matrix={"delay": [0.3, 0.1, 0]}, parallel=parallel)

    assert [entry["params"]["delay"] for entry in result["results"]] == [0.3, 0.1, 0]
    assert result["scores"] == [0.3, 0]
    assert result["model"].delay == 0.3
