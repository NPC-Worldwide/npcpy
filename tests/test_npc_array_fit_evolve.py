import itertools

import numpy as np
import pytest

from npcpy.npc_array import ModelSpec, NPCArray

X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
y = np.array([0, 0, 1, 1])


class CountingModel:
    fits = 0

    def fit(self, X, y):
        CountingModel.fits += 1
        self.classes = y

    def predict(self, X):
        return self.classes


def llm(temperature):
    return ModelSpec(model_type="llm", model_ref="a", config={"temperature": temperature})


@pytest.fixture
def population(monkeypatch):
    monkeypatch.setattr(
        "npcpy.llm_funcs.get_llm_response",
        lambda prompt, temperature, **kwargs: {"response": temperature},
    )
    return NPCArray([llm(0.1), llm(0.2), llm(0.3), llm(0.4)])


def test_predict_uses_the_fitted_models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    models = NPCArray.from_sklearn([LogisticRegression(), DecisionTreeClassifier()], fitted=False)
    result = models.fit(X, y).predict(X).collect()

    assert result.tolist() == [[0, 0, 1, 1], [0, 0, 1, 1]]
    assert [spec.config["fitted"] for spec in result.model_specs] == [True, True]


def test_fitting_again_replaces_the_old_fit():
    from sklearn.tree import DecisionTreeClassifier

    models = NPCArray.from_sklearn(DecisionTreeClassifier().fit(X, y))

    assert models.fit(X, 1 - y).predict(X).collect().tolist() == [[1, 1, 0, 0]]
    assert models.predict(X).collect().tolist() == [[0, 0, 1, 1]]


def test_models_are_fitted_only_once(monkeypatch):
    monkeypatch.setattr(CountingModel, "fits", 0)
    fitted = NPCArray.from_sklearn(CountingModel(), fitted=False).fit(X, y)

    assert fitted.predict(X).collect().tolist() == [[0, 0, 1, 1]]
    assert fitted.predict(X[:2]).vote().collect().tolist() == [0, 0, 1, 1]
    assert CountingModel.fits == 1


def test_infer_uses_the_evolved_population(population):
    evolved = population.evolve([1, 2, 3, 4], mutate_fn=lambda spec: llm(0.9))
    result = evolved.infer("Hi").collect()

    assert result.tolist() == [[0.4], [0.9], [0.9], [0.9]]
    assert [spec.config["temperature"] for spec in result.model_specs] == [0.4, 0.9, 0.9, 0.9]


def test_evolved_population_stays_the_same(population):
    temperatures = itertools.count(1)
    evolved = population.evolve([1, 2, 3, 4], mutate_fn=lambda spec: llm(next(temperatures)))

    assert evolved.infer("Hi").collect().tolist() == [[0.4], [1], [2], [3]]
    assert evolved.infer("Hello").collect().tolist() == [[0.4], [1], [2], [3]]


def test_second_generation_starts_from_the_first(population):
    first = population.evolve([1, 2, 3, 4], mutate_fn=lambda spec: llm(0.9))
    second = first.evolve([1, 2, 3, 4], mutate_fn=lambda spec: llm(0.5))

    assert second.infer("Hi").collect().tolist() == [[0.9], [0.5], [0.5], [0.5]]
