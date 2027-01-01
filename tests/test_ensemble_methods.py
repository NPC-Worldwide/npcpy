"""Test suite for npcpy ensemble methods (vote, average, weighted, stack).

Covers:
- ensemble_predict on classification and regression datasets
- weighted averaging normalization
- stacking with out-of-fold meta-training
- NPCArray meshgrid (singular and plural keys)
- NPCArray sklearn predict ensemble
"""

import numpy as np
import pytest

from sklearn.datasets import make_classification, make_regression, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

from npcpy.ml_funcs import fit_model, ensemble_predict, score_model
from npcpy.npc_array import NPCArray


@pytest.fixture
def classification_data():
    X, y = make_classification(n_samples=150, n_features=8, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


@pytest.fixture
def regression_data():
    X, y = make_regression(n_samples=150, n_features=6, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    return X_train, X_test, y_train, y_test


@pytest.fixture
def classification_models(classification_data):
    X_train, _, y_train, _ = classification_data
    return [
        fit_model(X_train, y_train, RandomForestClassifier(n_estimators=20, random_state=42))['model'],
        fit_model(X_train, y_train, LogisticRegression(max_iter=500))['model'],
        fit_model(X_train, y_train, DecisionTreeClassifier(random_state=42))['model'],
    ]


@pytest.fixture
def regression_models(regression_data):
    X_train, _, y_train, _ = regression_data
    return [
        fit_model(X_train, y_train, RandomForestRegressor(n_estimators=20, random_state=42))['model'],
        fit_model(X_train, y_train, LinearRegression())['model'],
        fit_model(X_train, y_train, DecisionTreeRegressor(random_state=42))['model'],
    ]


class TestVote:
    def test_vote_classification(self, classification_data, classification_models):
        _, X_test, _, y_test = classification_data
        r = ensemble_predict(X_test, classification_models, method='vote')
        assert r['predictions'] is not None
        assert len(r['predictions']) == len(y_test)
        acc = np.mean(r['predictions'] == y_test)
        assert acc > 0.5

    def test_vote_regression_falls_back_to_mean(self, regression_data, regression_models):
        _, X_test, _, _ = regression_data
        r = ensemble_predict(X_test, regression_models, method='vote')
        # continuous predictions: vote must fall back to mean
        mean_pred = np.mean(np.array([m.predict(X_test) for m in regression_models]), axis=0)
        assert np.allclose(r['predictions'], mean_pred)

    def test_vote_returns_method_and_individual(self, classification_data, classification_models):
        _, X_test, _, _ = classification_data
        r = ensemble_predict(X_test, classification_models, method='vote')
        assert r['method'] == 'vote'
        assert r['individual_predictions'].shape[0] == 3


class TestAverage:
    def test_average_classification_uses_proba(self, classification_data, classification_models):
        _, X_test, _, y_test = classification_data
        r = ensemble_predict(X_test, classification_models, method='average')
        # classification models all expose predict_proba -> proba averaging
        assert r.get('proba_averaged') is True
        assert 'probabilities' in r
        assert len(r['predictions']) == len(y_test)

    def test_average_regression(self, regression_data, regression_models):
        _, X_test, _, _ = regression_data
        r = ensemble_predict(X_test, regression_models, method='average')
        mean_pred = np.mean(np.array([m.predict(X_test) for m in regression_models]), axis=0)
        assert np.allclose(r['predictions'], mean_pred)

    def test_average_mixed_models_falls_back_to_vote(self, classification_data):
        X_train, X_test, y_train, y_test = classification_data
        rf = fit_model(X_train, y_train, RandomForestClassifier(n_estimators=20, random_state=42))['model']
        svc = fit_model(X_train, y_train, SVC(kernel='rbf'))['model']
        # SVC has no predict_proba -> must fall back to vote
        r = ensemble_predict(X_test, [rf, svc], method='average')
        assert r['method'] == 'vote'
        assert r.get('fallback_from') == 'average'


class TestWeighted:
    def test_weighted_normalizes_weights(self, classification_data, classification_models):
        _, X_test, _, _ = classification_data
        r = ensemble_predict(X_test, classification_models, method='weighted', weights=[1.0, 2.0, 1.0])
        assert abs(sum(r['weights']) - 1.0) < 1e-9

    def test_weighted_regression(self, regression_data, regression_models):
        _, X_test, _, _ = regression_data
        r = ensemble_predict(X_test, regression_models, method='weighted', weights=[0.2, 0.3, 0.5])
        expected = np.sum(
            np.array([m.predict(X_test) for m in regression_models])
            * np.array([0.2, 0.3, 0.5]).reshape(-1, 1), axis=0
        )
        assert np.allclose(r['predictions'], expected)

    def test_weighted_requires_positive_sum(self, classification_data, classification_models):
        _, X_test, _, _ = classification_data
        with pytest.raises(ValueError):
            ensemble_predict(X_test, classification_models, method='weighted', weights=[0.0, 0.0, 0.0])


class TestStack:
    def test_stack_with_meta_X_y(self, classification_data, classification_models):
        X_train, X_test, y_train, y_test = classification_data
        r = ensemble_predict(X_test, classification_models, method='stack',
                             meta_X=X_train, meta_y=y_train)
        assert r['predictions'] is not None
        assert len(r['predictions']) == len(y_test)
        assert r['meta_model'] is not None

    def test_stack_with_prefitted_meta(self, classification_data, classification_models):
        X_train, X_test, y_train, y_test = classification_data
        from sklearn.linear_model import LogisticRegression as MetaLR
        meta_preds = np.array([m.predict(X_train) for m in classification_models]).T
        meta = MetaLR(max_iter=500).fit(meta_preds, y_train)
        r = ensemble_predict(X_test, classification_models, method='stack', stack_model=meta)
        assert r['meta_model'] is meta
        assert len(r['predictions']) == len(y_test)

    def test_stack_requires_meta_info(self, classification_data, classification_models):
        _, X_test, _, _ = classification_data
        with pytest.raises(ValueError):
            ensemble_predict(X_test, classification_models, method='stack')


class TestErrors:
    def test_empty_models_raises(self, classification_data):
        _, X_test, _, _ = classification_data
        with pytest.raises(ValueError):
            ensemble_predict(X_test, [], method='vote')

    def test_unknown_method_raises(self, classification_data, classification_models):
        _, X_test, _, _ = classification_data
        with pytest.raises(ValueError):
            ensemble_predict(X_test, classification_models, method='bogus')


class TestMeshgrid:
    def test_meshgrid_singular_keys(self):
        arr = NPCArray.meshgrid(model=['a', 'b'], temperature=[0.1, 0.9])
        assert len(arr) == 4
        assert arr.specs[0].model_ref == 'a'
        assert arr.specs[0].config['temperature'] == 0.1

    def test_meshgrid_plural_keys(self):
        arr = NPCArray.meshgrid(
            models=['a', 'b'],
            providers=['ollama'],
            temperatures=[0.3, 0.7, 1.0]
        )
        assert len(arr) == 6
        assert arr.specs[0].model_ref == 'a'
        assert arr.specs[0].provider == 'ollama'
        assert arr.specs[0].config['temperature'] == 0.3

    def test_meshgrid_scalar_value(self):
        arr = NPCArray.meshgrid(model=['a'], provider='ollama', temperature=0.5)
        assert len(arr) == 1
        assert arr.specs[0].provider == 'ollama'
        assert arr.specs[0].config['temperature'] == 0.5

    def test_meshgrid_missing_model_raises(self):
        with pytest.raises(ValueError):
            NPCArray.meshgrid(temperature=[0.1, 0.2])


class TestNPCArraySklearnEnsemble:
    def test_predict_multiple_models(self, classification_data):
        X_train, X_test, y_train, _ = classification_data
        rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_train, y_train)
        lr = LogisticRegression(max_iter=500).fit(X_train, y_train)
        arr = NPCArray.from_sklearn([rf, lr])
        result = arr.predict(X_test).collect()
        assert result.data.shape[0] == 2

    def test_fit_then_predict_graph(self, classification_data):
        X_train, X_test, y_train, _ = classification_data
        arr = NPCArray.from_sklearn([
            RandomForestClassifier(n_estimators=10, random_state=42),
            LogisticRegression(max_iter=500),
        ])
        fitted = arr.fit(X_train, y_train)
        # graph is built lazily; executing it should not raise
        result = fitted.predict(X_test).collect()
        assert result.data.shape[0] == 2


class TestScoreModel:
    def test_score_model_accuracy_and_f1(self, classification_data, classification_models):
        _, X_test, _, y_test = classification_data
        scores = score_model(X_test, y_test, classification_models[0], metrics=['accuracy', 'f1'])
        assert 'accuracy' in scores['scores']
        assert 0.0 <= scores['scores']['accuracy'] <= 1.0

    def test_score_model_multiple_models(self, classification_data, classification_models):
        _, X_test, _, y_test = classification_data
        scores = score_model(X_test, y_test, classification_models, metrics=['accuracy'])
        assert len(scores['all_scores']) == 3
