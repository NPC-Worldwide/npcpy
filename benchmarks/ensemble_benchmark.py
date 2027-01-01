#!/usr/bin/env python3
"""
Ensemble benchmark suite for npcpy.

Evaluates the ensembling methods in npcpy.ml_funcs (vote, average, weighted,
stack) on a variety of standard benchmarks:

- Real sklearn datasets: iris, breast_cancer, wine, digits, diabetes
- Synthetic datasets: make_classification (binary/multiclass), make_regression

For each benchmark the script reports the best single base-model score and
each ensemble method's score, plus the delta vs the best single model.

Run:
    python benchmarks/ensemble_benchmark.py
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Make the repo importable when run from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.datasets import (
    load_iris, load_breast_cancer, load_wine, load_digits,
    load_diabetes, make_classification, make_regression,
)
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error

from npcpy.ml_funcs import fit_model, ensemble_predict, score_model


@dataclass
class Benchmark:
    name: str
    X: np.ndarray
    y: np.ndarray
    task: str  # 'classification' or 'regression'


def load_benchmarks():
    benchmarks = []

    # Real datasets
    for name, loader in [
        ('iris', load_iris),
        ('breast_cancer', load_breast_cancer),
        ('wine', load_wine),
        ('digits', load_digits),
        ('diabetes', load_diabetes),
    ]:
        d = loader(as_frame=False)
        X = d.data
        y = d.target
        task = 'regression' if 'diabetes' in name else 'classification'
        benchmarks.append(Benchmark(name, X, y, task))

    # Synthetic datasets
    X, y = make_classification(n_samples=400, n_features=10, n_informative=5,
                              n_redundant=2, random_state=42)
    benchmarks.append(Benchmark('make_classification_binary', X, y, 'classification'))

    X, y = make_classification(n_samples=400, n_features=10, n_informative=6,
                              n_redundant=2, n_classes=4, n_clusters_per_class=2,
                              random_state=42)
    benchmarks.append(Benchmark('make_classification_multiclass', X, y, 'classification'))

    X, y = make_regression(n_samples=400, n_features=8, n_informative=4,
                          noise=10.0, random_state=42)
    benchmarks.append(Benchmark('make_regression', X, y, 'regression'))

    return benchmarks


def base_models(task):
    if task == 'classification':
        return [
            ('RandomForest', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('LogisticRegression', LogisticRegression(max_iter=1000)),
            ('DecisionTree', DecisionTreeClassifier(random_state=42)),
            ('GradientBoosting', GradientBoostingClassifier(n_estimators=50, random_state=42)),
            ('SVC', SVC(kernel='rbf', random_state=42)),
        ]
    else:
        return [
            ('RandomForest', RandomForestRegressor(n_estimators=50, random_state=42)),
            ('LinearRegression', LinearRegression()),
            ('DecisionTree', DecisionTreeRegressor(random_state=42)),
            ('GradientBoosting', GradientBoostingRegressor(n_estimators=50, random_state=42)),
        ]


def score_predictions(task, y_true, y_pred):
    if task == 'classification':
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred, average='weighted'),
        }
    else:
        return {
            'r2': r2_score(y_true, y_pred),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        }


def primary_metric(task, scores):
    return scores['accuracy'] if task == 'classification' else scores['r2']


def run_benchmark(bench, verbose=True):
    X, y, task = bench.X, bench.y, bench.task
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42,
        stratify=y if task == 'classification' else None
    )

    models_spec = base_models(task)

    # Fit base models
    fitted = []
    for name, m in models_spec:
        result = fit_model(X_train, y_train, m)
        fitted.append((name, result['model']))

    # Single-model scores
    single_scores = {}
    for name, model in fitted:
        pred = model.predict(X_test)
        single_scores[name] = score_predictions(task, y_test, pred)

    best_name = max(single_scores, key=lambda n: primary_metric(task, single_scores[n]))
    best_single = single_scores[best_name]

    # Ensemble methods
    base_model_list = [m for _, m in fitted]
    ensemble_results = {}

    # vote
    r = ensemble_predict(X_test, base_model_list, method='vote')
    ensemble_results['vote'] = score_predictions(task, y_test, r['predictions'])

    # average (probabilities for classification, mean for regression)
    r = ensemble_predict(X_test, base_model_list, method='average')
    ensemble_results['average'] = score_predictions(task, y_test, r['predictions'])

    # weighted (weight by single-model primary metric, floored at 0.01)
    weights = [max(primary_metric(task, single_scores[n]), 0.01) for n, _ in fitted]
    r = ensemble_predict(X_test, base_model_list, method='weighted', weights=weights)
    ensemble_results['weighted'] = score_predictions(task, y_test, r['predictions'])

    # stack (meta-learner trained on out-of-fold predictions -- the standard
    # approach, avoiding in-sample overfitting)
    from sklearn.model_selection import cross_val_predict
    from sklearn.linear_model import LogisticRegression as MetaLR, LinearRegression as MetaLin
    meta_model = (MetaLR(max_iter=1000) if task == 'classification' else MetaLin())
    meta_preds_oof = np.array([
        cross_val_predict(m, X_train, y_train, cv=5) for m in base_model_list
    ]).T
    meta_model.fit(meta_preds_oof, y_train)
    r = ensemble_predict(X_test, base_model_list, method='stack', stack_model=meta_model)
    ensemble_results['stack'] = score_predictions(task, y_test, r['predictions'])

    if verbose:
        print(f"\n=== {bench.name} ({task}) n={len(X)} ===")
        print(f"  best single: {best_name}")
        for k, v in best_single.items():
            print(f"    {k}: {v:.4f}")
        for method, scores in ensemble_results.items():
            primary = primary_metric(task, scores)
            delta = primary - primary_metric(task, best_single)
            print(f"  {method:10s}: {primary:.4f} (delta vs best single: {delta:+.4f})")

    return {
        'name': bench.name,
        'task': task,
        'best_single': {'model': best_name, **best_single},
        'ensembles': ensemble_results,
        'single_scores': single_scores,
    }


def main():
    benchmarks = load_benchmarks()
    all_results = []

    print("=" * 70)
    print("npcpy Ensemble Benchmark Suite")
    print("=" * 70)

    for bench in benchmarks:
        try:
            res = run_benchmark(bench)
            all_results.append(res)
        except Exception as e:
            print(f"\n=== {bench.name} FAILED: {e} ===")
            import traceback
            traceback.print_exc()

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    header = f"{'benchmark':35s} {'task':16s} {'best':>12s} {'vote':>12s} {'avg':>12s} {'wtd':>12s} {'stack':>12s}"
    print(header)
    print("-" * len(header))
    for res in all_results:
        task = res['task']
        best = primary_metric(task, res['best_single'])
        vote = primary_metric(task, res['ensembles']['vote'])
        avg = primary_metric(task, res['ensembles']['average'])
        wtd = primary_metric(task, res['ensembles']['weighted'])
        stk = primary_metric(task, res['ensembles']['stack'])
        print(f"{res['name']:35s} {task:16s} {best:12.4f} {vote:12.4f} {avg:12.4f} {wtd:12.4f} {stk:12.4f}")


if __name__ == '__main__':
    main()
