"""
ml_funcs.py - NumPy-like interface for ML model operations

Parallels llm_funcs but for traditional ML:
- sklearn models
- PyTorch models
- Time series models
- Ensemble operations

Same interface pattern as llm_funcs:
- Single call does single operation
- matrix parameter enables cartesian product
- n_samples enables multiple samples
"""

from __future__ import annotations
import copy
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

# Heavy third-party stacks (scikit-learn, torch, xgboost, statsmodels) are
# imported lazily. A cold `import npcpy.serve` spent ~2s here before Flask
# could bind its port, which made the shell's server-spawn handshake time out.
_HEAVY_DEPS = ("sklearn", "torch", "xgboost", "statsmodels")
_heavy_loaded = {}


def _require(name, install=None):
    """Import a heavy dependency on first use, caching the module."""
    mod = _heavy_loaded.get(name)
    if mod is not None:
        return mod
    import importlib
    try:
        # importlib.import_module, not __import__, so dotted names like
        # "torch.nn" resolve to the submodule instead of the top-level package.
        mod = importlib.import_module(name)
    except (ImportError, OSError):
        hint = f" Install with: pip install {install}" if install else ""
        raise ImportError(f"{name} required.{hint}") from None
    _heavy_loaded[name] = mod
    return mod


def _is_available(name):
    """Cheap availability check that does not import the dependency."""
    if name in _heavy_loaded:
        return True
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_FLAG_TO_DEP = {
    "_sklearn_available": "sklearn",
    "_torch_available": "torch",
    "_xgboost_available": "xgboost",
    "_statsmodels_available": "statsmodels",
}


def __getattr__(name):
    """Resolve legacy eager module attributes (e.g. ``from npcpy.ml_funcs import torch``)."""
    if name in _HEAVY_DEPS:
        return _require(name)
    if name in _FLAG_TO_DEP:
        return _is_available(_FLAG_TO_DEP[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _clone(model):
    """Clone an estimator, using sklearn when present and falling back to deepcopy."""
    if _is_available('sklearn'):
        try:
            from sklearn.base import clone
            return clone(model)
        except Exception:
            pass
    return copy.deepcopy(model)


SKLEARN_MODELS = {
    'LogisticRegression': 'sklearn.linear_model.LogisticRegression',
    'RandomForestClassifier': 'sklearn.ensemble.RandomForestClassifier',
    'GradientBoostingClassifier': 'sklearn.ensemble.GradientBoostingClassifier',
    'SVC': 'sklearn.svm.SVC',
    'KNeighborsClassifier': 'sklearn.neighbors.KNeighborsClassifier',
    'DecisionTreeClassifier': 'sklearn.tree.DecisionTreeClassifier',
    'AdaBoostClassifier': 'sklearn.ensemble.AdaBoostClassifier',
    'GaussianNB': 'sklearn.naive_bayes.GaussianNB',
    'MLPClassifier': 'sklearn.neural_network.MLPClassifier',

    'LinearRegression': 'sklearn.linear_model.LinearRegression',
    'Ridge': 'sklearn.linear_model.Ridge',
    'Lasso': 'sklearn.linear_model.Lasso',
    'ElasticNet': 'sklearn.linear_model.ElasticNet',
    'RandomForestRegressor': 'sklearn.ensemble.RandomForestRegressor',
    'GradientBoostingRegressor': 'sklearn.ensemble.GradientBoostingRegressor',
    'SVR': 'sklearn.svm.SVR',
    'KNeighborsRegressor': 'sklearn.neighbors.KNeighborsRegressor',
    'DecisionTreeRegressor': 'sklearn.tree.DecisionTreeRegressor',
    'MLPRegressor': 'sklearn.neural_network.MLPRegressor',

    'KMeans': 'sklearn.cluster.KMeans',
    'DBSCAN': 'sklearn.cluster.DBSCAN',
    'AgglomerativeClustering': 'sklearn.cluster.AgglomerativeClustering',

    'PCA': 'sklearn.decomposition.PCA',
    'TSNE': 'sklearn.manifold.TSNE',
    'UMAP': 'umap.UMAP',
}

def _import_model_class(model_path: str):
    """Dynamically import a model class from path"""
    parts = model_path.rsplit('.', 1)
    if len(parts) == 2:
        module_path, class_name = parts
        import importlib
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    raise ValueError(f"Invalid model path: {model_path}")

def _get_model_instance(model_name: str, **kwargs):
    """Get model instance from name"""
    if model_name in SKLEARN_MODELS:
        model_class = _import_model_class(SKLEARN_MODELS[model_name])
        return model_class(**kwargs)
    elif model_name.lower().startswith('xgb') and _is_available('xgboost'):
        xgb = _require('xgboost')
        if 'classifier' in model_name.lower():
            return xgb.XGBClassifier(**kwargs)
        else:
            return xgb.XGBRegressor(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def fit_model(
    X: Any,
    y: Any = None,
    model: Union[str, Any] = "RandomForestClassifier",
    n_samples: int = 1,
    matrix: Optional[Dict[str, List[Any]]] = None,
    parallel: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Fit ML model(s) to data.

    Similar interface to get_llm_response but for model fitting.

    Args:
        X: Training features
        y: Training targets (optional for unsupervised)
        model: Model name, class, or instance
        n_samples: Number of models to fit (with different random seeds)
        matrix: Dict of param -> list for grid search
        parallel: Whether to parallelize fitting
        **kwargs: Model hyperparameters

    Returns:
        Dict with:
            - 'model': Fitted model(s)
            - 'models': List of all fitted models (if multiple)
            - 'scores': Training scores if available
    """
    if not _is_available('sklearn'):
        raise ImportError("sklearn required. Install with: pip install scikit-learn")

    def _fit_single(model_instance, X, y, seed=None):
        if seed is not None and hasattr(model_instance, 'random_state'):
            model_instance.random_state = seed
        model_instance.fit(X, y)
        score = None
        if hasattr(model_instance, 'score') and y is not None:
            try:
                score = model_instance.score(X, y)
            except Exception:
                pass
        return {'model': model_instance, 'score': score}

    use_matrix = matrix is not None and len(matrix) > 0
    multi_sample = n_samples and n_samples > 1

    if not use_matrix and not multi_sample:
        if isinstance(model, str):
            model_instance = _get_model_instance(model, **kwargs)
        elif hasattr(model, 'fit'):
            model_instance = _clone(model)
        else:
            raise ValueError(f"Invalid model: {model}")

        result = _fit_single(model_instance, X, y)
        return {
            'model': result['model'],
            'models': [result['model']],
            'scores': [result['score']] if result['score'] is not None else None
        }

    combos = []
    if use_matrix:
        keys = list(matrix.keys())
        values = [matrix[k] if isinstance(matrix[k], list) else [matrix[k]] for k in keys]
        for combo_values in itertools.product(*values):
            combo = dict(zip(keys, combo_values))
            combos.append(combo)
    else:
        combos = [{}]

    all_tasks = []
    for combo in combos:
        for sample_idx in range(max(1, n_samples)):
            all_tasks.append((combo, sample_idx))

    results = []
    if parallel and len(all_tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(all_tasks))) as executor:
            futures = {}
            for combo, sample_idx in all_tasks:
                merged_kwargs = {**kwargs, **combo}
                if isinstance(model, str):
                    model_instance = _get_model_instance(model, **merged_kwargs)
                else:
                    model_instance = _clone(model)
                    for k, v in merged_kwargs.items():
                        if hasattr(model_instance, k):
                            setattr(model_instance, k, v)

                future = executor.submit(_fit_single, model_instance, X, y, sample_idx)
                futures[future] = (combo, sample_idx)

            # in the order of the tasks, not the one in which the fits end
            for future, (combo, sample_idx) in futures.items():
                try:
                    result = future.result()
                    result['params'] = combo
                    result['sample_index'] = sample_idx
                    results.append(result)
                except Exception as e:
                    results.append({'error': str(e), 'params': combo, 'sample_index': sample_idx})
    else:
        for combo, sample_idx in all_tasks:
            merged_kwargs = {**kwargs, **combo}
            if isinstance(model, str):
                model_instance = _get_model_instance(model, **merged_kwargs)
            else:
                model_instance = _clone(model)
                for k, v in merged_kwargs.items():
                    if hasattr(model_instance, k):
                        setattr(model_instance, k, v)

            try:
                result = _fit_single(model_instance, X, y, sample_idx)
                result['params'] = combo
                result['sample_index'] = sample_idx
                results.append(result)
            except Exception as e:
                results.append({'error': str(e), 'params': combo, 'sample_index': sample_idx})

    models = [r['model'] for r in results if 'model' in r]
    scores = [r['score'] for r in results if 'score' in r and r['score'] is not None]

    return {
        'model': models[0] if models else None,
        'models': models,
        'scores': scores if scores else None,
        'results': results
    }

def predict_model(
    X: Any,
    model: Any,
    n_samples: int = 1,
    matrix: Optional[Dict[str, List[Any]]] = None,
    parallel: bool = True,
    method: str = "predict",
    **kwargs
) -> Dict[str, Any]:
    """
    Make predictions with ML model(s).

    Args:
        X: Input features
        model: Fitted model or list of models
        n_samples: Number of prediction samples (for probabilistic models)
        matrix: Not typically used for prediction
        parallel: Whether to parallelize
        method: 'predict', 'predict_proba', 'transform'
        **kwargs: Additional prediction params

    Returns:
        Dict with:
            - 'predictions': Predictions from first/main model
            - 'all_predictions': All predictions (if multiple models)
    """
    models = model if isinstance(model, list) else [model]

    def _predict_single(m, method_name):
        if hasattr(m, method_name):
            pred_fn = getattr(m, method_name)
            return pred_fn(X, **kwargs)
        elif method_name == "predict_proba" and hasattr(m, "predict"):
            return m.predict(X, **kwargs)
        else:
            raise ValueError(f"Model has no {method_name} method")

    results = []
    if parallel and len(models) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(models))) as executor:
            futures = {executor.submit(_predict_single, m, method): i for i, m in enumerate(models)}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    pred = future.result()
                    results.append((idx, pred))
                except Exception as e:
                    results.append((idx, f"Error: {e}"))

        results.sort(key=lambda x: x[0])
        predictions = [r[1] for r in results]
    else:
        predictions = [_predict_single(m, method) for m in models]

    return {
        'predictions': predictions[0] if predictions else None,
        'all_predictions': predictions
    }

def score_model(
    X: Any,
    y: Any,
    model: Any,
    metrics: List[str] = None,
    parallel: bool = True
) -> Dict[str, Any]:
    """
    Score model(s) on test data.

    Args:
        X: Test features
        y: Test targets
        model: Fitted model or list of models
        metrics: List of metric names ('accuracy', 'f1', 'mse', 'r2', etc.)
        parallel: Whether to parallelize

    Returns:
        Dict with scores for each metric
    """
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        mean_squared_error, mean_absolute_error, r2_score
    )

    metric_funcs = {
        'accuracy': accuracy_score,
        'f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='weighted'),
        'precision': lambda y_true, y_pred: precision_score(y_true, y_pred, average='weighted'),
        'recall': lambda y_true, y_pred: recall_score(y_true, y_pred, average='weighted'),
        'mse': mean_squared_error,
        'mae': mean_absolute_error,
        'r2': r2_score,
    }

    if metrics is None:
        metrics = ['accuracy']

    models = model if isinstance(model, list) else [model]

    all_scores = []
    for m in models:
        preds = m.predict(X)
        model_scores = {}
        for metric_name in metrics:
            if metric_name in metric_funcs:
                try:
                    model_scores[metric_name] = metric_funcs[metric_name](y, preds)
                except Exception:
                    model_scores[metric_name] = None
        all_scores.append(model_scores)

    return {
        'scores': all_scores[0] if len(all_scores) == 1 else all_scores,
        'all_scores': all_scores
    }

def fit_torch(
    model: Any,
    train_loader: Any,
    epochs: int = 10,
    optimizer: str = "Adam",
    lr: float = 0.001,
    criterion: str = "CrossEntropyLoss",
    device: str = "cpu",
    val_loader: Any = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Train PyTorch model.

    Args:
        model: nn.Module instance
        train_loader: DataLoader for training
        epochs: Number of training epochs
        optimizer: Optimizer name
        lr: Learning rate
        criterion: Loss function name
        device: Device to train on
        val_loader: Optional validation DataLoader

    Returns:
        Dict with trained model and training history
    """
    if not _is_available('torch'):
        raise ImportError("PyTorch required. Install with: pip install torch")
    torch = _require('torch')
    nn = _require('torch.nn')

    model = model.to(device)

    opt_class = getattr(torch.optim, optimizer)
    opt = opt_class(model.parameters(), lr=lr)

    crit_class = getattr(nn, criterion)
    crit = crit_class()

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            if isinstance(batch, (list, tuple)):
                inputs, targets = batch[0].to(device), batch[1].to(device)
            else:
                inputs = batch.to(device)
                targets = None

            opt.zero_grad()
            outputs = model(inputs)

            if targets is not None:
                loss = crit(outputs, targets)
            else:
                loss = outputs

            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        history['train_loss'].append(epoch_loss / len(train_loader))

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)):
                        inputs, targets = batch[0].to(device), batch[1].to(device)
                    else:
                        inputs = batch.to(device)
                        targets = None

                    outputs = model(inputs)
                    if targets is not None:
                        loss = crit(outputs, targets)
                        val_loss += loss.item()

            history['val_loss'].append(val_loss / len(val_loader))

    return {
        'model': model,
        'history': history,
        'final_train_loss': history['train_loss'][-1] if history['train_loss'] else None,
        'final_val_loss': history['val_loss'][-1] if history['val_loss'] else None
    }

def forward_torch(
    model: Any,
    inputs: Any,
    device: str = "cpu",
    grad: bool = False
) -> Dict[str, Any]:
    """
    Run forward pass on PyTorch model.

    Args:
        model: nn.Module instance
        inputs: Input tensor or batch
        device: Device to run on
        grad: Whether to compute gradients

    Returns:
        Dict with outputs
    """
    if not _is_available('torch'):
        raise ImportError("PyTorch required. Install with: pip install torch")
    torch = _require('torch')

    model = model.to(device)
    model.eval()

    if hasattr(inputs, 'to'):
        inputs = inputs.to(device)

    if grad:
        outputs = model(inputs)
    else:
        with torch.no_grad():
            outputs = model(inputs)

    return {
        'outputs': outputs,
        'output_numpy': outputs.cpu().numpy() if hasattr(outputs, 'cpu') else outputs
    }

def fit_timeseries(
    series: Any,
    method: str = "arima",
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Fit time series model.

    Args:
        series: Time series data (array-like)
        method: 'arima', 'sarima', 'exp_smoothing', 'prophet'
        order: ARIMA order (p, d, q)
        seasonal_order: Seasonal order (P, D, Q, s) for SARIMA
        **kwargs: Additional model params

    Returns:
        Dict with fitted model and diagnostics
    """
    if method.lower() in ('arima', 'sarima'):
        if not _is_available('statsmodels'):
            raise ImportError("statsmodels required. Install with: pip install statsmodels")

        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        if method.lower() == 'sarima' and seasonal_order:
            model = SARIMAX(series, order=order, seasonal_order=seasonal_order, **kwargs)
        else:
            model = ARIMA(series, order=order, **kwargs)

        fitted = model.fit()

        return {
            'model': fitted,
            'aic': fitted.aic,
            'bic': fitted.bic,
            'summary': str(fitted.summary())
        }

    elif method.lower() == 'exp_smoothing':
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        model = ExponentialSmoothing(series, **kwargs)
        fitted = model.fit()

        return {
            'model': fitted,
            'aic': fitted.aic,
            'sse': fitted.sse
        }

    else:
        raise ValueError(f"Unknown time series method: {method}")

def forecast_timeseries(
    model: Any,
    horizon: int,
    **kwargs
) -> Dict[str, Any]:
    """
    Generate forecasts from fitted time series model.

    Args:
        model: Fitted time series model
        horizon: Number of periods to forecast
        **kwargs: Additional forecast params

    Returns:
        Dict with forecasts and confidence intervals
    """
    if hasattr(model, 'forecast'):
        forecast = model.forecast(steps=horizon, **kwargs)
    elif hasattr(model, 'predict'):
        forecast = model.predict(start=len(model.data.endog), end=len(model.data.endog) + horizon - 1)
    else:
        raise ValueError("Model has no forecast or predict method")

    result = {'forecast': forecast}

    if hasattr(model, 'get_forecast'):
        fc = model.get_forecast(steps=horizon)
        result['conf_int'] = fc.conf_int()
        result['forecast_mean'] = fc.predicted_mean

    return result

def ensemble_predict(
    X: Any,
    models: List[Any],
    method: str = "vote",
    weights: List[float] = None,
    stack_model: Any = None,
    meta_model: Any = None,
    meta_X: Any = None,
    meta_y: Any = None,
    average_proba: bool = None
) -> Dict[str, Any]:
    """
    Ensemble predictions from multiple models.

    Args:
        X: Input features
        models: List of fitted models
        method: 'vote', 'average', 'weighted', 'stack'
            - 'vote': majority vote (classification); falls back to the
              mean for numeric predictions
            - 'average': simple mean of model predictions
            - 'weighted': weighted sum; pass ``weights`` (normalized)
            - 'stack': stacked generalization. A meta-learner is trained on
              the models' predictions. Requires ``meta_X``/``meta_y`` (or
              ``stack_model``/``meta_model`` already fitted).
        weights: Model weights for weighted averaging. Normalized to sum to 1.
        stack_model: Optional fitted meta-model for stacking
        meta_model: Alias for stack_model
        meta_X: Features used to train the meta-model (stacking)
        meta_y: Targets used to train the meta-model (stacking)
        average_proba: For 'average'/'weighted', average class probabilities
            (when every model exposes predict_proba) and argmax them, instead
            of averaging raw class predictions. Auto-detected by default for
            classification models.

    Returns:
        Dict with:
            - 'predictions': the ensemble predictions
            - 'individual_predictions': 2D array of each model's predictions
            - 'method': the method used
            - 'weights': normalized weights used (weighted method)
            - 'meta_model': the meta-learner (stack method)
            - 'probabilities': averaged class probabilities (average/weighted)
            - 'proba_averaged': True if probabilities were averaged
    """
    if not models:
        raise ValueError("No models provided for ensembling.")

    all_preds = []
    for m in models:
        pred = m.predict(X)
        all_preds.append(np.atleast_1d(np.asarray(pred)))

    all_preds = np.array(all_preds)

    # For classification models, 'average'/'weighted' can average probabilities
    # (the standard approach) instead of averaging raw class labels.
    use_proba = False
    if average_proba is not None:
        use_proba = average_proba
    elif method in ("average", "weighted"):
        try:
            # Only average probabilities when every model can produce them.
            probas_check = [m.predict_proba(X) for m in models]
            probas_check = np.array(probas_check)
            if probas_check.ndim == 3 and probas_check.shape[-1] > 1:
                use_proba = True
        except Exception:
            use_proba = False

    if not use_proba and method in ("average", "weighted"):
        # Without predict_proba, averaging raw class labels is not meaningful
        # for classification. Fall back to majority vote and say so.
        try:
            from sklearn.base import is_classifier
            if any(is_classifier(m) for m in models):
                from scipy import stats
                ensemble_pred, _ = stats.mode(all_preds, axis=0)
                ensemble_pred = np.array(ensemble_pred.flatten())
                return {
                    'predictions': ensemble_pred,
                    'individual_predictions': all_preds,
                    'method': 'vote',
                    'fallback_from': method,
                    'proba_averaged': False,
                }
        except Exception:
            pass

    if use_proba:
        probas = np.array([m.predict_proba(X) for m in models])
        if weights is not None:
            weights_arr = np.array(weights, dtype=float).reshape(-1, 1, 1)
            total = weights_arr.sum()
            if total <= 0:
                raise ValueError("Weights must sum to a positive value.")
            weights_arr = weights_arr / total
        else:
            weights_arr = np.array([1.0 / len(models)] * len(models)).reshape(-1, 1, 1)
        proba_sum = np.sum(probas * weights_arr, axis=0)
        ensemble_pred = np.argmax(proba_sum, axis=1)
        # Map argmax back to the original class labels when they are not 0..k-1
        try:
            classes = models[0].classes_
            if len(classes) == proba_sum.shape[1]:
                ensemble_pred = classes[ensemble_pred]
        except Exception:
            pass
        result = {
            'predictions': ensemble_pred,
            'individual_predictions': all_preds,
            'method': method,
            'probabilities': proba_sum,
            'proba_averaged': True,
        }
        if method == "weighted":
            result['weights'] = weights_arr.reshape(-1).tolist()
        return result

    if method == "vote":
        from scipy import stats
        try:
            ensemble_pred, _ = stats.mode(all_preds, axis=0)
            ensemble_pred = np.array(ensemble_pred.flatten())
            # Majority vote is meaningful for few discrete classes. If the
            # predictions look continuous (many unique values), fall back to
            # the mean instead of picking a bogus mode.
            flat = np.concatenate([np.atleast_1d(p).ravel() for p in all_preds])
            n_unique = len(np.unique(flat))
            if n_unique > max(10, flat.size // 5):
                ensemble_pred = np.mean(all_preds, axis=0)
        except Exception:
            ensemble_pred = np.mean(all_preds, axis=0)

    elif method == "average":
        ensemble_pred = np.mean(all_preds, axis=0)

    elif method == "weighted":
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        weights = np.array(weights, dtype=float).reshape(-1, 1)
        total = weights.sum()
        if total <= 0:
            raise ValueError("Weights must sum to a positive value.")
        weights = weights / total
        ensemble_pred = np.sum(all_preds * weights, axis=0)

    elif method == "stack":
        meta = stack_model or meta_model
        if meta is None:
            if meta_X is None or meta_y is None:
                raise ValueError(
                    "Stacking requires meta_X and meta_y to train the meta-model, "
                    "or a fitted stack_model/meta_model."
                )
            # Train meta-model on base-model predictions. Note: meta_X/meta_y
            # should ideally be out-of-fold predictions (e.g. from cross-validation)
            # to avoid in-sample overfitting of the meta-learner.
            meta_preds = np.array([m.predict(meta_X) for m in models]).T
            from sklearn.linear_model import LogisticRegression
            meta = meta_model or LogisticRegression()
            meta.fit(meta_preds, meta_y)
        meta_preds_X = np.array([m.predict(X) for m in models]).T
        ensemble_pred = np.array(meta.predict(meta_preds_X))

    else:
        raise ValueError(f"Unknown ensemble method: {method}. "
                         "Use 'vote', 'average', 'weighted', or 'stack'.")

    result = {
        'predictions': ensemble_pred,
        'individual_predictions': all_preds,
        'method': method
    }

    if method == "weighted":
        result['weights'] = (weights.reshape(-1).tolist()
                             if weights is not None else None)
    elif method == "stack":
        result['meta_model'] = meta if 'meta' in locals() else (stack_model or meta_model)

    return result

def cross_validate(
    X: Any,
    y: Any,
    model: Union[str, Any],
    cv: int = 5,
    metrics: List[str] = None,
    parallel: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Cross-validate model.

    Args:
        X: Features
        y: Targets
        model: Model name or instance
        cv: Number of folds
        metrics: Metrics to compute
        parallel: Parallelize folds
        **kwargs: Model hyperparameters

    Returns:
        Dict with CV scores
    """
    from sklearn.model_selection import cross_val_score, KFold

    if isinstance(model, str):
        model_instance = _get_model_instance(model, **kwargs)
    else:
        model_instance = model

    if metrics is None:
        metrics = ['accuracy']

    results = {}
    for metric in metrics:
        scoring = metric if metric in ['accuracy', 'f1', 'precision', 'recall', 'r2', 'neg_mean_squared_error'] else None
        if scoring:
            scores = cross_val_score(model_instance, X, y, cv=cv, scoring=scoring)
            results[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores.tolist()
            }

    return results

def serialize_model(model: Any, path: str, format: str = "joblib") -> None:
    """
    Serialize model to file.

    Args:
        model: The model to serialize
        path: File path to write to (required)
        format: Serialization format - "joblib" (default, pickle-based) or
            "safetensors" (PyTorch state_dict only)

    Raises:
        ImportError: If required library is not installed
        ValueError: If format is not supported for the model type

    Note:
        "joblib" uses joblib.dump, which pickles the model. Load a ".joblib"
        file back with deserialize_model(..., trust_source=True) only from a
        source you trust; see deserialize_model for why.
    """
    if format == "safetensors":
        from safetensors.torch import save_file
        if hasattr(model, 'state_dict'):
            save_file(model.state_dict(), path)
        else:
            raise ValueError("safetensors format requires model with state_dict (PyTorch)")
    elif format == "joblib":
        import joblib
        joblib.dump(model, path)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'joblib' or 'safetensors'.")

def deserialize_model(path: str, format: str = "auto", trust_source: bool = False) -> Any:
    """
    Deserialize model from file.

    Args:
        path: File path to load from
        format: "auto" (detect from extension), "joblib", or "safetensors"
        trust_source: Must be True to load a "joblib" file. joblib.load is a
            thin wrapper over pickle.load and can execute arbitrary Python
            code embedded in the file (per joblib's own docs: "joblib.load
            relies on the pickle module and can therefore execute arbitrary
            Python code. It should therefore never be used to load files
            from untrusted sources."). Only pass trust_source=True for a file
            you produced yourself or otherwise trust. "safetensors" carries
            no such risk and does not need the flag.

    Returns:
        The deserialized model

    Raises:
        ImportError: If required library is not installed
        ValueError: If format cannot be determined, or a "joblib" file is
            loaded without trust_source=True
    """
    if format == "auto":
        if path.endswith('.safetensors'):
            format = "safetensors"
        elif path.endswith('.joblib'):
            format = "joblib"
        else:
            raise ValueError(f"Cannot auto-detect format for {path}. Use .joblib or .safetensors extension, or specify format explicitly.")

    if format == "safetensors":
        from safetensors.torch import load_file
        return load_file(path)
    elif format == "joblib":
        if not trust_source:
            raise ValueError(
                """Refusing to load a 'joblib' file without trust_source=True:
                joblib.load executes arbitrary Python code embedded in the
                file. Pass deserialize_model(path, trust_source=True) only
                after confirming you trust the source, or re-save the model
                with format='safetensors' if it doesn't need trust."""
            )
        import joblib
        return joblib.load(path)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'joblib' or 'safetensors'.")

def get_model_params(model: Any) -> Dict[str, Any]:
    """Get model hyperparameters"""
    if hasattr(model, 'get_params'):
        return model.get_params()
    elif hasattr(model, 'state_dict'):
        return {'type': 'torch', 'params': list(model.state_dict().keys())}
    else:
        return {}

def set_model_params(model: Any, params: Dict[str, Any]) -> Any:
    """Set model hyperparameters"""
    if hasattr(model, 'set_params'):
        return model.set_params(**params)
    else:
        for k, v in params.items():
            if hasattr(model, k):
                setattr(model, k, v)
        return model
