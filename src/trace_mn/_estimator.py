from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._chemistry import Chemistry, decode, encode, residuals, seasonal_fit
from ._forest import Neighbourhood, forest_matrix, group_moments
from ._gate import _gate, _radius
from ._inputs import feature_names, features, response, source_groups


@dataclass(frozen=True)
class _Fit:
    names: tuple
    fraction: str
    seeds: tuple
    medians: pd.Series
    season: tuple | None
    scale: float
    chemistry: Chemistry
    residual: np.ndarray
    codes: np.ndarray
    n_groups: int
    forests: tuple


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _seeds(values):
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError("seeds must be a nonempty tuple or list of integers")
    seeds = tuple(_integer(value, "seed") for value in values)
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("Use distinct seeds from 0 through 2**32 - 1")
    return seeds


def _batch_size(value):
    size = _integer(value, "batch_size")
    if size < 1:
        raise ValueError("batch_size must be positive")
    return size


def _estimate(fit, query, matrix, forest, radius, detailed):
    kernel = forest.kernel(matrix)
    h, moments, mass = group_moments(
        kernel, fit.chemistry, query, fit.fraction, fit.residual, fit.codes, fit.n_groups
    )
    raw = h.sum(axis=1)
    gate = _gate(h, moments, radius)
    reference = query.reference
    prediction = decode(fit.fraction, reference, raw * gate)
    if not detailed:
        return prediction
    zero_radius = _gate(h, moments, 0.0) if radius else gate
    return {
        "prediction": prediction,
        "reference": reference,
        "forest": forest.model.predict(matrix),
        "full_transfer": decode(fit.fraction, reference, raw),
        "fixed_quarter": decode(fit.fraction, reference, 0.25 * raw),
        "zero_radius": decode(fit.fraction, reference, zero_radius * raw),
        "gate": gate,
        "gate_zero": zero_radius,
        "residual": raw,
        "transferred": raw * gate,
        "mass": mass,
    }


class TraceMnRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        fraction: Literal["total", "dissolved", "regional"],
        *,
        include_depth: bool = False,
        radius: float = 0.5,
        seeds: tuple[int, ...] | list[int] = (7, 23, 41),
        batch_size: int = 256,
        n_jobs: int = 1,
    ) -> None:
        self.fraction = fraction
        self.include_depth = include_depth
        self.radius = radius
        self.seeds = seeds
        self.batch_size = batch_size
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: ArrayLike, groups: ArrayLike) -> "TraceMnRegressor":
        names = feature_names(self.fraction, self.include_depth)
        seeds = _seeds(self.seeds)
        _radius(self.radius)
        _batch_size(self.batch_size)
        n_jobs = _integer(self.n_jobs, "n_jobs")
        if n_jobs == 0:
            raise ValueError("n_jobs cannot be zero")
        frame = features(X, names)
        target = response(y, X.index)
        codes, count = source_groups(groups, X.index)
        medians = frame.median().fillna(0.0)
        frame = frame.fillna(medians)
        matrix = forest_matrix(frame, self.fraction)
        season = None if self.fraction == "regional" else seasonal_fit(frame)
        source, scale = encode(frame, self.fraction, medians, season, target=target)
        residual = residuals(self.fraction, source.reference, target)
        if not np.isfinite(residual).all():
            raise ValueError("Nonfinite source residuals. Check measurement units.")
        forests = tuple(Neighbourhood.fit(matrix, target, seed, n_jobs) for seed in seeds)
        self._fit_ = _Fit(
            names,
            self.fraction,
            seeds,
            medians,
            season,
            scale,
            source,
            residual,
            codes,
            count,
            forests,
        )
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.forest_features_ = names
        self.n_groups_ = count
        self.scale_ = scale
        return self

    def _run(self, X, detailed, per_seed):
        check_is_fitted(self, "_fit_")
        fit = self._fit_
        if (
            self.fraction != fit.fraction
            or feature_names(self.fraction, self.include_depth) != fit.names
            or _seeds(self.seeds) != fit.seeds
        ):
            raise ValueError("Refit after changing fraction, include_depth or seeds")
        radius = _radius(self.radius)
        batch_size = _batch_size(self.batch_size)
        frame = features(X, fit.names).fillna(fit.medians)
        pieces = []
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start : start + batch_size]
            matrix = forest_matrix(batch, fit.fraction)
            query, _ = encode(batch, fit.fraction, fit.medians, fit.season, scale=fit.scale)
            results = [
                _estimate(fit, query, matrix, forest, radius, detailed) for forest in fit.forests
            ]
            if detailed:
                for item in results:
                    if any(not np.isfinite(values).all() for values in item.values()):
                        raise ArithmeticError("Nonfinite model output. Check measurement units.")
                output = {
                    key: np.stack([item[key] for item in results], axis=1) for key in results[0]
                }
                index = X.index[start : start + len(batch)]
                if per_seed:
                    part = pd.DataFrame(
                        {k: v.ravel() for k, v in output.items()},
                        index=index.repeat(len(fit.seeds)),
                    )
                    part.insert(0, "seed", np.tile(fit.seeds, len(batch)))
                else:
                    part = pd.DataFrame({k: v.mean(axis=1) for k, v in output.items()}, index=index)
            else:
                part = np.mean(results, axis=0)
                if not np.isfinite(part).all():
                    raise ArithmeticError("Nonfinite predictions. Check measurement units.")
            pieces.append(part)
        return pd.concat(pieces, axis=0) if detailed else np.concatenate(pieces)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._run(X, False, False)

    def predict_components(self, X: pd.DataFrame, *, per_seed: bool = False) -> pd.DataFrame:
        if not isinstance(per_seed, bool):
            raise TypeError("per_seed must be a boolean")
        return self._run(X, True, per_seed)
