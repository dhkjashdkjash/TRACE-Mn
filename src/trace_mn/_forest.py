from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor


def forest_matrix(frame, fraction):
    matrix = frame.to_numpy(dtype=np.float64, copy=True)
    if fraction != "regional":
        matrix[:, 0] = np.log1p(matrix[:, 0])
    if np.any(np.abs(matrix) > np.finfo(np.float32).max):
        raise ValueError("A measurement exceeds the numeric range of the forest")
    return matrix


def _leaves(model, matrix, offsets):
    trees = len(model.estimators_)
    nodes = model.apply(matrix) + offsets[:-1]
    indptr = np.arange(0, nodes.size + 1, trees)
    return sparse.csr_matrix(
        (np.ones(nodes.size), nodes.ravel(), indptr), shape=(len(matrix), offsets[-1])
    )


@dataclass(frozen=True)
class Neighbourhood:
    model: ExtraTreesRegressor
    offsets: np.ndarray
    leaf_weights: np.ndarray
    members: sparse.csr_matrix

    @classmethod
    def fit(cls, matrix, target, seed, n_jobs):
        forest = ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=5,
            max_features=1.0,
            bootstrap=False,
            n_jobs=n_jobs,
            random_state=seed,
        ).fit(matrix, target)
        offsets = np.cumsum([0] + [tree.tree_.node_count for tree in forest.estimators_])
        membership = _leaves(forest, matrix, offsets)
        counts = np.bincount(membership.indices, minlength=offsets[-1])
        weights = np.divide(
            1.0 / len(forest.estimators_),
            counts,
            out=np.zeros(len(counts), dtype=float),
            where=counts > 0,
        )
        return cls(forest, offsets, weights, membership.T.tocsr())

    def kernel(self, matrix):
        query = _leaves(self.model, matrix, self.offsets)
        query.data *= self.leaf_weights[query.indices]
        kernel = (query @ self.members).tocsr()
        if not np.allclose(np.asarray(kernel.sum(axis=1)).ravel(), 1, rtol=1e-11, atol=1e-11):
            raise ArithmeticError("The forest weights do not sum to one")
        return kernel


def _distance(source, query, fraction, rows, cols, squared_norm):
    if fraction == "regional":
        return 4.0 * squared_norm, np.ones(len(query.reference))
    displacement = source.distance_space[cols] - query.distance_space[rows]
    context = displacement[:, -2:]
    d1 = np.einsum("ij,ij->i", displacement, displacement)
    d2 = np.einsum("ij,ij->i", context, context)
    mix = query.mixing[rows]
    if fraction == "total":
        return 2.0 * (1.0 - mix) * d1 + 4.0 * mix * d2, np.ones(len(query.reference))
    return 2.0 * (1.0 - mix) * d1 + mix * d2, (1.0 + query.mixing) / 2.0


def _local_weights(kernel, rows, distances, eta):
    best = np.full(kernel.shape[0], np.inf)
    np.minimum.at(best, rows, distances)
    unscaled = kernel.data * np.exp(best[rows] - distances)
    denominator = np.bincount(rows, weights=unscaled, minlength=len(best))
    if not (denominator > 0).all():
        raise ArithmeticError("Invalid chemical distance or leaf support")
    mass = np.exp((np.log(denominator) - best) * (1.0 - eta))
    weights = unscaled / denominator[rows] * mass[rows]
    return weights, mass


def group_moments(kernel, source, query, fraction, residual, codes, n_groups):
    size = kernel.shape[0]
    rows = np.repeat(np.arange(size), np.diff(kernel.indptr))
    cols = kernel.indices
    delta = source.coordinates[cols] - query.coordinates[rows]
    norm = np.einsum("ij,ij->i", delta, delta)
    distance, eta = _distance(source, query, fraction, rows, cols, norm)
    weights, mass = _local_weights(kernel, rows, distance, eta)
    scores = weights * residual[cols]
    directed = scores / np.sqrt(1.0 + norm)
    bins = rows * n_groups + codes[cols]

    def aggregate(values):
        return np.bincount(bins, weights=values, minlength=size * n_groups).reshape(size, n_groups)

    h = aggregate(scores)
    moments = np.stack([aggregate(directed * coord) for coord in delta.T], axis=2)
    return h, moments, mass
