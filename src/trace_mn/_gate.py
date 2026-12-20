from decimal import Context, Decimal, localcontext
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike


def _radius(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("radius must be a finite number in [0, 1]")
    return float(value)


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    result = array.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


def _worst_ratio(center, transform):
    quadratic = np.einsum("ngp,ngq->npq", transform, transform)
    linear = np.einsum("ngp,ng->np", transform, center)
    eigenvalues, basis = np.linalg.eigh(quadratic)
    coefficients = np.einsum("npj,np->nj", basis, linear)
    top = np.maximum(0.0, eigenvalues[:, -1])
    gaps = top[:, None] - eigenvalues
    low = np.zeros_like(top)
    high = np.linalg.norm(coefficients, axis=1)

    def solution(offset):
        divisor = gaps + offset[:, None]
        return np.divide(coefficients, divisor, out=np.zeros_like(coefficients), where=divisor > 0)

    for _ in range(42):
        mid = 0.5 * (low + high)
        vector = solution(mid)
        outside = np.sum(vector * vector, axis=1) > 1.0
        low = np.where(outside, mid, low)
        high = np.where(outside, high, mid)
    dual = top + high + np.sum(coefficients * solution(high), axis=1)
    return np.sum(center * center, axis=1) + dual


def _near_boundary(h, moments, radius):
    with localcontext(Context(prec=80)):
        values = [Decimal.from_float(float(v)) for v in h]
        rho = Decimal.from_float(radius)
        tilt = [[rho * Decimal.from_float(float(v)) for v in row] for row in moments]
        total = sum(values)
        slope = [sum(column) for column in zip(*tilt, strict=True)]
        gap = total * total - sum(v * v for v in slope)
        if gap <= 0:
            return 0.0
        beta = [v / total for v in slope]
        root = gap.sqrt() / abs(total)
        center = []
        transform = []
        for value, row in zip(values, tilt, strict=True):
            dot = sum(a * b for a, b in zip(row, slope, strict=True))
            c = (value * total - dot) / gap
            if abs(c) >= 1:
                return 0.0
            share = value / total
            axis = [
                (a / total - share * b) / root + (share - c) * b / (1 + root)
                for a, b in zip(row, beta, strict=True)
            ]
            if any(abs(v) >= 1 for v in axis):
                return 0.0
            center.append(float(c))
            transform.append([float(v) for v in axis])
    worst = _worst_ratio(np.array([center]), np.array([transform]))[0]
    return max(0.0, 1.0 - float(worst))


def _gate(h, moments, radius):
    result = np.zeros(len(h))
    if h.shape[1] == 1:
        return result
    peak = np.max(np.abs(h), axis=1)
    if radius:
        peak = np.maximum(peak, radius * np.max(np.abs(moments), axis=(1, 2)))
    peak = np.where(peak > 0.0, peak, 1.0)
    shifts = np.ldexp(np.ones_like(peak), np.clip(np.frexp(peak)[1] - 1, -1022, 1023))
    scaled = h / shifts[:, None]
    total = scaled.sum(axis=1)
    keep = total * total > np.sum(scaled * scaled, axis=1)
    if radius:
        tilt = radius * moments / shifts[:, None, None]
        slope = tilt.sum(axis=1)
        magnitude = np.abs(total)
        keep &= np.max(np.abs(tilt), axis=(1, 2)) < 2 * magnitude
        margin = magnitude - np.linalg.norm(slope, axis=1)
        boundary = keep & (np.abs(margin) <= 1e-4 * magnitude)
        for index in np.flatnonzero(boundary):
            result[index] = _near_boundary(h[index], moments[index], radius)
        keep &= (margin > 0) & ~boundary
    if not keep.any():
        return result
    shares = scaled[keep] / total[keep, None]
    nominal = 1.0 - np.sum(shares * shares, axis=1)
    if not radius:
        result[keep] = np.maximum(0.0, nominal)
        return result
    beta = slope[keep] / total[keep, None]
    theta = np.maximum(1.0 - np.sum(beta * beta, axis=1), np.finfo(float).eps)
    jacobian = tilt[keep] / total[keep, None, None] - shares[:, :, None] * beta[:, None, :]
    projected = np.einsum("ngp,np->ng", jacobian, beta)
    center = shares - projected / theta[:, None]
    root = np.sqrt(theta)
    transform = jacobian / root[:, None, None]
    transform += projected[:, :, None] * beta[:, None, :] / (theta * (1 + root))[:, None, None]
    possible = np.sum(center * center, axis=1) < 1.0
    possible &= np.max(np.abs(transform), axis=(1, 2)) < 1.0
    indices = np.flatnonzero(keep)[possible]
    if len(indices):
        worst = _worst_ratio(center[possible], transform[possible])
        result[indices] = np.maximum(0.0, np.minimum(nominal[possible], 1.0 - worst))
    return result


def replication_gate(h: ArrayLike, M: ArrayLike, radius: float = 0.5) -> float | np.ndarray:
    radius = _radius(radius)
    sums = _real_array(h, "h")
    moments = _real_array(M, "M")
    single = sums.ndim == 1
    if sums.ndim not in (1, 2) or not sums.size:
        raise ValueError("h must have shape (groups,) or (queries, groups)")
    if moments.shape != (*sums.shape, 4):
        raise ValueError("M must have the shape of h followed by four chemical coordinates")
    if single:
        return float(_gate(sums[None, :], moments[None, :, :], radius)[0])
    return _gate(sums, moments, radius)
