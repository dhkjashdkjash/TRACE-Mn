from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge


@dataclass(frozen=True)
class Chemistry:
    reference: np.ndarray
    coordinates: np.ndarray
    distance_space: np.ndarray
    mixing: np.ndarray | None


def seasonal_fit(source):
    oxygen = source["DO"].to_numpy()
    design = source[["cos", "sin"]].to_numpy()
    weights = np.ones(len(source))
    for _ in range(4):
        harmonic = Ridge(alpha=0.01 * len(source)).fit(design, oxygen, sample_weight=weights)
        fitted = harmonic.predict(design)
        weights = np.minimum(1.0, 2.0 / np.maximum(np.abs(oxygen - fitted), 1e-8))
    return harmonic, fitted.mean()


def _oxygen_solubility(temperature):
    inverse = 1.0 / (273.15 + np.clip(temperature, 0.0, 40.0))
    return np.exp(
        -139.34411
        + inverse
        * (
            157570.1
            + inverse * (-66423080.0 + inverse * (12438000000.0 - 862194900000.0 * inverse))
        )
    )


def _international(frame, fraction, season):
    iron, oxygen, ph, conductance, temperature = (
        frame[name].to_numpy() for name in ("Fe", "DO", "pH", "EC", "Tw")
    )
    harmonic, center = season
    shift = 0.5 * (harmonic.predict(frame[["cos", "sin"]].to_numpy()) - center)
    x = np.log((iron + 0.01) / 0.11)
    u = np.arcsinh((oxygen - shift) / 2.0)
    u0 = np.arcsinh(4.0)
    r = expit(2.0 * (u - np.log(6.0)))
    r0 = expit(2.0 * (u0 - np.log(6.0)))
    redox = 4.0 * r * (1.0 - r)
    acidic = expit(3.0 * (ph - 6.0))
    alkaline = expit(3.0 * (ph - 7.5))
    window = acidic * expit(3.0 * (7.5 - ph))
    affinity = np.tanh(np.log1p(iron / 0.5))
    peak = 1.5 * np.sqrt(3.0) * np.sqrt(r) * (1.0 - r)
    joint = window * affinity * peak
    warm = expit((temperature - 16.0) / 4.0)
    total = fraction == "total"
    iron_term = 0.5 * x + 0.25 * r * (x / (1 + (x / 4.0) ** 4) ** 0.25)
    oxygen_term = u0 - u + 0.25 * (r0 - r) * (1.0 + np.tanh(1.5 * (ph - 7.0)))
    surface = (1.0 if total else 0.75) * joint + redox * (
        float(total) + np.tanh(np.log1p(iron))
    ) / 8
    ratio = (conductance + 1.0) / 401.0
    ionic = (1.0 + r) * np.tanh(0.5 * np.log(ratio)) / 4.0
    if total:
        ionic += 0.25 * np.tanh((temperature - 12.0) / 12.0) * (1.0 - r)
    base = iron_term + oxygen_term + surface + ionic - 0.125 * np.tanh(ph - 7.5)
    adjusted = np.maximum(0.0, conductance - 350000.0 * 10.0 ** (-ph))
    acidity = expit(4.0 * np.log((1.0 + adjusted) / (401.0 if total else 501.0)))
    acidity *= (64.0 if total else 224.0) * expit(np.log(10.0) * (5.5 - ph))
    if total:
        salinity = expit(3.0 * np.log(ratio))
        shield = expit(4.0 * (ph - 7.25))
        attenuation = (
            1.125
            * iron
            / (iron + 0.5)
            * acidic
            * (np.sqrt(warm) * (1.0 - salinity) + warm * r * (1.0 - alkaline))
        )
        reversal = (
            1.75 * (iron**2 / (iron**2 + 400)) * redox * acidic * (1.0 - 2.0 * shield * salinity)
        )
    else:
        base += (u0 - u) / 8
        salinity = expit(3.0 * np.log(ratio / 1.25))
        fraction_iron = iron / (iron + 1.0)
        quarter = _oxygen_solubility(temperature) / 4.0
        low = quarter**2 / (oxygen**2 + quarter**2)
        attenuation = 0.75 * fraction_iron * (1.0 - low) + (u0 - u) / 8
        attenuation += fraction_iron * (1.0 - warm) * low * (1.0 - alkaline)
        reversal = (
            1.5
            * fraction_iron
            * acidic
            * redox
            * (4.0 * salinity * (1.0 - salinity))
            * (1.0 - 0.5 * alkaline)
        )
    return np.exp(base + reversal - attenuation) + acidity, np.column_stack((x, u, window, joint))


def _regional(frame, medians):
    def log_ratio(name, offset):
        return np.log((frame[name].to_numpy() + offset) / (medians[name] + offset))

    def bounded(name, offset):
        return np.tanh(log_ratio(name, offset))

    oxygen = frame["DO"].to_numpy()
    ph = frame["pH"].to_numpy()
    demand = frame["BOD5"].to_numpy()
    temperature = np.tanh((frame["Tw"].to_numpy() - 17.0) / 6.0)
    zinc = log_ratio("Zn", 0.01) - 0.5 * (log_ratio("Fe", 0.01) + log_ratio("Cu", 0.01))
    nutrients = bounded("TN", 0.05) - bounded("NH4", 0.05)
    v = 5.0 * np.arcsinh((demand - oxygen / 8 - 7 * medians["DO"] / 8 + 0.75) / 2)
    v += 2.0 * np.log(10.0) * (8.0 - ph) - 0.5 * temperature
    w = 2.0 * zinc - 2.0 * bounded("Cyano", 1) + log_ratio("AlkCaCO3", 5)
    w += 1.5 * temperature - bounded("EC", 400) + bounded("Chl", 1) - 0.5
    a = expit(v)
    b = expit(w + 0.5 * nutrients)
    harmonic = 2.0 * a * b / (a + b + 1e-24)
    phosphate = expit(4.0 * (bounded("PO4", 0.01) + 0.5))
    joint = harmonic * phosphate / (1.0 - harmonic + harmonic * phosphate)
    score = ((oxygen + 1.0) / 7.0) ** (-0.25) * (1.0 + 28.0 * joint)
    return score, np.column_stack((a, b, joint, zinc))


def encode(frame, fraction, medians, season, *, target=None, scale=None):
    regional = fraction == "regional"
    if regional:
        score, coordinates = _regional(frame, medians)
    else:
        score, coordinates = _international(frame, fraction, season)
    if not np.isfinite(score).all() or np.any(score <= 0):
        raise ValueError(
            "The chemical response must be finite and positive. Check measurement units."
        )
    if scale is None:
        ratio = target / score
        scale = float(np.median(ratio) if regional else np.mean(ratio**0.375) ** (1 / 0.375))
    reference = score * scale
    if not np.isfinite(reference).all():
        raise ValueError("The chemical reference is nonfinite. Check measurement units.")
    if regional:
        return Chemistry(reference, coordinates, coordinates, None), scale
    ph = frame["pH"].to_numpy()
    conductance = frame["EC"].to_numpy()
    space = np.column_stack(
        (
            coordinates[:, :2],
            ph,
            np.log(reference + 0.01),
            np.log1p(conductance),
            frame["Tw"].to_numpy() / 12.0,
        )
    )
    if fraction == "total":
        mixing = expit(np.log(10.0) * (6.0 - ph)) * expit(4.0 * np.log((conductance + 1.0) / 401.0))
    else:
        mixing = expit(2.0 * (np.log((reference + 0.01) / 0.11) - 1.0))
    return Chemistry(reference, coordinates, space, mixing), scale


def _exponents(fraction):
    if fraction == "regional":
        return 1.0, 0.0
    return (0.75 if fraction == "total" else 1.0), 0.75


def residuals(fraction, reference, target):
    if fraction == "regional":
        return target - reference
    power, gamma = _exponents(fraction)
    baseline = reference + 0.01
    return baseline ** (1.0 - gamma) * np.expm1(power * np.log((target + 0.01) / baseline)) / power


def decode(fraction, reference, correction):
    if fraction == "regional":
        return np.maximum(0.0, reference + correction)
    power, gamma = _exponents(fraction)
    baseline = reference + 0.01
    adjusted = 1.0 + power * correction * baseline ** (gamma - 1.0)
    prediction = np.maximum(0.0, baseline * np.maximum(0.0, adjusted) ** (1.0 / power) - 0.01)
    return np.where(correction == 0.0, reference, prediction)
