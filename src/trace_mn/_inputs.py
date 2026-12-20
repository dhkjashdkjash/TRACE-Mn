import warnings
from numbers import Integral, Real

import numpy as np
import pandas as pd

WATER_TYPES = ("River", "Lake", "Reservoir")
REVIEW_LIMITS = {"pH": (1, 14), "DO": (0, 25), "Tw": (-3, 45)}
INTERNATIONAL = ("Fe", "DO", "pH", "sin", "cos", *WATER_TYPES, "EC", "Tw")
REGIONAL = (
    "Fe",
    "DO",
    "pH",
    "Cu",
    "Zn",
    "Tw",
    "EC",
    "Sal",
    "TDS",
    "NH4",
    "BOD5",
    "Chl",
    "TN",
    "TP",
    "PO4",
    "AlkCaCO3",
    "HCO3CaCO3",
    "NO2",
    "CODperm",
    "CODcr",
    "Cl",
    "F",
    "SO4",
    "Cyano",
    "sin",
    "cos",
)


def feature_names(fraction, include_depth):
    if not isinstance(fraction, str) or fraction not in ("total", "dissolved", "regional"):
        raise ValueError("fraction must be 'total', 'dissolved' or 'regional'")
    if not isinstance(include_depth, bool):
        raise TypeError("include_depth must be a boolean")
    if fraction == "regional":
        if include_depth:
            raise ValueError("Depth is only defined for international models")
        return REGIONAL
    if include_depth:
        return (*INTERNATIONAL[:5], "depth", *INTERNATIONAL[5:])
    return INTERNATIONAL


def _numeric(column, name):
    kind = getattr(column.dtype, "kind", "")
    if kind == "b" and name in WATER_TYPES:
        return column.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    if kind in ("M", "m", "c", "b") or (
        kind == "O" and any(isinstance(value, (bool, np.bool_)) for value in column)
    ):
        raise ValueError(f"{name} must contain real measurements")
    try:
        parsed = pd.to_numeric(column, errors="raise")
        if parsed.dtype.kind in ("b", "c"):
            raise ValueError
        values = parsed.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain real measurements") from error
    if np.isinf(values).any():
        raise ValueError(f"{name} contains infinity")
    return values


def _months(series):
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series.dt.month.to_numpy(dtype=float, na_value=np.nan)
    dates = series.astype("string")
    if not dates.str.fullmatch(r"[0-9]{4}-[0-9]{2}(-[0-9]{2})?", na=False).all():
        raise ValueError("date must be a calendar date or an ISO year-month")
    dates = dates.where(dates.str.len() == 10, dates + "-01")
    return pd.to_datetime(dates, format="%Y-%m-%d", errors="raise").dt.month.to_numpy(dtype=float)


def _phase(frame):
    seasonal = set(frame.columns) & {"date", "month", "sin", "cos"}
    if seasonal == {"sin", "cos"}:
        sine = _numeric(frame["sin"], "sin")
        cosine = _numeric(frame["cos"], "cos")
        if not np.allclose(np.hypot(sine, cosine), 1, rtol=1e-6, atol=1e-8):
            raise ValueError("sin and cos must give finite unit-length annual coordinates")
        return sine, cosine
    if seasonal == {"month"}:
        month = _numeric(frame["month"], "month")
    elif seasonal == {"date"}:
        month = _months(frame["date"])
    else:
        raise ValueError("Use exactly one of month, date or the pair sin and cos")
    if not np.isin(month, np.arange(1, 13)).all():
        raise ValueError("Months must be integers from 1 through 12")
    phase = (month - 1) * (2 * np.pi) / 12
    return np.sin(phase), np.cos(phase)


def features(frame, names):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("X needs at least one row and unique column names")
    allowed = set(names) | {"month", "date"}
    if "River" in names:
        allowed.add("type")
    extra = set(frame.columns) - allowed
    if extra:
        raise ValueError(f"Unexpected predictor columns: {sorted(map(str, extra))}")
    values = {}
    values["sin"], values["cos"] = _phase(frame)
    if "River" in names:
        indicators = set(frame.columns) & set(WATER_TYPES)
        if "type" in frame and not indicators:
            kinds = frame["type"]
            if not kinds.isin(WATER_TYPES).all():
                raise ValueError("type must be River, Lake or Reservoir")
            for key in WATER_TYPES:
                values[key] = kinds.eq(key).to_numpy(dtype=float)
        elif "type" not in frame and indicators == set(WATER_TYPES):
            for key in WATER_TYPES:
                values[key] = _numeric(frame[key], key)
            matrix = np.column_stack([values[k] for k in WATER_TYPES])
            if not np.isin(matrix, [0, 1]).all() or not (matrix.sum(axis=1) == 1).all():
                raise ValueError("Each row must have exactly one water type")
        else:
            raise ValueError("Use type or all three water-type indicators")
    for name in names:
        if name in values:
            continue
        if name not in frame:
            raise ValueError(f"Missing predictor column: {name}")
        vector = _numeric(frame[name], name)
        if name != "Tw" and (vector < 0).any():
            raise ValueError(f"{name} must be nonnegative")
        if name in REVIEW_LIMITS:
            low, high = REVIEW_LIMITS[name]
            if ((vector < low) | (vector > high)).any():
                warnings.warn(
                    f"Check {name} outside [{low}, {high}]. Values are used unchanged.",
                    UserWarning,
                    stacklevel=3,
                )
        values[name] = vector
    return pd.DataFrame(values, columns=list(names))


def _aligned(vector, index, name):
    if isinstance(vector, pd.Series):
        if not vector.index.equals(index):
            raise ValueError(f"{name} index must match X in the same order")
        return vector
    if not isinstance(
        vector, (list, tuple, np.ndarray, pd.Index, pd.api.extensions.ExtensionArray)
    ):
        raise TypeError(f"{name} must be a one-dimensional array or Series")
    if np.ndim(vector) != 1 or len(vector) != len(index):
        raise ValueError(f"{name} must have one value per row of X")
    return pd.Series(vector)


def response(y, index):
    target = _numeric(_aligned(y, index, "y"), "y")
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("y must contain finite nonnegative Mn concentrations in mg/L")
    return target


def source_groups(groups, index):
    labels = _aligned(groups, index, "groups")
    if labels.isna().any():
        raise ValueError("Source groups cannot be missing")
    if all(isinstance(v, str) for v in labels):
        if any(not v or v != v.strip() for v in labels):
            raise ValueError("Use nonempty group labels without surrounding whitespace")
    elif not all(
        isinstance(v, Real)
        and not isinstance(v, (bool, np.bool_))
        and (isinstance(v, Integral) or np.isfinite(v))
        for v in labels
    ):
        raise ValueError("Use source labels of one kind, either text or finite numbers")
    codes, unique = pd.factorize(labels, sort=True)
    return codes.astype(np.intp), len(unique)
