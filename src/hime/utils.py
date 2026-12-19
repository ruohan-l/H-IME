"""Input validation and result labels."""
import numpy as np
import pandas as pd


def _matrix(value, label):
    a = np.asarray(value, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError(f"{label} must be a finite numeric 1-D or 2-D array")
    return a


def _names(value, prefix, count):
    if isinstance(value, pd.DataFrame):
        return [str(c) for c in value.columns]
    if isinstance(value, pd.Series) and value.name is not None:
        return [str(value.name)]
    return [f"{prefix}{i+1}" for i in range(count)] if prefix != "Y" else ["Y"]


def prepare_inputs(X, M, Y, C=None, *, center_data=False):
    """Validate complete-case LSEM data; optionally center every column."""
    pandas_inputs = [a for a in (X, M, Y, C) if isinstance(a, (pd.Series, pd.DataFrame))]
    if pandas_inputs and any(not a.index.equals(pandas_inputs[0].index) for a in pandas_inputs):
        raise ValueError("Pandas inputs must have identical row indices and order")
    xa, ma, ya = (_matrix(a, label) for a, label in ((X, "X"), (M, "M"), (Y, "Y")))
    n, q = xa.shape
    p = ma.shape[1]
    ca = np.empty((n, 0)) if C is None else _matrix(C, "C")
    if q == 0 or p == 0 or ya.shape[1] != 1:
        raise ValueError("X and M must have at least one column and Y exactly one column")
    if any(a.shape[0] != n for a in (ma, ya, ca)):
        raise ValueError("X, M, Y, and C must have the same number of observations")
    design = np.hstack([ca, xa, ma])
    if n <= design.shape[1] or np.linalg.matrix_rank(design - design.mean(axis=0)) < design.shape[1]:
        raise ValueError("Centered [C, X, M] must have full column rank and n > number of columns; omit constant/intercept columns")
    if np.ptp(ya) == 0:
        raise ValueError("Y must not be constant")
    names = _names(X, "X", q) + _names(M, "M", p) + _names(Y, "Y", 1)
    if len(set(names)) != len(names):
        raise ValueError("X, M, Y node names must be unique")
    arrays = (ca.copy(), xa.copy(), ma.copy(), ya.copy())
    if center_data:
        arrays = tuple(a - a.mean(axis=0, keepdims=True) for a in arrays)
    return arrays, names, q, p
