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


def prepare_inputs(X, M, Y, C=None):
    """Validate complete-case LSEM data without changing the input scale."""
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
    if n <= design.shape[1] + 1 or np.linalg.matrix_rank(design - design.mean(axis=0)) < design.shape[1]:
        raise ValueError("Centered [C, X, M] must have full column rank and n > number of columns + 1; omit constant/intercept columns")
    if np.ptp(ya) == 0:
        raise ValueError("Y must not be constant")
    names = _names(X, "X", q) + _names(M, "M", p) + _names(Y, "Y", 1)
    if len(set(names)) != len(names):
        raise ValueError("X, M, Y node names must be unique")
    arrays = (ca.copy(), xa.copy(), ma.copy(), ya.copy())
    return arrays, names, q, p


def prepare_dag_inputs(C, X, M, *, names, covariate_names, standardize_dag,
                       dag_unscaled=()):
    """Prepare separate inputs solely for graph learning.

    Continuous columns are z-scored with sample SD (ddof=1, as in R
    scale()). Two-level columns retain their scale. Named ordinal or
    otherwise preprocessed columns can be explicitly excluded.
    """
    all_names = list(covariate_names) + list(names[:-1])
    excluded = set(dag_unscaled)
    unknown = excluded.difference(all_names)
    if unknown:
        raise ValueError(f"Unknown dag_unscaled columns: {sorted(unknown)}")
    if excluded and len(all_names) != len(set(all_names)):
        raise ValueError("Use distinct C, X, M names with dag_unscaled")
    if not standardize_dag:
        return (C, X, M), ()
    data = np.hstack([C, X, M]).copy()
    scaled = []
    for j, name in enumerate(all_names):
        col = data[:, j]
        if name in excluded or np.unique(col).size <= 2:
            continue
        sd = float(np.std(col, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Cannot standardize graph-learning column {name!r}")
        data[:, j] = (col - np.mean(col)) / sd
        scaled.append(name)
    t, q = C.shape[1], X.shape[1]
    return (data[:, :t], data[:, t:t+q], data[:, t+q:]), tuple(scaled)
