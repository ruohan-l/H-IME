"""One OLS implementation with an intercept, equivalent to R lm(y ~ ...).

Regressors and target are on the input scale. Slopes exclude the intercept.
Influence functions use the exact fitted coefficients and residuals.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OLSResult:
    intercept: float
    slopes: np.ndarray
    residuals: np.ndarray
    _q: np.ndarray
    _r: np.ndarray

    def slope_pvalues(self):
        """Two-sided classical OLS t tests, excluding the intercept."""
        from scipy.stats import t
        k = self._r.shape[0]
        df = self.residuals.size - k
        sigma = np.linalg.norm(self.residuals) / np.sqrt(df)
        inv_r = np.linalg.solve(self._r, np.eye(k))
        se = sigma * np.linalg.norm(inv_r[1:], axis=1)
        stat = np.divide(self.slopes, se, out=np.full_like(se, np.nan), where=se > 0)
        return 2 * t.sf(np.abs(stat), df)

    def coefficient_if(self, index):
        """Slope and observation-wise IF for W=(1, predictors), Eq. (24)."""
        if not 0 <= index < len(self.slopes):
            raise IndexError("Slope index outside regression design")
        e = np.zeros(len(self.slopes) + 1)
        e[index + 1] = 1.0
        # W=QR, so W (W'W/n)^(-1) e = n Q R^(-T) e.
        score = len(self.residuals) * (self._q @ np.linalg.solve(self._r.T, e))
        return float(self.slopes[index]), score * self.residuals


def fit_ols(predictors, target):
    """Fit an intercept and slopes; reject rank deficiency rather than alias."""
    X = np.asarray(predictors, dtype=float)
    y = np.asarray(target, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("OLS predictors must be an n x p matrix matching y")
    W = np.column_stack([np.ones(len(y)), X])
    if W.shape[0] <= W.shape[1]:
        raise ValueError("OLS requires more observations than fitted coefficients")
    coef, _, rank, _ = np.linalg.lstsq(W, y, rcond=None)
    if rank != W.shape[1]:
        raise ValueError("Rank-deficient OLS design: check constant or redundant columns")
    residuals = y - W @ coef
    Q, R = np.linalg.qr(W, mode="reduced")
    return OLSResult(float(coef[0]), coef[1:], residuals, Q, R)
