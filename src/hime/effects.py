"""H-IME adjusted regressions with intercept, conditional on selected parents."""
import numpy as np
from .ols import fit_ols


class PathRegressions:
    """Fit each distinct component regression once, retaining its slope and IF."""

    def __init__(self, C, X, M, Y, support):
        self.C, self.X = C, X
        self.Z = np.column_stack([X, M, np.asarray(Y).reshape(-1)])
        self.q, self.p, self.t = X.shape[1], M.shape[1], C.shape[1]
        self.d = self.q + self.p
        self.support = np.asarray(support, dtype=bool)[:self.d, :self.d]
        self._cache = {}

    def from_exposure(self, i, target):
        # T ~ 1 + C + Xi + pa(Xi)
        key = ("X", i, target)
        if key not in self._cache:
            pa = np.flatnonzero(self.support[i])
            R = np.column_stack([self.C, self.Z[:, i], self.Z[:, pa]])
            fit = fit_ols(R, self.Z[:, target])
            self._cache[key] = fit.coefficient_if(self.t)
        return self._cache[key]

    def mediator_to_y(self, j):
        # Y ~ 1 + C + all X + Mj + mediator parents of Mj
        key = ("M", j)
        if key not in self._cache:
            node = self.q + j
            pa = np.flatnonzero(self.support[node])
            pa = pa[pa >= self.q]
            R = np.column_stack([self.C, self.X, self.Z[:, node], self.Z[:, pa]])
            fit = fit_ols(R, self.Z[:, self.d])
            self._cache[key] = fit.coefficient_if(self.t + self.q)
        return self._cache[key]

    def type1(self, i, j):
        return self.from_exposure(i, self.q+j), self.mediator_to_y(j)

    def type2(self, i, k):
        return self.from_exposure(i, k), self.from_exposure(k, self.d)

    def type3(self, i, k, j):
        return (self.from_exposure(i, k), self.from_exposure(k, self.q+j),
                self.mediator_to_y(j))
