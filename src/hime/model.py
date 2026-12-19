"""Public H-IME estimator."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .dag import estimate_dag, is_acyclic
from .effects import estimate_type1, estimate_type2, estimate_type3
from .inference import infer_type1, infer_type2, infer_type3
from .utils import prepare_inputs

_TYPES = ("Type I", "Type II", "Type III")


class HIME:
    """Hierarchical individual mediation effects for a continuous LSEM.

    The defaults reproduce the manuscript procedure, including its OLS and
    influence-function calculations. Set center_data=True for centered
    regressions on non-centered inputs; see the README for scope/assumptions.
    """

    def __init__(self, *, lambda1=0.1, dag_threshold=0.05, max_iter=100,
                 h_tol=1e-8, rho_max=1e16, alpha=0.05, center_data=False, se_tol=1e-12):
        for value, label, lower in (
            (lambda1, "lambda1", 0), (dag_threshold, "dag_threshold", 0),
            (h_tol, "h_tol", 0), (rho_max, "rho_max", 1), (se_tol, "se_tol", 0)):
            if not np.isfinite(value) or value < lower:
                raise ValueError(f"Invalid {label}")
        if h_tol <= 0 or rho_max <= 1:
            raise ValueError("h_tol must be positive and rho_max > 1")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.lambda1 = float(lambda1)
        self.dag_threshold = float(dag_threshold)
        self.max_iter = int(max_iter)
        self.h_tol = float(h_tol)
        self.rho_max = float(rho_max)
        self.alpha = float(alpha)
        self.center_data = bool(center_data)
        self.se_tol = float(se_tol)
        self._tol = 1e-12
        self._fitted = False

    def fit(self, X, M, Y, C=None):
        """Learn and refit the H-IME graph, then estimate all three effect types.

        X, M: n x q/p; Y: length n or n x 1; C: n x t or None.
        Arrays and pandas objects accepted; rows must already match.
        """
        self._fitted = False
        (C, X, M, Y), names, q, p = prepare_inputs(
            X, M, Y, C, center_data=self.center_data)
        B = estimate_dag(
            C, X, M, Y, lambda1=self.lambda1, dag_threshold=self.dag_threshold,
            max_iter=self.max_iter, h_tol=self.h_tol, rho_max=self.rho_max)
        if not np.isfinite(B).all():
            raise FloatingPointError("Estimated graph contains nonfinite coefficients")
        if not is_acyclic(B, self._tol):
            raise RuntimeError("Estimated graph is cyclic after thresholding; increase dag_threshold or adjust optimizer settings")
        rows = []
        def add(typ, estimate, infer, indices, i, k=None, j=None):
            try:
                res = estimate(C, X, M, Y, B, *indices, tol=self._tol)
                lo, hi, se = infer(C, X, M, Y, res, B, *indices,
                                   tol=self._tol, alpha=self.alpha)
            except np.linalg.LinAlgError as e:
                raise ValueError(f"Singular regression design for {typ}, indices {indices}") from e
            effect = float(res[-1])
            if not np.isfinite([effect, lo, hi, se]).all() or se < 0 or lo > hi:
                raise FloatingPointError(f"Invalid inference for {typ}, indices {indices}")
            reliable_wald = se > self.se_tol
            row = {
                "type": typ, "effect": "eta_" + "_".join(str(a+1) for a in indices),
                "exposure": names[i], "intermediate_exposure": names[k] if k is not None else None,
                "mediator": names[q+j] if j is not None else None,
                "i": i+1, "k": k+1 if k is not None else None, "j": j+1 if j is not None else None,
                "estimate": effect, "se": float(se), "ci_lower": float(lo), "ci_upper": float(hi),
                "p_value": float(2 * norm.sf(abs(effect / se))) if reliable_wald else np.nan,
                "reject_zero": bool(lo > 0 or hi < 0) if reliable_wald else pd.NA,
                "inference_status": "ok" if reliable_wald else "near_zero_se",
                "path_coefficient_1": float(res[0]),
                "path_coefficient_2": float(res[1]),
                "path_coefficient_3": float(res[2]) if typ == "Type III" else np.nan,
            }
            rows.append(row)
        for i in range(q):
            for j in range(p):
                add("Type I", estimate_type1, infer_type1, (i,j), i, j=j)
        for i in range(q):
            for k in range(q):
                if i != k:
                    add("Type II", estimate_type2, infer_type2, (i,k), i, k=k)
        for i in range(q):
            for k in range(q):
                if i != k:
                    for j in range(p):
                        add("Type III", estimate_type3, infer_type3, (i,k,j), i, k=k, j=j)
        result = pd.DataFrame(rows)
        for col in ("i", "k", "j"):
            result[col] = result[col].astype("Int64")
        result["reject_zero"] = result["reject_zero"].astype("boolean")
        self.n_samples_ = X.shape[0]
        self.n_exposures_, self.n_mediators_ = q, p
        self.node_names_ = names
        self.adjacency_ = pd.DataFrame(B, index=names, columns=names)
        self.adjacency_.index.name = "child"
        self.adjacency_.columns.name = "parent"
        self.results_ = result
        self._fitted = True
        return self

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call fit() on the HIME model first")

    def summary(self, effect_type=None):
        """Return a copy of the effect table, optionally selecting Type I/II/III."""
        self._check_fitted()
        if effect_type is None:
            return self.results_.copy()
        if effect_type not in _TYPES:
            raise ValueError("effect_type must be 'Type I', 'Type II', or 'Type III'")
        return self.results_.loc[self.results_.type == effect_type].copy()

    def plot_heatmap(self, **kwargs):
        """Return an estimated adjacency heatmap Figure."""
        self._check_fitted()
        from .plotting import plot_heatmap
        return plot_heatmap(self.adjacency_, self.n_exposures_, self.n_mediators_,
                            support_tol=self._tol, **kwargs)

    def plot_dag(self, **kwargs):
        """Return an arrow visualization Figure."""
        self._check_fitted()
        from .plotting import plot_dag
        return plot_dag(self.adjacency_, self.n_exposures_, self.n_mediators_,
                        support_tol=self._tol, **kwargs)
