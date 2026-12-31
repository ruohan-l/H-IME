"""Public H-IME estimator."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .dag import estimate_dag, is_acyclic
from .effects import PathRegressions
from .inference import infer_product
from .utils import prepare_inputs

_TYPES = ("Type I", "Type II", "Type III")


class HIME:
    """Hierarchical individual mediation effects for a continuous LSEM.

    Pass original-scale data. standardize_dag=True standardizes all
    X/M residuals after covariate adjustment, including originally binary
    variables, only for learning. C and Y stay in input units, as do all
    refitting and effect regressions.
    Every OLS regression includes an intercept; never add a constant column.
    """

    def __init__(self, *, lambda1=0.1, dag_threshold=0.05, max_iter=100,
                 h_tol=1e-8, rho_max=1e16, alpha=0.05,
                 standardize_dag=True):
        for value, label, lower in (
            (lambda1, "lambda1", 0), (dag_threshold, "dag_threshold", 0),
            (h_tol, "h_tol", 0), (rho_max, "rho_max", 1)):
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
        if not isinstance(standardize_dag, (bool, np.bool_)):
            raise ValueError("standardize_dag must be True or False")
        self.standardize_dag = bool(standardize_dag)
        self._tol = 1e-12
        self._fitted = False

    def fit(self, X, M, Y, C=None, *, dag_support=None):
        """Learn and refit the H-IME graph, then estimate all three effect types.

        X, M: n x q/p; Y: length n or n x 1; C: n x t or None.
        Arrays and pandas objects accepted; rows must already match.
        dag_support: optional binary (q+p) x (q+p) X/M graph, rows=children,
        columns=parents. Supplying it skips NOTEARS and refits the given
        graph; a labeled DataFrame must match the X/M names and order.
        """
        self._fitted = False
        (C, X, M, Y), names, q, p = prepare_inputs(
            X, M, Y, C)
        if isinstance(dag_support, pd.DataFrame):
            if list(dag_support.index) != names[:-1] or list(dag_support.columns) != names[:-1]:
                raise ValueError("dag_support labels/order must match the X and M columns")
        scaled_columns = (
            tuple(names[:-1])
            if dag_support is None and self.standardize_dag else ()
        )
        B, support, outcome_fit = estimate_dag(
            C, X, M, Y, lambda1=self.lambda1, dag_threshold=self.dag_threshold,
            max_iter=self.max_iter, h_tol=self.h_tol, rho_max=self.rho_max,
            standardize_dag=self.standardize_dag, dag_support=dag_support,
            return_support=True, return_outcome_fit=True)
        if not np.isfinite(B).all():
            raise FloatingPointError("Estimated graph contains nonfinite coefficients")
        if not is_acyclic(support):
            raise RuntimeError("Estimated graph is cyclic after thresholding; increase dag_threshold or adjust optimizer settings")
        # Paper 3.1: the intermediate exposure in Types II/III must be
        # a descendant of the initial exposure, not necessarily a direct child.
        # Support convention: rows are children, columns are parents.
        reachable = np.asarray(support, dtype=bool)[:q, :q].copy()
        for middle in range(q):
            reachable |= reachable[:, [middle]] & reachable[[middle], :]

        rows = []
        regressions = PathRegressions(C, X, M, Y, support)

        def add(typ, get_parts, indices, i, k=None, j=None):
            row = {
                "type": typ, "effect": "eta_" + "_".join(str(a+1) for a in indices),
                "exposure": names[i], "intermediate_exposure": names[k] if k is not None else None,
                "mediator": names[q+j] if j is not None else None,
                "i": i+1, "k": k+1 if k is not None else None, "j": j+1 if j is not None else None,
            }

            # Extend the full Cartesian results table by a zero convention
            # for inadmissible serial exposure paths. Do NOT run OLS here:
            # a reverse edge can put the response among its own predictors.
            # Other component regressions are not computed and are NA.
            if k is not None and not reachable[k, i]:
                row.update(
                    estimate=0.0, se=0.0, ci_lower=0.0, ci_upper=0.0,
                    p_value=np.nan, reject_zero=False,
                    inference_status="structural_zero",
                    path_coefficient_1=0.0,
                    path_coefficient_2=np.nan, path_coefficient_3=np.nan,
                )
                rows.append(row)
                return

            try:
                res, lo, hi, se = infer_product(get_parts(*indices), alpha=self.alpha)
            except np.linalg.LinAlgError as e:
                raise ValueError(f"Singular regression design for {typ}, indices {indices}") from e
            effect = float(res[-1])
            if not np.isfinite([effect, lo, hi, se]).all() or se < 0 or lo > hi:
                raise FloatingPointError(f"Invalid inference for {typ}, indices {indices}")

            # Keep the paper's inference for every positive SE, no matter
            # how small. A genuinely zero denominator has no Wald p-value.
            # A zero estimate with a zero SE does not reject the null.
            positive_se = se > 0
            row.update(
                estimate=effect, se=float(se), ci_lower=float(lo), ci_upper=float(hi),
                p_value=float(2 * norm.sf(abs(effect / se))) if positive_se else np.nan,
                reject_zero=bool(lo > 0 or hi < 0) if positive_se else
                            (False if effect == 0.0 else pd.NA),
                inference_status="ok" if positive_se else "zero_se",
                path_coefficient_1=float(res[0]),
                path_coefficient_2=float(res[1]),
                path_coefficient_3=float(res[2]) if typ == "Type III" else np.nan,
            )
            rows.append(row)
        for i in range(q):
            for j in range(p):
                add("Type I", regressions.type1, (i,j), i, j=j)
        for i in range(q):
            for k in range(q):
                if i != k:
                    add("Type II", regressions.type2, (i,k), i, k=k)
        for i in range(q):
            for k in range(q):
                if i != k:
                    for j in range(p):
                        add("Type III", regressions.type3, (i,k,j), i, k=k, j=j)
        result = pd.DataFrame(rows)
        for col in ("i", "k", "j"):
            result[col] = result[col].astype("Int64")
        result["reject_zero"] = result["reject_zero"].astype("boolean")
        self.n_samples_ = X.shape[0]
        self.n_exposures_, self.n_mediators_ = q, p
        self.node_names_ = names
        self.y_pvalues_ = pd.Series(outcome_fit.slope_pvalues()[-(q + p):],
                                    index=names[:-1], name="y_p_value")
        self.adjacency_ = pd.DataFrame(B, index=names, columns=names)
        self.adjacency_.index.name = "child"
        self.adjacency_.columns.name = "parent"
        self.graph_support_ = pd.DataFrame(support, index=names, columns=names)
        self.graph_support_.index.name = "child"
        self.graph_support_.columns.name = "parent"
        self.dag_standardized_columns_ = scaled_columns
        self.dag_source_ = "learned" if dag_support is None else "supplied"
        self.results_ = result
        self._fitted = True
        return self

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call fit() on the HIME model first")

    def summary(self, effect_type=None, *, include_structural_zeros=False):
        """Return effects, optionally by type.

        By default, omit Type II/III paths whose intermediate exposure is not
        a descendant of the initial exposure in the fitted DAG. Set
        include_structural_zeros=True for the complete table, e.g. simulation.
        Ordinary null estimates on admissible paths are always retained.
        """
        self._check_fitted()
        if effect_type is not None and effect_type not in _TYPES:
            raise ValueError("effect_type must be 'Type I', 'Type II', or 'Type III'")
        result = self.results_
        if effect_type is not None:
            result = result.loc[result.type == effect_type]
        if not include_structural_zeros:
            result = result.loc[result.inference_status != "structural_zero"]
        return result.copy()

    def _plot_matrices(self, threshold):
        self._check_fitted()
        weights = self.adjacency_.copy()
        support = self.graph_support_.copy()
        if threshold is not None:
            from numbers import Real
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 < threshold <= 1:
                raise ValueError("y_p_threshold must be in (0, 1] or None")
            pvals = self.y_pvalues_.to_numpy()
            hidden = np.flatnonzero(~np.isfinite(pvals) | (pvals >= threshold))
            weights.iloc[-1, hidden] = 0.0
            support.iloc[-1, hidden] = False
        return weights, support

    def plot_heatmap(self, *, y_p_threshold=0.05, **kwargs):
        """Return a binary or signed adjacency heatmap."""
        weights, support_mask = self._plot_matrices(y_p_threshold)
        from .plotting import plot_heatmap

        return plot_heatmap(
            weights,
            self.n_exposures_,
            self.n_mediators_,
            support=support_mask,
            support_tol=self._tol,
            **kwargs
        )

    def plot_dag(self, *, y_p_threshold=0.05, **kwargs):
        """Return an arrow visualization Figure.

        Show incoming Y edges with OLS p < y_p_threshold. None disables filtering.
        """
        weights, support_mask = self._plot_matrices(y_p_threshold)
        from .plotting import plot_dag
        return plot_dag(weights, self.n_exposures_, self.n_mediators_,
                        support_tol=self._tol, **kwargs)
