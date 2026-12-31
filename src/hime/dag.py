"""Hierarchy-constrained NOTEARS followed by OLS refitting.

The NOTEARS optimization follows Zheng et al. (2018), with the hierarchy
constraint and refitting used by the H-IME manuscript. Any reuse of original
third-party source and its license must be reviewed before public distribution.
NOTEARS W is parent x child; the returned B is child x parent.
"""
import numpy as np
from scipy.special import expit as sigmoid
import scipy.linalg as slin
import scipy.optimize as sopt
from .ols import fit_ols


def _notears_constrained(
    X, lambda1, loss_type,
    max_iter=300, h_tol=1e-8, rho_max=1e16, w_threshold=0.25,
    mask_forbid=None
):
    def _loss(W):
        M = X @ W
        if loss_type == 'l2':
            R = X - M
            loss = 0.5 / X.shape[0] * (R ** 2).sum()
            G_loss = - 1.0 / X.shape[0] * X.T @ R
        elif loss_type == 'logistic':
            loss = 1.0 / X.shape[0] * (np.logaddexp(0, M) - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (sigmoid(M) - X)
        elif loss_type == 'poisson':
            S = np.exp(M)
            loss = 1.0 / X.shape[0] * (S - X * M).sum()
            G_loss = 1.0 / X.shape[0] * X.T @ (S - X)
        else:
            raise ValueError('unknown loss type')
        return loss, G_loss

    def _h(W):
        E = slin.expm(W * W)
        h = np.trace(E) - d
        G_h = E.T * W * 2
        return h, G_h

    def _adj(w):
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    n, d = X.shape
    if mask_forbid is None:
        mask_forbid = np.zeros((d, d), dtype=bool)
    else:
        if mask_forbid.shape != (d, d):
            raise ValueError("mask has wrong shape")
    mask_forbid = mask_forbid.copy()
    np.fill_diagonal(mask_forbid, True)            # forbid self-loops
    forbid_idx_flat = np.flatnonzero(mask_forbid.ravel())
    m0 = forbid_idx_flat.size
    beta = np.zeros(m0, dtype=float)

    w_est, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    rho0, h0_inf = 1.0, np.inf                     # initial hierarchy-constraint penalty

    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    if loss_type == 'l2':
        X = X - np.mean(X, axis=0, keepdims=True)

    def _func(w):
        W = _adj(w)
        loss, G_loss = _loss(W)
        h_acyc, G_h = _h(W)

        obj = loss + 0.5 * rho * h_acyc * h_acyc + alpha * h_acyc + lambda1 * w.sum()
        G = G_loss + (rho * h_acyc + alpha) * G_h

        if m0 > 0:
            Wf = W.ravel()
            h0 = Wf[forbid_idx_flat]
            obj += beta @ h0 + 0.5 * rho0 * (h0 @ h0)

            g0 = beta + rho0 * h0
            G_forbid = np.zeros_like(Wf)
            G_forbid[forbid_idx_flat] = g0
            G += G_forbid.reshape(d, d)

        g_obj = np.concatenate((G + lambda1, -G + lambda1), axis=None)
        return obj, g_obj

    for _ in range(max_iter):
        w_new, h_new = None, None
        h0_inf_new = h0_inf

        while rho < rho_max:
            sol = sopt.minimize(_func, w_est, method='L-BFGS-B', jac=True, bounds=bnds)
            w_new = sol.x
            if not np.isfinite(w_new).all():
                raise FloatingPointError("NOTEARS produced nonfinite weights")
            W_tmp = _adj(w_new)
            h_new, _ = _h(W_tmp)

            if m0 > 0:
                h0_vec_new = W_tmp.ravel()[forbid_idx_flat]
                h0_inf_new = float(np.max(np.abs(h0_vec_new)))
            else:
                h0_inf_new = 0.0

            increased = False
            if h_new > 0.25 * h:
                rho *= 10.0
                increased = True
            elif m0 > 0 and h0_inf_new > max(0.25 * h0_inf, 1e-8):
                rho0 *= 10.0
                if rho0 > rho_max:
                    raise RuntimeError("Hierarchy constraint penalty exceeded rho_max; try a different lambda1 or threshold.")
                increased = True

            if increased and rho < rho_max:
                continue
            else:
                break

        w_est, h, h0_inf = w_new, h_new, h0_inf_new

        alpha += rho * h
        if m0 > 0:
            W_now = _adj(w_est)
            h0_now = W_now.ravel()[forbid_idx_flat]
            beta += rho0 * h0_now

        if h <= h_tol or rho >= rho_max:
            break

    if w_est is None or not np.isfinite(w_est).all():
        raise RuntimeError("NOTEARS did not return finite weights")
    W_est = _adj(w_est)
    W_est[np.abs(W_est) < w_threshold] = 0.0
    if m0 > 0:
        W_est.ravel()[forbid_idx_flat] = 0.0
    return W_est


def build_hierarchy_mask(q: int, p: int):
    """Return a parent-by-child mask forbidding mediator -> exposure and self-loops."""
    mask = np.zeros((q + p, q + p), dtype=bool)
    mask[q:, :q] = True
    np.fill_diagonal(mask, True)
    return mask


def _refit_xm_dag(C, X, M, W):
    """Refit selected child-parent regressions using the original OLS procedure."""
    data = np.hstack([X, M])
    parents_mask = np.abs(W) > 1e-8  # legacy, numerical zero tolerance
    B = np.zeros_like(W.T)
    for k in range(data.shape[1]):
        parents = np.where(parents_mask[:, k])[0]
        design = np.hstack([C, data[:, parents]])
        if parents.size:
            fit = fit_ols(design, data[:, k])
            B[k, parents] = fit.slopes[-len(parents):]
    return B


def _learn_xm_dag(C, X, M, *, lambda1=0.1, dag_threshold=0.05,
                  max_iter=100, h_tol=1e-8, rho_max=1e16,
                  standardize_dag=False):
    """Residualize original X/M on C, optionally scale residuals, then learn."""
    data = np.hstack([X, M])
    # Explicit intercept for E(Z | C); stable C-contiguous memory layout.
    residuals = np.empty(data.shape, dtype=float, order="C")
    for k in range(data.shape[1]):
        residuals[:, k] = fit_ols(C, data[:, k]).residuals
    # Scale every X/M residual column AFTER adjustment, including residuals
    # of originally binary variables.
    # C is not standardized; Y never enters NOTEARS.
    if standardize_dag:
        for j in range(residuals.shape[1]):
            r = residuals[:, j]
            sd = float(np.std(r, ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"Cannot standardize residualized X/M column {j + 1}")
            residuals[:, j] = (r - r.mean()) / sd
    W = _notears_constrained(
        residuals, lambda1, "l2", max_iter=max_iter, h_tol=h_tol,
        rho_max=rho_max, w_threshold=dag_threshold,
        mask_forbid=build_hierarchy_mask(X.shape[1], M.shape[1])
    )
    return W


def _estimate_xm_dag(C, X, M, *, lambda1=0.1, dag_threshold=0.05,
                     max_iter=100, h_tol=1e-8, rho_max=1e16):
    """Backward-compatible same-scale X/M graph estimation."""
    W = _learn_xm_dag(C, X, M, lambda1=lambda1,
                      dag_threshold=dag_threshold, max_iter=max_iter,
                      h_tol=h_tol, rho_max=rho_max)
    return _refit_xm_dag(C, X, M, W)


def estimate_dag(C, X, M, Y, *, lambda1=0.1, dag_threshold=0.05,
                 max_iter=100, h_tol=1e-8, rho_max=1e16,
                 standardize_dag=False, dag_support=None, return_support=False, return_outcome_fit=False):
    """Return the original-scale weighted graph B[child, parent].

    C, X, M, Y are original analysis-scale arrays.
    standardize_dag controls rescaling of all X/M residuals (only for learning).
    dag_support, when supplied, is an already selected binary X/M
    parent mask in child-by-parent orientation; no learning is performed.
    Result support records selected X/M parents independently of refitted
    coefficient magnitudes; the outcome regression includes all X/M.
    """
    q, p = X.shape[1], M.shape[1]
    d = q + p
    forbidden = build_hierarchy_mask(q, p).T
    if dag_support is None:
        W = _learn_xm_dag(C, X, M, lambda1=lambda1,
                          dag_threshold=dag_threshold, max_iter=max_iter,
                          h_tol=h_tol, rho_max=rho_max,
                          standardize_dag=standardize_dag)
        support_xm = (np.abs(W.T) > 1e-8)
    else:
        supplied = np.asarray(dag_support)
        if supplied.shape != (d, d) or not np.isin(supplied, [0, 1]).all():
            raise ValueError("dag_support must be a binary (q+p) x (q+p) matrix")
        support_xm = supplied.astype(bool)
        W = support_xm.T.astype(float)
    if np.any(support_xm & forbidden):
        raise ValueError("dag_support violates the exposure/mediator hierarchy or contains self-loops")
    if not is_acyclic(support_xm):
        raise RuntimeError("Estimated or supplied X/M graph is cyclic; check dag_support or increase dag_threshold")

    # Crucial: these regressions NEVER use residualized or scaled data. The learned
    # parent mask fixes structure, and OLS uses the user's estimation scale.
    B_XM = _refit_xm_dag(C, X, M, W)
    data = np.hstack([X, M])
    outcome_fit = fit_ols(np.column_stack([C, data]), Y)
    B = np.block([[B_XM, np.zeros((d, 1))],
                  [outcome_fit.slopes[-d:].reshape(1, d), np.zeros((1, 1))]])
    support = np.zeros((d + 1, d + 1), dtype=bool)
    support[:d, :d] = support_xm
    support[d, :d] = True
    if return_outcome_fit:
        return B, support, outcome_fit
    return (B, support) if return_support else B


def is_acyclic(B, tol=1e-12):
    """Check graph support via topological elimination (B[child, parent])."""
    support = np.abs(B) > tol
    indegree = support.sum(axis=1).astype(int)
    ready = list(np.flatnonzero(indegree == 0))
    visited = 0
    while ready:
        parent = ready.pop()
        visited += 1
        for child in np.flatnonzero(support[:, parent]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return visited == B.shape[0]
