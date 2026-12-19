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
                    raise RuntimeError(f"rho0={rho0}, h0_inf_new={h0_inf_new}, "f"h_new={h_new}, h_tol={h_tol}")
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
    t = C.shape[1]
    parents_mask = np.abs(W) > 1e-8  # legacy, numerical zero tolerance
    B = np.zeros_like(W.T)
    for k in range(data.shape[1]):
        parents = np.where(parents_mask[:, k])[0]
        design = np.hstack([C, data[:, parents]])
        if parents.size:
            coef, *_ = np.linalg.lstsq(design, data[:, k], rcond=None)
            B[k, parents] = coef[t:]
    return B


def _estimate_xm_dag(C, X, M, *, lambda1=0.1, dag_threshold=0.05,
                     max_iter=100, h_tol=1e-8, rho_max=1e16):
    """Residualize, learn constrained graph, threshold, and OLS-refit X/M."""
    data = np.hstack([X, M])
    residuals = np.empty_like(data)
    for k in range(data.shape[1]):
        coef, *_ = np.linalg.lstsq(C, data[:, k], rcond=None)
        residuals[:, k] = data[:, k] - C @ coef
    W = _notears_constrained(
        residuals, lambda1, "l2", max_iter=max_iter, h_tol=h_tol,
        rho_max=rho_max, w_threshold=dag_threshold,
        mask_forbid=build_hierarchy_mask(X.shape[1], M.shape[1])
    )
    return _refit_xm_dag(C, X, M, W)


def estimate_dag(C, X, M, Y, *, lambda1=0.1, dag_threshold=0.05,
                 max_iter=100, h_tol=1e-8, rho_max=1e16):
    """Return H-IME weighted graph ordered [X, M, Y], B[child, parent].

    Inputs must be validated 2-D arrays, with no intercept column in C.
    Y is an outcome sink fit by OLS on C, X and M, not by NOTEARS.
    """
    B_XM = _estimate_xm_dag(C, X, M, lambda1=lambda1,
                            dag_threshold=dag_threshold, max_iter=max_iter,
                            h_tol=h_tol, rho_max=rho_max)
    data = np.hstack([X, M])
    coef, *_ = np.linalg.lstsq(np.hstack([C, data]), Y.reshape(-1,1), rcond=None)
    d = data.shape[1]
    return np.block([[B_XM, np.zeros((d,1))],
                     [coef[-d:].reshape(1,d), np.zeros((1,1))]])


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
