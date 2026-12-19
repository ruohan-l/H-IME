"""Influence-function standard errors from the original H-IME derivation."""
import numpy as np
from scipy.stats import norm


def _critical_value(alpha):
    """Preserve the manuscript's rounded 1.96 critical value at alpha=.05."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    return 1.96 if alpha == 0.05 else float(norm.ppf(1 - alpha / 2))


def infer_type1(C, X, M, Y, res, 
              B, i, j, tol=1e-12, *, alpha=0.05):
    """Return lower and upper Wald CI bounds and IF standard error for Type 1."""
    # ---- shapes / data ----
    n, t = C.shape
    q     = X.shape[1]
    p     = M.shape[1]
    Xi    = X[:, [i]]
    Mj    = M[:, [j]]
    Y     = Y.reshape(-1, 1)
    Z     = np.hstack([X, M])   # [X | M]

    eta_hat_ij     = float(res[2])
    beta_hat_ij    = float(res[0])
    beta_hat_jY    = float(res[1])

    # ---------- build designs ----------
    # (1) M_j ~ [C, X_i, pa(X_i)]
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)

    # (2) Y ~ [C, X(all), M_j, pa(M_j)\{X,C}]
    pa = np.flatnonzero(np.abs(B[q + j, :q + p]) > tol)
    pa_M = np.unique(pa[(pa >= q) & (pa != q + j)])  # only mediator parents (avoid dup C/X)
    X_s2 = np.hstack([C, X, Z[:, [q + j]], Z[:, pa_M]])

    # ---------- center designs & targets ----------
    def center(A):
        mu = A.mean(axis=0, keepdims=True)
        return A - mu, mu

    X_s1c, _ = center(X_s1)
    X_s2c, _ = center(X_s2)
    Mj_c,  _ = center(Mj)
    Y_c,   _ = center(Y)

    # ---------- Σ and its inverse ----------
    Sigma1 = (X_s1c.T @ X_s1c) / n
    Sigma2 = (X_s2c.T @ X_s2c) / n
    Sig1_inv = np.linalg.inv(Sigma1)
    Sig2_inv = np.linalg.inv(Sigma2)

    # ---------- coefficients (via Σ^{-1}Cov) & residuals ----------
    # FIX 1: target is Mj in (1)
    b1 = Sig1_inv @ ((X_s1c.T @ Mj_c) / n)
    r1 = (Mj_c - X_s1c @ b1).ravel()

    # FIX 2: target is Y in (2)
    b2 = Sig2_inv @ ((X_s2c.T @ Y_c) / n)
    r2 = (Y_c - X_s2c @ b2).ravel()

    # ---------- IF “score” coordinates ----------
    # With centering, Z*(coord=k) = e_k^T Σ^{-1} x_r = (x_r^T Σ^{-T})_k
    Z1_all = (X_s1c @ Sig1_inv.T)[:, t]        # Xi is at column t in X_s1
    # FIX 3: Mj is at column t+q in X_s2
    Z2_all = (X_s2c @ Sig2_inv.T)[:, t + q]

    Z_ij = Z1_all * r1
    Z_jY = Z2_all * r2

    # ---------- IF combo & SE ----------
    IF = beta_hat_jY * Z_ij + beta_hat_ij * Z_jY
    se = np.sqrt(np.sum(IF**2)) / n

    ci_lower = eta_hat_ij - _critical_value(alpha) * se
    ci_upper = eta_hat_ij + _critical_value(alpha) * se
    return ci_lower, ci_upper, se

def infer_type2(C, X, M, Y, res, 
              B, i,k, tol=1e-12, *, alpha=0.05):
    """Return lower and upper Wald CI bounds and IF standard error for Type 2."""
    # ---- shapes / data ----
    n, t = C.shape
    q     = X.shape[1]
    p     = M.shape[1]
    Xi    = X[:, [i]]
    Xk    = X[:, [k]]
    Y     = Y.reshape(-1, 1)
    Z     = np.hstack([X, M])   # [X | M]

    eta_hat_ik     = float(res[2])
    beta_hat_ik    = float(res[0])
    beta_hat_kY    = float(res[1])

    # ---------- build designs ----------
     # ---- 1) X_k ~ [C, X_i, pa(X_i)] ----
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)

    pa_k = np.flatnonzero(np.abs(B[k, :q+p]) > tol)  # parents of Xk (row i)
    pa_k = pa_k[pa_k != k]                                    # drop Xk itself
    X_s2_parts = [C, Z[:, [k]]]
    if pa_k.size:
        X_s2_parts.append(Z[:, pa_k])
    X_s2 = np.hstack(X_s2_parts)
    # ---------- center designs & targets ----------
    def center(A):
        mu = A.mean(axis=0, keepdims=True)
        return A - mu, mu

    X_s1c, _ = center(X_s1)
    X_s2c, _ = center(X_s2)
    Xk_c,  _ = center(Xk)
    Y_c,   _ = center(Y)

    # ---------- Σ and its inverse ----------
    Sigma1 = (X_s1c.T @ X_s1c) / n
    Sigma2 = (X_s2c.T @ X_s2c) / n
    Sig1_inv = np.linalg.inv(Sigma1)
    Sig2_inv = np.linalg.inv(Sigma2)

    # ---------- coefficients (via Σ^{-1}Cov) & residuals ----------
    # FIX 1: target is Xk in (1)
    b1 = Sig1_inv @ ((X_s1c.T @ Xk_c) / n)
    r1 = (Xk_c - X_s1c @ b1).ravel()

    # FIX 2: target is Y in (2)
    b2 = Sig2_inv @ ((X_s2c.T @ Y_c) / n)
    r2 = (Y_c - X_s2c @ b2).ravel()

    # ---------- IF “score” coordinates ----------
    # With centering, Z*(coord=k) = e_k^T Σ^{-1} x_r = (x_r^T Σ^{-T})_k
    Z1_all = (X_s1c @ Sig1_inv.T)[:, t]        # Xi is at column t in X_s1
    # FIX 3: Xk is at column t in X_s2
    Z2_all = (X_s2c @ Sig2_inv.T)[:, t]

    Z_ik = Z1_all * r1
    Z_kY = Z2_all * r2

    # ---------- IF combo & SE ----------
    IF = beta_hat_ik * Z_kY + beta_hat_kY * Z_ik
    se = np.sqrt(np.sum(IF**2)) / n

    ci_lower = eta_hat_ik - _critical_value(alpha) * se
    ci_upper = eta_hat_ik + _critical_value(alpha) * se
    return ci_lower, ci_upper, se

def infer_type3(C, X, M, Y, res, 
              B, i, k,j, tol=1e-12, *, alpha=0.05):
    """Return lower and upper Wald CI bounds and IF standard error for Type 3."""
    # ---- shapes / data ----
    n, t = C.shape
    q     = X.shape[1]
    p     = M.shape[1]
    Xi    = X[:, [i]]
    Xk    = X[:, [k]]
    Mj    = M[:, [j]]
    Y     = Y.reshape(-1, 1)
    Z     = np.hstack([X, M])   # [X | M]

    eta_hat_ikj    = float(res[3])
    beta_hat_ik    = float(res[0])
    beta_hat_kj   = float(res[1])
    beta_hat_jY   = float(res[2])

    # ---------- build designs ----------
    # ---- 1) X_k ~ [C, X_i, pa(X_i)] ----
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)

    # ---- 2) M_j ~ [C, X_k, pa(X_k)] ----
    pa_k = np.flatnonzero(np.abs(B[k, :q+p]) > tol)  # parents of Xk (row i)
    pa_k = pa_k[pa_k != k]                                    # drop Xk itself
    X_s2_parts = [C, Z[:, [k]]]
    if pa_k.size:
        X_s2_parts.append(Z[:, pa_k])
    X_s2 = np.hstack(X_s2_parts)

    # ---- 3) Y ~ [C, X(all), M_j, pa(M_j)] ----
    
    # parents of Mj from big DAG, then exclude C/X by keeping only mediator parents (>= q) and drop Mj itself
    pa = np.where(np.abs(B[q + j, :q + p]) > tol)[0]
    pa_M = np.unique(pa[(pa >= q) & (pa != q + j)])       # indices in 0..q+p-1; unique removes repeats

    # design in your desired order: {C, X(all), Mj, pa(Mj)\{C,X}}
    X_s3 = np.hstack([C, X, Z[:, [q + j]], Z[:, pa_M]])

    # ---------- center designs & targets ----------
    def center(A):
        mu = A.mean(axis=0, keepdims=True)
        return A - mu, mu

    X_s1c, _ = center(X_s1)
    X_s2c, _ = center(X_s2)
    X_s3c, _ = center(X_s3)
    Xk_c,  _ = center(Xk)
    Mj_c,  _ = center(Mj)
    Y_c,   _ = center(Y)

    # ---------- Σ and its inverse ----------
    Sigma1 = (X_s1c.T @ X_s1c) / n
    Sigma2 = (X_s2c.T @ X_s2c) / n
    Sigma3 = (X_s3c.T @ X_s3c) / n
    Sig1_inv = np.linalg.inv(Sigma1)
    Sig2_inv = np.linalg.inv(Sigma2)
    Sig3_inv = np.linalg.inv(Sigma3)
    # ---------- coefficients (via Σ^{-1}Cov) & residuals ----------
    # FIX 1: target is Xk in (1)
    b1 = Sig1_inv @ ((X_s1c.T @ Xk_c) / n) #essentially beta_hat=(xtx)_inv*xty
    r1 = (Xk_c - X_s1c @ b1).ravel()

    # FIX 2: target is Mj in (2)
    b2 = Sig2_inv @ ((X_s2c.T @ Mj_c) / n)
    r2 = (Mj_c - X_s2c @ b2).ravel()

    # FIX 3: target is Y in (3)
    b3 = Sig3_inv @ ((X_s3c.T @ Y_c) / n)
    r3 = (Y_c - X_s3c @ b3).ravel()

    # ---------- IF “score” coordinates ----------
    # With centering, Z*(coord=k) = e_k^T Σ^{-1} x_r = (x_r^T Σ^{-T})_k
    Z1_all = (X_s1c @ Sig1_inv.T)[:, t]  # Xi is at column t in X_s1
    Z2_all = (X_s2c @ Sig2_inv.T)[:, t] #  Xk is at column t in X_s2
    Z3_all = (X_s3c @ Sig3_inv.T)[:, t + q] # Mj is at column t+q in X_s3

    Z_ik = Z1_all * r1
    Z_kj = Z2_all * r2
    Z_jY = Z3_all * r3

    # ---------- IF combo & SE ----------
    IF = beta_hat_ik*beta_hat_kj*Z_jY+beta_hat_ik*beta_hat_jY*Z_kj+beta_hat_kj*beta_hat_jY*Z_ik
    se = np.sqrt(np.sum(IF**2)) / n

    ci_lower = eta_hat_ikj - _critical_value(alpha) * se
    ci_upper = eta_hat_ikj + _critical_value(alpha) * se
    return ci_lower, ci_upper, se

