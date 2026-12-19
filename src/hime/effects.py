"""H-IME path-product estimators; extracted from the manuscript code.

Arrays use zero-based indices internally. B[child, parent] is the refitted
coefficient matrix, not the parent-by-child NOTEARS matrix.
"""
import numpy as np

def estimate_type1(C, X, M, Y, B, i, j, tol=1e-12):
    """Estimate H-IME Type 1; return path coefficients and their product."""
    n, t = C.shape
    q, p = X.shape[1], M.shape[1]
    Z = np.hstack([X, M])                   # columns: 0..q-1 = X, q..q+p-1 = M
    Y = Y.reshape(-1, 1)

    # ---- 1) M_j ~ [C, X_i, pa(X_i)] ----
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)
    beta_hat_ij = float(np.linalg.lstsq(X_s1, Z[:, [q + j]], rcond=None)[0][t, 0])  # Xi is at col t

    # ---- 2) Y ~ [C, X(all), M_j, pa(M_j)] ----
    
    # parents of Mj from big DAG, then exclude C/X by keeping only mediator parents (>= q) and drop Mj itself
    pa = np.where(np.abs(B[q + j, :q + p]) > tol)[0]
    pa_M = np.unique(pa[(pa >= q) & (pa != q + j)])       # indices in 0..q+p-1; unique removes repeats

    # design in your desired order: {C, X(all), Mj, pa(Mj)\{C,X}}
    X_s2 = np.hstack([C, X, Z[:, [q + j]], Z[:, pa_M]])

    # Mj’s coefficient is at column t + q
    beta_hat_jY = float(np.linalg.lstsq(X_s2, Y, rcond=None)[0][t + q, 0])
    
    eta_j_hat = beta_hat_ij * beta_hat_jY
    return beta_hat_ij, beta_hat_jY, float(eta_j_hat)

def estimate_type2(C, X, M, Y, B, i, k, tol=1e-12):
    """Estimate H-IME Type 2; return path coefficients and their product."""
    n, t = C.shape
    q, p = X.shape[1], M.shape[1]
    Z = np.hstack([X, M])                   # columns: 0..q-1 = X, q..q+p-1 = M
    Y = Y.reshape(-1, 1)

    # ---- 1) X_k ~ [C, X_i, pa(X_i)] ----
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)
    beta_hat_ik = float(np.linalg.lstsq(X_s1, Z[:, [k]], rcond=None)[0][t, 0])  

    # ---- 2) Y ~ [C, X_k, pa(X_k)] ----
    pa_k = np.flatnonzero(np.abs(B[k, :q+p]) > tol)  # parents of Xk (row i)
    pa_k = pa_k[pa_k != k]                                    # drop Xk itself
    X_s2_parts = [C, Z[:, [k]]]
    if pa_k.size:
        X_s2_parts.append(Z[:, pa_k])
    X_s2 = np.hstack(X_s2_parts)
    beta_hat_kY = float(np.linalg.lstsq(X_s2, Y, rcond=None)[0][t, 0])
    
    eta_ik_hat = beta_hat_ik * beta_hat_kY
    return beta_hat_ik, beta_hat_kY, float(eta_ik_hat)

def estimate_type3(C, X, M, Y, B, i, k, j, tol=1e-12):
    """Estimate H-IME Type 3; return path coefficients and their product."""
    n, t = C.shape
    q, p = X.shape[1], M.shape[1]
    Z = np.hstack([X, M])                   # columns: 0..q-1 = X, q..q+p-1 = M
    Y = Y.reshape(-1, 1)

    # ---- 1) X_k ~ [C, X_i, pa(X_i)] ----
    pa_i = np.flatnonzero(np.abs(B[i, :q+p]) > tol)  # parents of Xi (row i)
    pa_i = pa_i[pa_i != i]                                    # drop Xi itself
    X_s1_parts = [C, Z[:, [i]]]
    if pa_i.size:
        X_s1_parts.append(Z[:, pa_i])
    X_s1 = np.hstack(X_s1_parts)
    beta_hat_ik = float(np.linalg.lstsq(X_s1, Z[:, [k]], rcond=None)[0][t, 0])  # Xk is at col k

    # ---- 2) M_j ~ [C, X_k, pa(X_k)] ----
    pa_k = np.flatnonzero(np.abs(B[k, :q+p]) > tol)  # parents of Xk (row i)
    pa_k = pa_k[pa_k != k]                                    # drop Xk itself
    X_s2_parts = [C, Z[:, [k]]]
    if pa_k.size:
        X_s2_parts.append(Z[:, pa_k])
    X_s2 = np.hstack(X_s2_parts)
    beta_hat_kj = float(np.linalg.lstsq(X_s2, Z[:, [q + j]], rcond=None)[0][t, 0]) 

    # ---- 3) Y ~ [C, X(all), M_j, pa(M_j)] ----
    
    # parents of Mj from big DAG, then exclude C/X by keeping only mediator parents (>= q) and drop Mj itself
    pa = np.where(np.abs(B[q + j, :q + p]) > tol)[0]
    pa_M = np.unique(pa[(pa >= q) & (pa != q + j)])       # indices in 0..q+p-1; unique removes repeats

    # design in your desired order: {C, X(all), Mj, pa(Mj)\{C,X}}
    X_s3 = np.hstack([C, X, Z[:, [q+j]], Z[:, pa_M]])

    # Mj’s coefficient is at column t + q
    beta_hat_jY = float(np.linalg.lstsq(X_s3, Y, rcond=None)[0][t + q, 0])
    
    eta_ikj_hat = beta_hat_ik * beta_hat_kj*beta_hat_jY
    return beta_hat_ik, beta_hat_kj,beta_hat_jY, float(eta_ikj_hat)

