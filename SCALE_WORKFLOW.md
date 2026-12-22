# Residual-first DAG learning with original-scale inference

1. Input original-scale numeric X, M, Y, C. Encode categorical C before fitting (K-1 dummy columns for K unordered categories); do not include an intercept column.
2. Fit each original X/M column on original C with an intercept, forming residuals R_j = Z_j - fitted(Z_j | C).
3. If standardize_dag=True (default), center and standardize every X/M residual column by its own sample SD (ddof=1), including originally binary variables. No binary exemption is applied. C and Y are never standardized. False skips only residual scaling.
4. Apply constrained NOTEARS to the resulting residual matrix, threshold once, and freeze X/M support.
5. Refit selected parents and C, and fit Y on all X/M/C, with intercepts on the original scale.
6. Estimate all adjusted component regressions on the original scale using the same OLS helper; compute the full-design influence function and joint product delta method.

Remove dag_unscaled and center_data from old calls. Binary responses still use OLS; this is not a general mixed-data LSEM extension.
For within-graph comparisons, save and supply graph_support_.iloc[:-1,:-1].
With standardize_dag=False, learning is unchanged relative to the previous corrected implementation.
The standalone simulations are unchanged. The repository's plotting.py is intentionally not overwritten.
