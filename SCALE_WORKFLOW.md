# Corrected scale and intercept workflow

Supersedes the previous SCALE_WORKFLOW.md. There is no legacy/no-intercept or center_data option in the corrected package.

1. Input original-scale data.
2. If standardize_dag=True (default), standardize only continuous C/X/M learning columns (exclude binary and dag_unscaled names).
3. Fit each learning X/M on C **with an intercept**, then apply constrained NOTEARS to the residual matrix.
4. Threshold once and freeze X/M support.
5. Refit selected parents and C, and fit Y on all X/M/C, **with intercepts on the original scale**.
6. Estimate all adjusted component regressions on the original scale using the same OLS helper, then compute the full-design influence function using the corresponding residuals and joint product delta method.

Use HIME(standardize_dag=False) to disable scaling, not intercepts.
Do not add a constant column yourself; the package supplies it.
For exact within-graph comparisons, save and supply graph_support_.iloc[:-1,:-1].
See README.md for API usage. The repository's plotting.py is intentionally not overwritten by this correction.
