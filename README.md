# H-IME

Hierarchical individual mediation effect estimation for multiple exposures and mediators under a linear structural equation model (LSEM).

**Private development version.** This update retains corrected intercept handling and standardizes all X/M residuals (including originally binary variables) after covariate residualization when requested. Do not interpret old and new learned graphs as interchangeable.

## Installation

From a local clone:
```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Analysis

Pass complete-case, numeric inputs in the original intended analysis units. Do not supply a constant column. Encode confounders before analysis: binary indicators may use 0/1, nominal categories should use K-1 dummy columns (one reference category omitted), and ordinal variables may be coded numerically if a linear adjustment is intended. The package does not automatically dummy-code or infer categorical variables. Use unique column names and matching pandas indices.

```python
from hime import HIME

model = HIME(lambda1=0.1, dag_threshold=0.05,
             standardize_dag=True)
model.fit(X, M, Y, C)  # n x q, n x p, n-vector, n x t (or None)
results = model.summary()
results.to_csv("hime_effects.csv", index=False)
model.graph_support_.iloc[:-1, :-1].astype(int).to_csv("xm_support.csv")
model.adjacency_.to_csv("estimated_dag.csv")
model.plot_heatmap(binary=True, save_path="graph_support.png")
model.plot_dag(save_path="graph_dag.svg")
```

Standardization affects **only** graph learning, and happens **after** regressing each original X/M column on the original C with an intercept. With `standardize_dag=True`, all X/M residual columns are centered and scaled using their own sample SD (ddof=1), including residuals of originally binary variables. No binary exemption is applied. C is never standardized; Y never enters NOTEARS. `standardize_dag=False` disables scaling, but **not residualization or intercepts**.

All regressions include an intercept, internally using one OLS helper. After residualization and optional residual scaling, NOTEARS is fitted and thresholded; the selected parent sets are then frozen. Refit X/M, fit Y on C and all X/M, and estimate the adjusted path coefficients on the original analysis scale. Influence functions use the same fitted regression residuals and full intercept design; the joint delta method accounts for covariance between path component estimates. No `center_data` option remains. Intercepts are nuisance parameters, not represented as edges.

## Parameters

| Argument | Default | Meaning |
| --- | --- | --- |
| lambda1 | 0.1 | L1 penalty for NOTEARS |
| dag_threshold | 0.05 | Minimum absolute initial graph weight before refit |
| max_iter | 100 | Maximum outer augmented-Lagrangian iterations |
| h_tol | 1e-8 | Acyclicity tolerance |
| rho_max | 1e16 | Penalty cap |
| standardize_dag | True | Standardize all X/M residuals after adjustment, solely for graph learning |
| alpha | 0.05 | Two-sided normal Wald CI level |
| se_tol | 1e-12 | Near-zero SE reporting tolerance |

The `center_data` and `dag_unscaled` options from previous development versions are removed. Remove both from existing calls. This change preserves the no-standardization workflow and fixed-graph inference; fresh standardized DAGs can differ from those learned by scaling before adjustment.

## Results and graph reuse

`summary()` returns all Type I, II and III estimates, path coefficients, standard errors, confidence bounds and nominal (unadjusted) p-values. Type II/III exclude i=k. Use `summary("Type I")` to select an effect type. Near-zero SE produces missing Wald p-values and an explicit diagnostic. At alpha=.05 the CI uses 1.96 as in the manuscript. Always interpret inference under the manuscript's identification, adjustment-set and asymptotic regularity assumptions; graph selection uncertainty is not fully accounted for. Binary variables used as regression responses are fitted by OLS (linear probability models); support for such numerical inputs is not a general theoretical guarantee for mixed discrete/continuous causal models.

`graph_support_` (binary) and `adjacency_` (original-scale edge coefficients) are DataFrames with children in rows and parents in columns. The outcome regression includes all X/M; Y does not participate in NOTEARS. Thresholding is applied before refit, not on the original-scale refitted coefficients. Plots filter only their display and do not change the fitted graph or effects.

To reproduce an analysis conditional on a saved graph, supply the X/M support:
```python
import pandas as pd

S = pd.read_csv("xm_support.csv", index_col=0)
other = HIME().fit(X, M, Y, C, dag_support=S)
```
The matrix must have exactly matching X/M names and order, no loops, no M-to-X edges, and no cycles. Supplied support skips graph learning; coefficients and inference are recomputed with intercepts. Save both support and the software/data preprocessing configuration for reproducibility.

NOTEARS optimization is nonconvex and can be numerically sensitive even to tiny floating-point differences. Do not tune the threshold to recover historical results. Separate graph-relearning comparisons from fixed-graph regression/inference checks.

## Development

```bash
python examples/quickstart.py
python -m unittest discover -s tests -v
```

Tests check explicit-intercept OLS, residual-first standardization, scaling of originally binary X/M residuals, covariate recoding invariance, and scale/translation invariance with a fixed graph. Original simulations and protected data are not package features. Use a separate, private analysis directory for paper-specific verification outputs.

## Attribution

The constrained optimizer adapts NOTEARS (Zheng et al., 2018), and H-IME builds on the IME literature. Manuscript citation, complete author list, software provenance and licensing review are pending before public distribution. No new license is asserted by this private development update.
