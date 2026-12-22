# H-IME

Hierarchical individual mediation effect estimation for multiple exposures and mediators under a linear structural equation model (LSEM).

**Private development version.** This update corrects the intercept handling of the earlier implementation. Do not interpret old and new results as interchangeable.

## Installation

From a local clone:
```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Analysis

Pass complete-case, numeric inputs in the original intended analysis units. Do not supply a constant column. Binary/ordinal variables should be encoded before analysis. Use unique column names and matching pandas indices.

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

Standardization affects **only** graph learning. Continuous C/X/M variables are standardized using sample SD (ddof=1); two-level variables retain their original scale. Use `dag_unscaled=["education"]` (or other column names) to exempt ordinal variables. `standardize_dag=False` disables scaling, but **not intercepts**.

All regressions include an intercept, internally using one OLS helper. Covariate residualization is performed on the learning-scale arrays; the selected parent sets are then frozen. Refit X/M, fit Y on C and all X/M, and estimate the adjusted path coefficients on the original analysis scale. Influence functions use the same fitted regression residuals and full intercept design; the joint delta method accounts for covariance between path component estimates. No `center_data` option remains. Intercepts are nuisance parameters, not represented as edges.

## Parameters

| Argument | Default | Meaning |
| --- | --- | --- |
| lambda1 | 0.1 | L1 penalty for NOTEARS |
| dag_threshold | 0.05 | Minimum absolute initial graph weight before refit |
| max_iter | 100 | Maximum outer augmented-Lagrangian iterations |
| h_tol | 1e-8 | Acyclicity tolerance |
| rho_max | 1e16 | Penalty cap |
| standardize_dag | True | Scale continuous variables only for learning |
| dag_unscaled | () | Named columns exempt from graph-learning scaling |
| alpha | 0.05 | Two-sided normal Wald CI level |
| se_tol | 1e-12 | Near-zero SE reporting tolerance |

The `center_data` option from previous development versions is removed. Remove it from calls, including examples.

## Results and graph reuse

`summary()` returns all Type I, II and III estimates, path coefficients, standard errors, confidence bounds and nominal (unadjusted) p-values. Type II/III exclude i=k. Use `summary("Type I")` to select an effect type. Near-zero SE produces missing Wald p-values and an explicit diagnostic. At alpha=.05 the CI uses 1.96 as in the manuscript. Always interpret inference under the manuscript's identification, adjustment-set and asymptotic regularity assumptions; graph selection uncertainty is not fully accounted for.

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

This update replaces the obsolete legacy comparison test (which checked no-intercept estimators) with tests of explicit-intercept OLS, centered-slope equivalence, scale/translation invariance and separated learning/refit inputs. Original simulations and protected data are not package features. Use a separate, private analysis directory for paper-specific verification outputs.

## Attribution

The constrained optimizer adapts NOTEARS (Zheng et al., 2018), and H-IME builds on the IME literature. Manuscript citation, complete author list, software provenance and licensing review are pending before public distribution. No new license is asserted by this private development update.
