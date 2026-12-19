# H-IME

A research Python package for hierarchical individual mediation effect estimation with multiple exposures and mediators using hierarchy-constrained DAG learning under a linear structural equation model (LSEM).

**Development version 0.1.0.** This repository is intended for private development and manuscript verification; a public PyPI release and licensing review are pending.

## Installation (from a local clone)

```bash
python -m pip install -e .
```

## Usage

```python
from hime import HIME

# X: n x q continuous exposures; M: n x p continuous mediators
# Y: n-vector (or n x 1), C: n x t baseline covariates (or None).
model = HIME(dag_threshold=0.05, center_data=True)
model.fit(X, M, Y, C)

results = model.summary()
results.to_csv("hime_effects.csv", index=False)
model.adjacency_.to_csv("estimated_dag.csv")
model.plot_heatmap(save_path="graph_heatmap.pdf")
model.plot_dag(save_path="graph_dag.pdf")
```

Alternatively, run `python examples/quickstart.py` using simulated data. With pandas DataFrames, variable names label results and plots automatically; all pandas input indices must align exactly. Supply numeric complete-case arrays; categorical covariates must be encoded beforehand. Do not add an intercept/constant column. Centered `[C, X, M]` must have full column rank, and n must exceed its number of columns. No missing-data imputation is performed.

## Parameters

| Argument | Default | Meaning |
|---|---:|---|
| `lambda1` | 0.1 | L1 penalty for NOTEARS |
| `dag_threshold` | 0.05 | Minimum absolute learned weight before OLS refit (for X/M graph) |
| `max_iter` | 100 | Maximum outer augmented-Lagrangian iterations |
| `h_tol` | 1e-8 | Acyclicity tolerance |
| `rho_max` | 1e16 | Penalty cap |
| `alpha` | 0.05 | Two-sided Wald CI significance level |
| `center_data` | False | Center C, X, M, Y before all estimation |
| `se_tol` | 1e-12 | Reporting tolerance for near-zero SE; not used in estimation |

The manuscript functions use uncentered OLS point estimates and centered influence-function regressions. The default `center_data=False` reproduces that legacy convention; for real data with nonzero means, `center_data=True` is recommended for consistency between point estimates and influence-function regression targets. This option can therefore change results compared with historical manuscript runs. At alpha=.05 the CI retains the manuscript's rounded 1.96 multiplier. Other alpha values use the normal quantile; p-values always use a two-sided normal Wald test and can differ at the narrow rounded CI boundary. When SE is at or below the configurable absolute se_tol, Wald p-values and reject_zero are reported missing and inference_status is near_zero_se. The original estimate, SE and CI are retained for reproducibility; a tiny interval should not be interpreted as reliable evidence against zero. This diagnostic uses the units of the effect. Inference uses the refitted graph with the original numerical support tolerance (1e-12), and the refitting stage retains its original numerical tolerance (1e-8), distinct from the user-controlled initial DAG threshold.

## Returned effects

`summary()` returns a table with Type I (i,j), Type II (i,k) and Type III (i,k,j) estimates, standard errors, CI bounds, p-values and path component estimates. The indices i, k, j in the results table are one-based (Python array indices inside lower-level routines are zero-based). Type II and III exclude i=k. `summary("Type III")` filters to one type. H-IME estimates path products using the manuscript's DAG-specific adjustment sets and influence-function calculation.

`adjacency_` is a pandas DataFrame ordered X, M, Y, where **rows are children and columns are parents**. No mediator-to-exposure edges, self-loops, or outgoing Y edges are allowed. Y is a sink estimated by OLS from all X/M and C; dag_threshold is not applied a second time to refitted outcome coefficients. A cyclic estimated graph raises an error rather than silently changing the estimated graph. The IF uncertainty relies on the manuscript's identification and relevant adjustment-set recovery assumptions; sample graph learning uncertainty is not fully accounted for. This version is for the continuous linear model, not binary/survival outcomes or general nonlinear causal inference.

## Figures

```python
model.plot_heatmap(binary=True, save_path="graph_support.png")
model.plot_dag(show_weights=True, save_path="graph_dag.svg")
# Optional induced subgraph for readability:
model.plot_dag(exposures=["X1"], mediators=["M1"], min_weight=0.1)
```

Both return Matplotlib Figure objects. PDF, PNG and SVG exports are supported. The displayed subgraph/weight filter never changes estimates. The arrows are model-estimated under the method's assumptions, not independent proof of causality.

## Development / reproducibility

```bash
python -m unittest discover -s tests -v
```

The optional manuscript numerical comparison reads the private reference file at `research_reference/Simulation_IN_Lowdim_complete.py` if present; otherwise it skips. The simulation comparator (unconstrained IME), true effects, Monte Carlo evaluation, original datasets and SLURM configuration are not installed package features.

## Method and attribution

H-IME manuscript citation and complete author list will be added once agreed by the research team. The constrained optimizer is adapted from the research implementation of NOTEARS (Zheng, Aragam, Ravikumar and Xing, 2018, *DAGs with NO TEARS: Continuous Optimization for Structure Learning*). The mediated effect methodology builds on the IME literature; manuscript references should be added to the release. Before moving from a private development repository to a public distribution, review all third-party code provenance and licensing obligations, including any copied NOTEARS source and required notices. No new license is asserted by this development scaffold.
