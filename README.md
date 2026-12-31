# H-IME

**Hierarchical individual mediation effect estimation for multiple exposures and mediators**

H-IME is a Python package for causal mediation analysis under a hierarchical linear structural equation model (LSEM). It combines constrained directed acyclic graph (DAG) learning, graph-based refitting, and statistical inference for three types of mediation effects.

**Development version** · Python 3.10+ · [Quick start](#quick-start) · [Jupyter tutorial](tutorials/HIME_tutorial.ipynb) · [Parameters](#parameters) · [Outputs](#outputs)

## Overview

H-IME allows complex causal relationships both **among exposures** and **among mediators**, while imposing the assumed exposure–mediator–outcome hierarchy. Baseline covariates are used for adjustment. 

<p align="center">
  <a href="docs/images/hime_model.webp">
    <img src="docs/images/hime_model.webp" alt="Hierarchical causal model with baseline covariates C, multiple exposures X, multiple mediators M, and outcome Y" width="76%">
  </a>
</p>

The method estimates:

| Effect type | Causal pathway |
|---|---|
| Type I | $X_i \Rightarrow M_j \Rightarrow Y$ |
| Type II | $X_i \Rightarrow X_k \Rightarrow Y$ |
| Type III | $X_i \Rightarrow X_k \Rightarrow M_j \Rightarrow Y$ |

Here, $\Rightarrow$ represents all directed causal paths between two nodes, rather than a single direct edge.

### Three types of H-IMEs

Under the hierarchical LSEM, H-IME characterizes
three types of mediation effects:

- **Type I:** The contribution of all causal paths from $X_i$ to $Y$ that pass through mediator $M_j$.

- **Type II:** The contribution of all causal paths from $X_i$ to $Y$ that pass through downstream exposure $X_k$.

- **Type III:** The contribution of all causal paths from $X_i$ to $Y$ that pass through both downstream exposure $X_k$ and mediator $M_j$.

## Installation

Clone the development branch (repository access is required at this stage), then install:

```bash
git clone -b package-dev https://github.com/ruohan-l/H-IME.git
cd H-IME
python -m pip install -e .
```

Dependencies: NumPy, SciPy, pandas and Matplotlib. Python 3.10 or later is required.

## Quick start

Pass sample-aligned numerical data in the original analysis units:

| Input | Shape | Description |
| --- | --- | --- |
| `X` | n × q | Exposures |
| `M` | n × p | Mediators |
| `Y` | n | One outcome |
| `C` | n × t | Baseline covariates; optional (`None`) |

Use unique variable names, matching row indices, finite values, and complete cases. Encode categorical covariates using reference-level dummy coding where appropriate. Do not add an intercept column; the package handles intercepts internally.

The following code assumes that the four inputs have been prepared:

```python
from hime import HIME

model = HIME(
    lambda1=0.1,
    dag_threshold=0.05,
    standardize_dag=True,
    alpha=0.05,
).fit(X, M, Y, C)

results = model.summary()
print(results.head())
```

**Want a reproducible example?** Open [HIME_tutorial.ipynb](tutorials/HIME_tutorial.ipynb), which generates synthetic data and walks through fitting, visualization, interpretation and export. To run interactively:

```bash
python -m pip install jupyterlab
jupyter lab tutorials/HIME_tutorial.ipynb
```

## Visualize the estimated graph

```python
import matplotlib.pyplot as plt

model.plot_heatmap(binary=True)
plt.show()

model.plot_heatmap(binary=False)
plt.show()

model.plot_dag()
plt.show()
```

<table>
  <tr>
    <td align="center" width="50%"><strong>Binary heatmap</strong><br><img src="docs/images/example_binary.png" alt="Binary adjacency heatmap" width="100%"></td>
    <td align="center" width="50%"><strong>Signed heatmap</strong><br><img src="docs/images/example_signed.png" alt="Signed adjacency heatmap" width="100%"></td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/example_dag.png" alt="Estimated hierarchical DAG for the synthetic tutorial example" width="100%">
</p>

*Example outputs use synthetic data (two exposures, two mediators, one outcome).*

The binary heatmap displays selected graph support. The signed heatmap uses discrete colors for positive and negative refitted coefficients; color intensity does not encode coefficient magnitude. A selected edge with a coefficient exactly equal to zero is gray. In the DAG, arrow colors distinguish edge types, not signs or statistical significance. Rows in the matrices are children; columns are parents. 

### Outcome-edge filtering

The outcome regression includes all exposures and mediators, adjusting for baseline covariates. By default, edges from exposures and mediators to the outcome are displayed only when their corresponding regression coefficients have a two-sided p-value below 0.05.

The parameter `y_p_threshold` controls this threshold for both heatmaps and DAG visualization.

```python
# Default threshold (p < 0.05)
model.plot_heatmap(binary=True)
model.plot_heatmap(binary=False)
model.plot_dag()

# Custom threshold (p < 0.01)
model.plot_dag(y_p_threshold=0.01)

# Disable p-value filtering
model.plot_dag(y_p_threshold=None)

# Inspect outcome regression p-values
print(model.y_pvalues_)
```

This filtering applies only to edges pointing to the outcome. Edges among exposures and mediators remain determined by DAG learning. Filtering affects visualization only and does not change the estimated adjacency matrix, mediation effect estimates, or statistical inference.

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `lambda1` | 0.1 | L1 penalty in DAG learning |
| `dag_threshold` | 0.05 | Absolute learned-weight cutoff, before refitting |
| `standardize_dag` | True | Scale covariate-adjusted X/M residuals for graph learning only |
| `alpha` | 0.05 | Significance level for two-sided confidence intervals and tests |
| `max_iter` | 100 | Maximum outer optimization iterations |
| `h_tol` | 1e-8 | Acyclicity tolerance |
| `rho_max` | 1e16 | Augmented-Lagrangian penalty cap |

After learning, the selected X/M graph is refitted using OLS on the input scale. Turning off `standardize_dag` disables residual scaling, not covariate adjustment or intercepts.

## Outputs

| Interface | Returned object |
| --- | --- |
| `model.summary()` | Type I, II and III effect estimates, component coefficients, SEs, confidence intervals and nominal p-values |
| `model.summary("Type I")` | One effect type (also accepts `"Type II"` or `"Type III"`) |
| `model.graph_support_` | Labeled binary adjacency matrix |
| `model.adjacency_` | Labeled original-scale refitted edge coefficients |
| `model.plot_heatmap(binary=True)` | Binary adjacency figure |
| `model.plot_heatmap(binary=False)` | Signed adjacency figure |
| `model.plot_dag()` | Hierarchical arrow diagram |

Export the results and save figures:

```python
model.summary().to_csv("hime_effects.csv", index=False)
model.adjacency_.to_csv("estimated_dag.csv")
model.graph_support_.astype(int).to_csv("graph_support.csv")

model.plot_heatmap(binary=True, save_path="graph_support.png")
model.plot_heatmap(binary=False, save_path="graph_signed.png")
model.plot_dag(save_path="graph_dag.svg")
```

Type II and III rows that violate the fitted exposure ancestry are hidden by default. Use `model.summary(include_structural_zeros=True)` for a complete table, including graph-implied zeros. A genuine zero SE has no defined Wald p-value. Full inference conventions and graph reuse are documented in [method notes](docs/method_notes.md).

## Reuse an estimated X/M graph

```python
import pandas as pd

model.graph_support_.iloc[:-1, :-1].astype(int).to_csv("xm_support.csv")
support = pd.read_csv("xm_support.csv", index_col=0)
refitted = HIME().fit(X, M, Y, C, dag_support=support)
```

Supplying the X/M support bypasses graph learning and refits the same selected parent sets. Labels and order must match X and M.

## Statistical considerations

H-IME is developed for the hierarchical LSEM. Causal interpretation requires the identification assumptions in the manuscript; an observationally learned DAG does not by itself establish a causal ordering. Inference is conditional on the estimated or supplied adjustment structure and does not fully account for DAG selection. Outputs use nominal p-values. Binary responses, if supplied, are treated as numerical outcomes in OLS rather than modeled with a general mixed-data causal model. See [method notes](docs/method_notes.md) for further limitations, numerical considerations, and zero-SE handling.

## Development

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Citation and attribution

H-IME manuscript citation and licensing information will be finalized before public release. The constrained graph learning implementation adapts NOTEARS (Zheng et al., 2018). Source and licensing review are pending; no new license is asserted here.
