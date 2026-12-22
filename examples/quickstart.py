"""Small synthetic-data example; not a replication of paper scenarios."""
import numpy as np
import pandas as pd
from hime import HIME

rng = np.random.default_rng(1234)
n = 400
C = pd.DataFrame(rng.normal(size=(n,1)), columns=["C1"])
X1 = .4*C.C1.to_numpy() + rng.normal(size=n)
X2 = .7*X1 + rng.normal(size=n)
X = pd.DataFrame({"X1":X1, "X2":X2})
M1 = .9*X1 + rng.normal(size=n)
M2 = -.6*X2 + .4*M1 + rng.normal(size=n)
M = pd.DataFrame({"M1":M1, "M2":M2})
Y = pd.Series(.5*M1 - .4*M2 + .2*X2 + rng.normal(size=n), name="Y")
model = HIME(standardize_dag=True).fit(X, M, Y, C)
print(model.summary().to_string(index=False))
model.plot_heatmap(save_path="example_output/heatmap.pdf")
model.plot_dag(save_path="example_output/dag.pdf")
