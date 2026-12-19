import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

# Headless test rendering only. Package imports do not override user backend.
os.environ.setdefault("MPLBACKEND", "Agg")
from hime import HIME
from hime.dag import build_hierarchy_mask, is_acyclic

def synthetic():
    rng = np.random.default_rng(1234)
    n = 400
    C = rng.normal(size=(n,1))
    X1 = .4*C[:,0] + rng.normal(size=n)
    X2 = .7*X1 + rng.normal(size=n)
    X = np.column_stack([X1,X2])
    M1 = .9*X1 + rng.normal(size=n)
    M2 = -.6*X2 + .4*M1 + rng.normal(size=n)
    M = np.column_stack([M1,M2])
    Y = (.5*M1 - .4*M2 + .2*X2 + rng.normal(size=n)).reshape(-1,1)
    return C,X,M,Y

class TestHIME(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C,cls.X,cls.M,cls.Y=synthetic()
        cls.model = HIME().fit(pd.DataFrame(cls.X,columns=["E1","E2"]),
                               pd.DataFrame(cls.M,columns=["M1","M2"]),
                               pd.Series(cls.Y[:,0],name="Y"),cls.C)

    def test_output(self):
        m=self.model
        counts=m.summary().groupby("type").size().to_dict()
        self.assertEqual(counts,{"Type I":4,"Type II":2,"Type III":4})
        self.assertEqual(len(m.summary("Type I")),4)
        self.assertEqual(m.node_names_,["E1","E2","M1","M2","Y"])
        self.assertTrue(np.isfinite(m.summary()[["estimate","se","ci_lower","ci_upper"]]).all().all())
        B=m.adjacency_.to_numpy()
        np.testing.assert_array_equal(B[:2,2:4],0)
        np.testing.assert_array_equal(B[:,-1],0)
        self.assertTrue(is_acyclic(B))
        self.assertTrue(build_hierarchy_mask(2,2)[2:,:2].all())

    def test_figures(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as td:
            t=Path(td)
            for fig in (self.model.plot_heatmap(save_path=t/"heatmap.pdf"),
                        self.model.plot_heatmap(binary=True,save_path=t/"support.png"),
                        self.model.plot_dag(show_weights=True,save_path=t/"dag.svg"),
                        self.model.plot_dag(exposures=["E1"],mediators=["M2"])):
                plt.close(fig)
            for name in ("heatmap.pdf","support.png","dag.svg"):
                self.assertGreater((t/name).stat().st_size,100)

    def test_validation(self):
        with self.assertRaises(ValueError):
            HIME(dag_threshold=-1)
        with self.assertRaises(ValueError):
            HIME().fit(self.X,self.M,self.Y,np.ones((len(self.X),1)))

    def test_threshold_and_alpha(self):
        m=HIME(dag_threshold=10,alpha=.10,center_data=True).fit(self.X,self.M,self.Y,None)
        np.testing.assert_array_equal(m.adjacency_.to_numpy()[:-1,:-1],0)
        r=m.summary()
        self.assertTrue(np.isfinite(r["se"]).all())

    def test_legacy_comparison(self):
        p=Path(__file__).resolve().parents[1]/"research_reference"/"Simulation_IN_Lowdim_complete.py"
        if not p.exists():
            self.skipTest("Private reference code not present")
        spec=importlib.util.spec_from_file_location("legacy_low",p)
        ref=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        C,X,M,Y=self.C,self.X,self.M,self.Y
        B=ref.Hongzhe_kc_B_T_est(C,X,M,Y,lambda1=.1,loss_type="l2",
                                 max_iter=100,h_tol=1e-8,rho_max=1e16,
                                 mask_forbid=ref.build_forbid_mask_XM(2,2))
        np.testing.assert_allclose(self.model.adjacency_,B,rtol=1e-8,atol=1e-10)
        functions={"Type I":(ref.cal_eta_ij,ref.cal_eta_ci),
                   "Type II":(ref.cal_eta_ik,ref.cal_eta_ci_ik),
                   "Type III":(ref.cal_eta_ikj,ref.cal_eta_ci_ikj)}
        for r in self.model.summary().itertuples():
            idx=tuple(int(x)-1 for x in r.effect.split("_")[1:])
            est,ci=functions[r.type]
            ans=est(C,X,M,Y,B,*idx)
            lo,hi,se=ci(C,X,M,Y,ans,B,*idx)
            np.testing.assert_allclose([r.estimate,r.se,r.ci_lower,r.ci_upper],
                                       [ans[-1],se,lo,hi],rtol=1e-8,atol=1e-10)

if __name__=="__main__":
    unittest.main()
