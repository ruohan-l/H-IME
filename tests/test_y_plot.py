import unittest
import numpy as np
from scipy.stats import t
from hime import HIME
from matplotlib import pyplot as plt

class TestYPlot(unittest.TestCase):
    def test_filter(self):
        rng = np.random.default_rng(42)
        c,x1,x2,m1,m2,e = rng.normal(size=(6,150))
        y = c + x1 - m1 + e
        x,m = np.c_[x1,x2],np.c_[m1,m2]
        graph = np.zeros((4,4))
        graph[2,0] = 1
        fit = HIME().fit(x,m,y,c[:,None],dag_support=graph)
        a = np.c_[np.ones(len(c)),c,x,m]
        b = np.linalg.lstsq(a,y,rcond=None)[0]
        se = np.sqrt(np.diag(np.linalg.inv(a.T@a))*np.sum((y-a@b)**2)/144)
        np.testing.assert_allclose(fit.y_pvalues_,2*t.sf(abs(b[2:]/se[2:]),144),atol=1e-13)
        original = fit.adjacency_.copy()
        support = fit.graph_support_.copy()
        before = fit.summary()
        fit.y_pvalues_.iloc[:] = [.01,.05,.08,np.nan]
        for kw,expected in [({},[1,0,0,0]),(dict(y_p_threshold=.1),[1,1,1,0]),
                            (dict(y_p_threshold=None),[1,1,1,1])]:
            w,s = fit._plot_matrices(kw.get('y_p_threshold',.05))
            np.testing.assert_array_equal(s.iloc[-1,:4],expected)
            np.testing.assert_array_equal(w.iloc[-1,:4],original.iloc[-1,:4]*expected)
            self.assertTrue(w.iloc[:-1].equals(original.iloc[:-1]))
            for binary in (True,False):
                fig = fit.plot_heatmap(binary=binary,**kw)
                plt.close(fig)
            fig = fit.plot_dag(**kw)
            from matplotlib.patches import FancyArrowPatch
            arrows = [a for a in fig.axes[0].patches
                      if isinstance(a, FancyArrowPatch)]
            self.assertEqual(len(arrows), sum(expected) + 1)
            plt.close(fig)
        for bad in [-1,0,1.1,np.nan,True,'0.05']:
            with self.assertRaises(ValueError): fit.plot_heatmap(y_p_threshold=bad)
        self.assertTrue(original.equals(fit.adjacency_))
        self.assertTrue(support.equals(fit.graph_support_))
        self.assertTrue(before.equals(fit.summary()))
