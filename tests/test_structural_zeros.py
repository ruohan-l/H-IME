"""Path eligibility and zero-variance reporting, without modifying IF formulas."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import norm

from hime import HIME
from hime.effects import PathRegressions
from hime.inference import infer_product


class TestStructuralZeros(unittest.TestCase):
    def chain_data(self):
        rng = np.random.default_rng(917)
        n = 250
        C = rng.normal(size=(n, 1))
        a = rng.normal(size=n) + C[:, 0]
        b = .8*a + rng.normal(size=n)
        c = .5*b + rng.normal(size=n)
        d = rng.normal(size=n)
        X = pd.DataFrame(dict(A=a, B=b, C=c, D=d))
        M = pd.DataFrame(dict(M1=.7*c+rng.normal(size=n),
                              M2=.4*b+rng.normal(size=n)))
        Y = pd.Series(3000+50*M.M1-20*M.M2+rng.normal(size=n), name="Y")
        S = pd.DataFrame(0, index=[*X,*M], columns=[*X,*M])
        S.loc["B","A"] = S.loc["C","B"] = 1
        S.loc["M1","C"] = S.loc["M2","B"] = 1
        return X,M,Y,C,S

    def test_descendants_and_reverse_paths(self):
        X,M,Y,C,S = self.chain_data()
        with patch.object(PathRegressions, "type2", autospec=True,
                          side_effect=PathRegressions.type2) as type2, \
             patch.object(PathRegressions, "type3", autospec=True,
                          side_effect=PathRegressions.type3) as type3:
            model = HIME().fit(X,M,Y,C,dag_support=S)
        allowed = {(0,1),(0,2),(1,2)}
        self.assertEqual({tuple(c.args[1:]) for c in type2.call_args_list}, allowed)
        self.assertEqual({tuple(c.args[1:]) for c in type3.call_args_list},
                         {(i,k,j) for i,k in allowed for j in range(2)})
        visible = model.summary()
        full = model.summary(include_structural_zeros=True)
        pd.testing.assert_frame_equal(full, model.results_)
        self.assertEqual(visible.groupby("type").size().to_dict(),
                         {"Type I":8,"Type II":3,"Type III":6})
        self.assertEqual(full.groupby("type").size().to_dict(),
                         {"Type I":8,"Type II":12,"Type III":24})
        # A -> C is indirect and retained; C -> A and D pairs are skipped.
        self.assertEqual(set(zip(model.summary("Type II").exposure,
                                 model.summary("Type II").intermediate_exposure)),
                         {("A","B"),("A","C"),("B","C")})
        zeros = full.loc[full.inference_status == "structural_zero"]
        self.assertEqual(len(zeros),27)
        np.testing.assert_array_equal(zeros[["estimate","se","ci_lower","ci_upper"]],
                                      np.zeros((27,4)))
        self.assertTrue(zeros.p_value.isna().all())
        self.assertTrue((~zeros.reject_zero).all())
        self.assertTrue(zeros.path_coefficient_2.isna().all())
        self.assertFalse((visible.inference_status == "structural_zero").any())
        pd.testing.assert_frame_equal(model.summary("Type I"),
                                      full.loc[full.type == "Type I"])

    def test_every_positive_se_has_wald_p_value(self):
        # Force a strictly positive, very small SE to isolate the reporting
        # behavior from data scale and any graph-optimization issues.
        X,M,Y,C,S = self.chain_data()
        X,M=X[["A"]],M[["M1"]]
        S=S.loc[["A","M1"],["A","M1"]]
        effect,se=3e-15,1e-15
        with patch("hime.model.infer_product", return_value=(
                (1.,effect,effect),effect-1.96*se,effect+1.96*se,se)):
            result=HIME().fit(X,M,Y,C,dag_support=S).summary().iloc[0]
        self.assertAlmostEqual(result.p_value,2*norm.sf(3),places=14)
        self.assertEqual(result.inference_status,"ok")
        self.assertTrue(result.reject_zero)
        with self.assertRaises(TypeError):
            HIME(se_tol=1e-12)

    def test_exact_zero_se_does_not_reject_zero(self):
        X,M,Y,C,S = self.chain_data()
        X,M=X[["A"]],M[["M1"]]
        S=S.loc[["A","M1"],["A","M1"]]
        with patch("hime.model.infer_product", return_value=((0.,0.,0.),0.,0.,0.)):
            r=HIME().fit(X,M,Y,C,dag_support=S).summary().iloc[0]
        self.assertTrue(np.isnan(r.p_value))
        self.assertEqual(r.inference_status,"zero_se")
        self.assertFalse(r.reject_zero)
        # This is an admissible Type I null, not a filtered structural zero.
        self.assertEqual(r.estimate,0.)

    def test_product_rule_unchanged_for_degenerate_configurations(self):
        z1=np.array([1.,-2.,3.])
        z2=np.array([-1.,1.,2.])
        z3=np.array([3.,1.,-1.])
        for a,b,c in [(0.,2.,3.),(0.,0.,3.),(0.,0.,0.),(1e-20,2e-20,3.)]:
            parts=((a,z1),(b,z2),(c,z3))
            _,lo,hi,se=infer_product(parts)
            expected=np.linalg.norm(b*c*z1+a*c*z2+a*b*z3)/3
            self.assertEqual(se,expected)
            self.assertEqual(lo,a*b*c-1.96*expected)
            self.assertEqual(hi,a*b*c+1.96*expected)


if __name__=="__main__":
    unittest.main()
