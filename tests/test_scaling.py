"""Tests for separation of the learning and inference scales."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from hime import HIME
from hime.ols import fit_ols


def data():
    rng = np.random.default_rng(615)
    n = 500
    c1 = rng.normal(20, 7, n)
    c2 = rng.integers(1, 4, n)
    x1 = rng.normal(15, 3, n) + .15*c1
    x2 = 11 + .6*x1 + rng.normal(0, 2, n)
    m1 = 70 + 2*x1 + 3*x2 + rng.normal(0, 7, n)
    m2 = 14 + .08*m1 - .4*x2 + rng.normal(0, 2, n)
    y = 3200 + 5*x1 + 9*x2 + 6*m1 - 35*m2 + rng.normal(0, 150, n)
    C = pd.DataFrame({"C_cont": c1, "education": c2})
    X = pd.DataFrame({"X1": x1, "X2": x2})
    M = pd.DataFrame({"M1": m1, "M2": m2})
    Y = pd.Series(y, name="birth_weight")
    S = pd.DataFrame(
        [[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0]],
        index=[*X, *M], columns=[*X, *M],
    )
    return C, X, M, Y, S


class TestLearningScale(unittest.TestCase):
    def test_learning_inputs_are_scaled_and_refit_is_original(self):
        C, X, M, Y, S = data()
        # All X/M residuals must be scaled, including originally binary
        # columns. C must stay as supplied.
        C["binary"] = (C["C_cont"] > 20).astype(int)
        X["X2"] = (X["X2"] > X["X2"].median()).astype(int)
        M["M2"] = (M["M2"] > M["M2"].median()).astype(int)
        saved = tuple(a.copy() for a in [C, X, M, Y])
        W = S.to_numpy().T.astype(float)
        with patch("hime.dag._notears_constrained", return_value=W) as opt, \
             patch("hime.dag.fit_ols", wraps=fit_ols) as ols:
            fitted = HIME(standardize_dag=True).fit(X, M, Y, C)
        # Actual array received by NOTEARS, not merely preprocessed X/M.
        learned = opt.call_args.args[0]
        cc = np.column_stack([np.ones(len(C)), C])
        raw = np.column_stack([X, M])
        residual = raw - cc @ np.linalg.lstsq(cc, raw, rcond=None)[0]
        expected = residual.copy()
        for j in range(raw.shape[1]):
            expected[:, j] = (residual[:, j] - residual[:, j].mean()) / residual[:, j].std(ddof=1)
        np.testing.assert_allclose(learned, expected, atol=1e-10)
        np.testing.assert_allclose(learned.std(axis=0, ddof=1), 1)
        np.testing.assert_allclose(learned.mean(axis=0), 0, atol=1e-12)
        self.assertGreater(np.max(np.abs(learned[:, [1, 3]] - residual[:, [1, 3]])), 1e-3)
        # Distinguish post-adjustment SD from pre-adjustment SD.
        self.assertGreater(np.max(np.abs(learned[:, 0] - residual[:, 0]/raw[:, 0].std(ddof=1))), 1e-3)
        self.assertGreater(np.unique(learned[:, 1]).size, 2)
        self.assertGreater(np.unique(learned[:, 3]).size, 2)
        for call in ols.call_args_list[:4]:
            np.testing.assert_array_equal(call.args[0], C)
        self.assertEqual(set(fitted.dag_standardized_columns_), {"X1", "X2", "M1", "M2"})
        Z = np.hstack([X, M])
        cc = np.column_stack([np.ones(len(C)), C])
        yy = Y.to_numpy()
        expected = np.linalg.lstsq(np.hstack([cc,Z]), yy, rcond=None)[0][-4:]
        np.testing.assert_allclose(fitted.adjacency_.iloc[-1, :-1], expected)
        for k in range(4):
            pa = np.flatnonzero(S.iloc[k].to_numpy())
            if pa.size:
                expected_k = np.linalg.lstsq(np.hstack([cc,Z[:,pa]]),
                                              Z[:,k], rcond=None)[0][-len(pa):]
                np.testing.assert_allclose(fitted.adjacency_.iloc[k,pa], expected_k)
        np.testing.assert_array_equal(fitted.graph_support_.iloc[:-1,:-1], S)
        for a, before in zip([C,X,M,Y], saved):
            np.testing.assert_array_equal(a, before)

    def test_no_standardization_preserves_learning_input(self):
        C, X, M, Y, S = data()
        X["X2"] = (X["X2"] > X["X2"].median()).astype(int)
        M["M2"] = (M["M2"] > M["M2"].median()).astype(int)
        with patch("hime.dag._notears_constrained", return_value=S.to_numpy().T.astype(float)) as opt:
            fitted = HIME(standardize_dag=False).fit(X,M,Y,C)
        cc = np.column_stack([np.ones(len(C)), C])
        Z = np.column_stack([X, M])
        expected = Z - cc @ np.linalg.lstsq(cc, Z, rcond=None)[0]
        np.testing.assert_allclose(opt.call_args.args[0], expected, atol=1e-10)
        self.assertEqual(fitted.dag_standardized_columns_, ())

    def test_no_scaling_covariate_affine_invariance(self):
        C, X, M, Y, S = data()
        with patch("hime.dag._notears_constrained", return_value=S.to_numpy().T.astype(float)) as opt:
            a = HIME().fit(X,M,Y,C)
            original = opt.call_args.args[0].copy()
            b = HIME().fit(X,M,Y,C*[2.0,3.0]+[200,-20])
            recoded = opt.call_args.args[0]
        np.testing.assert_allclose(original, recoded, atol=1e-10)
        np.testing.assert_allclose(a.adjacency_,b.adjacency_,atol=1e-10)
        np.testing.assert_allclose(a.summary()[["estimate","se"]],b.summary()[["estimate","se"]],atol=1e-10)

    def test_fixed_support_scale_equivariance_all_effects(self):
        C, X, M, Y, S = data()
        z = lambda a:(a-a.mean())/a.std(ddof=1)
        with patch("hime.dag._learn_xm_dag", side_effect=AssertionError("must not learn")):
            raw = HIME(standardize_dag=True).fit(X,M,Y,C,dag_support=S)
            std = HIME(standardize_dag=False).fit(
                z(X),z(M),z(Y),z(C),dag_support=S)
        self.assertEqual(raw.dag_source_,"supplied")
        self.assertEqual(raw.dag_standardized_columns_,())
        r,s=raw.summary(),std.summary()
        factor = Y.std(ddof=1)/X.std(ddof=1).loc[s["exposure"]].to_numpy()
        cols = ["estimate","se","ci_lower","ci_upper"]
        np.testing.assert_allclose(r[cols],s[cols].mul(factor,axis=0),rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(r.p_value,s.p_value,rtol=1e-10,atol=1e-10)
        pd.testing.assert_series_equal(r.reject_zero,s.reject_zero)
        scales = np.r_[X.std(ddof=1), M.std(ddof=1), Y.std(ddof=1)]
        np.testing.assert_allclose(raw.adjacency_,std.adjacency_.to_numpy()
                                   * scales[:,None]/scales[None,:],rtol=1e-10,atol=1e-10)

    def test_support_validation(self):
        C,X,M,Y,S = data()
        with self.assertRaises(ValueError):
            HIME().fit(X,M,Y,C,dag_support=S.iloc[::-1])
        bad = S.copy()
        bad.iloc[0,2] = 1
        with self.assertRaises(ValueError):
            HIME().fit(X,M,Y,C,dag_support=bad)
        cyclic = S.copy()
        cyclic.iloc[0,1] = 1
        with self.assertRaises(RuntimeError):
            HIME().fit(X,M,Y,C,dag_support=cyclic)
        with self.assertRaises(ValueError):
            HIME().fit(X,M,Y,C,dag_support=2*S)
        with self.assertRaises(TypeError):
            HIME(dag_unscaled=["education"])
        with self.assertRaises(ValueError):
            HIME(standardize_dag="yes")

    def test_covariate_residualization_with_intercept(self):
        from hime.dag import _learn_xm_dag
        C, X, M, _Y, S = data()
        with patch("hime.dag._notears_constrained",return_value=S.to_numpy().T.astype(float)) as opt:
            _learn_xm_dag(C.to_numpy(), X.to_numpy(), M.to_numpy())
        actual=opt.call_args.args[0]
        W=np.column_stack([np.ones(len(C)),C])
        Z=np.column_stack([X,M])
        expected=Z-W@np.linalg.lstsq(W,Z,rcond=None)[0]
        np.testing.assert_allclose(actual,expected,atol=1e-10)
        np.testing.assert_allclose(actual.mean(axis=0),0,atol=1e-12)
        self.assertTrue(actual.flags.c_contiguous)

    def test_translation_invariance_fixed_graph(self):
        C,X,M,Y,S=data()
        a=HIME().fit(X,M,Y,C,dag_support=S)
        b=HIME().fit(X+[100,-39],M+[82,-111],Y+2300,C+[400,-7],dag_support=S)
        cols=["estimate","se","ci_lower","ci_upper"]
        np.testing.assert_allclose(a.summary()[cols],b.summary()[cols],atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(a.adjacency_,b.adjacency_,atol=1e-8,rtol=1e-8)

    def test_fresh_learning(self):
        C,X,M,Y,_=data()
        a=HIME(lambda1=.1,dag_threshold=.12,standardize_dag=True).fit(X,M,Y,C)
        self.assertEqual(a.dag_source_,"learned")
        self.assertTrue(np.isfinite(a.summary()[["estimate","se"]]).all().all())


if __name__ == "__main__":
    unittest.main()
