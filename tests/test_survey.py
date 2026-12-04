import unittest
import warnings

import numpy as np
import scipy.linalg
import statsmodels.api as sm
from statsmodels.stats.weightstats import DescrStatsW
from statsmodels.tools.sm_exceptions import SpecificationWarning

from tests.fake_data import fake_frame
from twinprior import survey


def simulated(n=600, seed=1):
    rng = np.random.default_rng(seed)
    X = sm.add_constant(rng.normal(size=(n, 2)))
    p = 1 / (1 + np.exp(-(X @ np.array([-0.5, 0.8, -0.4]))))
    y = (rng.random(n) < p).astype(float)
    w = rng.uniform(500, 5000, n)
    return X, y, w


class FitLogitTest(unittest.TestCase):
    def test_equals_statsmodels_weighted_glm(self):
        X, y, w = simulated()
        # reference: raw (unscaled) var_weights, a different weighting route
        reference = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(tol=1e-12)
        np.testing.assert_allclose(survey.fit_logit(X, y, w), reference.params, rtol=1e-6)

    def test_unweighted(self):
        X, y, _ = simulated()
        reference = sm.Logit(y, X).fit(disp=0)
        np.testing.assert_allclose(survey.fit_logit(X, y), reference.params, rtol=1e-6)

    def test_weights_scale_free(self):
        X, y, w = simulated()
        np.testing.assert_allclose(survey.fit_logit(X, y, w), survey.fit_logit(X, y, 7 * w))


class DesignVcovTest(unittest.TestCase):
    def test_one_stratum_matches_cluster_robust(self):
        X, y, w = simulated()
        psu = np.repeat(np.arange(30), 20)
        stratum = np.zeros(len(y))
        params = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(tol=1e-12).params
        mine = survey.design_vcov(X, y, params, w, stratum, psu)
        # statsmodels CRV1 without its small-sample factor is
        # H^-1 (sum_g s_g s_g') H^-1; the survey formula adds G / (G - 1) and
        # centres the PSU totals, whose mean is 0 at the maximum.
        # statsmodels warns that weights are not fully supported with a
        # robust cov_type; the sandwich itself uses the weighted scores and
        # Hessian, which is what is compared here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SpecificationWarning)
            reference = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit(
                tol=1e-12, cov_type="cluster",
                cov_kwds={"groups": psu, "use_correction": False},
            )
        groups = 30
        np.testing.assert_allclose(mine, reference.cov_params() * groups / (groups - 1), rtol=1e-6)

    def test_needs_two_psus(self):
        X, y, w = simulated(n=40)
        with self.assertRaises(ValueError):
            survey.design_vcov(X, y, np.zeros(3), w, np.zeros(40), np.ones(40))


class BrrTest(unittest.TestCase):
    def test_hadamard_equals_scipy(self):
        for size in (1, 2, 4, 16):
            np.testing.assert_array_equal(survey.hadamard(size), scipy.linalg.hadamard(size))

    def test_replicate_weights(self):
        frame = fake_frame(n=400, strata=15)
        replicates = survey.fay_brr_weights(frame, rho=0.5)
        self.assertEqual(len(replicates), 16)
        w = frame["weight"].to_numpy()
        factors = np.array([r / w for r in replicates])
        self.assertTrue(set(np.round(factors.ravel(), 12)) <= {0.5, 1.5})
        # every PSU is up in half of the replicates and down in the other half
        np.testing.assert_allclose(factors.mean(axis=0), 1.0)
        # both PSUs of a stratum always move in opposite directions
        first = (frame["stratum"] == 173).to_numpy()
        np.testing.assert_allclose(factors[:, first & (frame["psu"] == 1).to_numpy()][:, 0]
                                   + factors[:, first & (frame["psu"] == 2).to_numpy()][:, 0], 2.0)

    def test_follows_hadamard_columns(self):
        frame = fake_frame(n=400, strata=15)
        replicates = survey.fay_brr_weights(frame, rho=0.3)
        H = scipy.linalg.hadamard(16)
        w = frame["weight"].to_numpy()
        for k, h in enumerate(range(173, 188)):
            row = np.flatnonzero((frame["stratum"] == h).to_numpy() & (frame["psu"] == 1).to_numpy())[0]
            for r in range(16):
                expected = 1.7 if H[r, k + 1] == 1 else 0.3
                self.assertAlmostEqual(replicates[r][row] / w[row], expected)

    def test_rejects_stratum_with_one_psu(self):
        frame = fake_frame(n=100, strata=2)
        frame.loc[frame["stratum"] == 173, "psu"] = 1
        with self.assertRaises(ValueError):
            survey.fay_brr_weights(frame)

    def test_brr_ci_hand_case(self):
        se, lower, upper = survey.brr_ci([1.0, 3.0], 2.0, rho=0.5, df=1)
        # V = (1 + 1) / (2 * 0.25) = 4
        self.assertAlmostEqual(float(se), 2.0)
        t = scipy.stats.t.ppf(0.975, 1)
        self.assertAlmostEqual(float(lower), 2.0 - 2.0 * t)
        self.assertAlmostEqual(float(upper), 2.0 + 2.0 * t)

    def test_brr_ci_default_df(self):
        se, lower, upper = survey.brr_ci(np.full(16, 1.0), 1.0)
        self.assertEqual(float(se), 0.0)


class WeightedQuantileTest(unittest.TestCase):
    def test_hand_cases(self):
        x, w = [1, 2, 3, 4], [1, 1, 1, 1]
        self.assertEqual(survey.weighted_quantile(x, w, 0.5), 2.5)   # exactly half
        self.assertEqual(survey.weighted_quantile(x, w, 0.3), 2.0)
        self.assertEqual(survey.weighted_quantile(x, w, 0.0), 1.0)
        self.assertEqual(survey.weighted_quantile(x, w, 1.0), 4.0)
        self.assertEqual(survey.weighted_quantile([1, 2, 3], [1, 1, 8], 0.5), 3.0)
        # ties are pooled
        self.assertEqual(survey.weighted_quantile([5, 1, 5], [1, 2, 1], 0.5), 3.0)

    def test_array_of_probabilities(self):
        result = survey.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], [0.25, 0.5])
        np.testing.assert_allclose(result, [1.5, 2.5])

    def test_equals_descrstatsw(self):
        rng = np.random.default_rng(3)
        probs = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
        for x, w in [
            (rng.normal(size=300), rng.uniform(1, 10, 300)),
            (rng.integers(0, 6, 200).astype(float), rng.integers(1, 4, 200).astype(float)),
        ]:
            reference = DescrStatsW(x, weights=w).quantile(probs, return_pandas=False)
            np.testing.assert_allclose(survey.weighted_quantile(x, w, probs), reference)


if __name__ == "__main__":
    unittest.main()
