import json
import unittest

import numpy as np
import statsmodels.api as sm

from tests.fake_data import fake_frame
from twinprior import features, models

BASE = ("age", "sex")
RICH = ("age", "sex", "income", "bp_pills")
INDICATORS = ("bmi_over_30", "high_bp", "high_chol")


class LogitModelTest(unittest.TestCase):
    def test_prob_equals_statsmodels_predict(self):
        frame = fake_frame()
        X, names = features.design_matrix(frame, RICH, ["high_bp", "bmi_over_30"])
        complete = X.notna().all(axis=1)
        X, y, w = X[complete], frame["diabetes"][complete], frame["weight"][complete]
        fitted = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w).fit()
        model = models.LogitModel(names, fitted.params.to_numpy())
        expected = fitted.predict(X)
        for i in range(0, len(X), 97):
            row = X.iloc[i].to_dict()
            self.assertAlmostEqual(model.prob(row), expected.iloc[i], places=12)

    def test_logodds(self):
        model = models.LogitModel(["const", "x"], [-1.0, 2.0])
        self.assertEqual(model.logodds({"const": 1.0, "x": 0.75}), 0.5)
        self.assertAlmostEqual(model.prob({"const": 1.0, "x": 0.75}), 1 / (1 + np.exp(-0.5)))

    def test_prob_extreme_values(self):
        model = models.LogitModel(["const"], [-1000.0])
        self.assertEqual(model.prob({"const": 1.0}), 0.0)
        self.assertEqual(models.LogitModel(["const"], [1000.0]).prob({"const": 1.0}), 1.0)


class ModelBankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fake_frame()
        cls.bank = models.fit_bank(cls.frame, [BASE, RICH], INDICATORS)

    def test_one_model_per_knowledge_and_subset(self):
        self.assertEqual(len(self.bank.models), 2 * 8)
        self.assertIn((BASE, ()), self.bank.models)
        self.assertIn((RICH, INDICATORS), self.bank.models)

    def test_one_common_sample(self):
        used = ["diabetes", "age", "sex", "income_group", "bp_pills", *INDICATORS, "weight"]
        expected = int(self.frame[used].notna().all(axis=1).sum())
        self.assertLess(expected, len(self.frame))  # the fake data has gaps
        for model in self.bank.models.values():
            self.assertEqual(model.n, expected)

    def test_drops_zero_weight(self):
        frame = self.frame.copy()
        frame.loc[frame.index[:10], "weight"] = 0.0
        sample = models.common_sample(frame, [BASE, RICH], INDICATORS)
        self.assertFalse((sample["weight"] <= 0).any())

    def test_cell_means_agree_across_knowledge(self):
        # Every model has saturated age x sex cells, so within each cell the
        # weighted mean of P(D | age, sex, z) equals P(D | age, sex).
        sample = models.common_sample(self.frame, [BASE, RICH], INDICATORS)
        people = sample.to_dict("records")
        base = np.array([self.bank.prob(BASE, {}, p) for p in people])
        rich = np.array([self.bank.prob(RICH, {}, p) for p in people])
        cells = [features.cell_name(p["age"], p["sex"]) for p in people]
        w = sample["weight"].to_numpy()
        for cell in set(cells):
            inside = np.array([c == cell for c in cells])
            self.assertTrue(np.allclose(base[inside], base[inside][0]))
            self.assertAlmostEqual(np.average(rich[inside], weights=w[inside]),
                                   base[inside][0], delta=1e-8)

    def test_fit_equals_direct_fit(self):
        sample = models.common_sample(self.frame, [BASE, RICH], INDICATORS)
        X, _ = features.design_matrix(sample, RICH, ["high_bp"])
        reference = sm.GLM(sample["diabetes"], X, family=sm.families.Binomial(),
                           var_weights=sample["weight"]).fit(tol=1e-12)
        np.testing.assert_allclose(self.bank.model(RICH, ["high_bp"]).params,
                                   reference.params, rtol=1e-6)

    def test_bank_prob(self):
        person = {"age": 67, "sex": 1, "income_group": "low", "bp_pills": 1}
        released = {"high_bp": 1, "bmi_over_30": 0}
        row = features.encode({**person, **released}, RICH, released)
        expected = self.bank.model(RICH, released).prob(row)
        self.assertEqual(self.bank.prob(RICH, released, person), expected)
        # the rich recipient's estimate differs from the base one
        self.assertNotAlmostEqual(self.bank.prob(BASE, released, person), expected)

    def test_json_round_trip(self):
        text = json.dumps(self.bank.to_dict())
        again = models.ModelBank.from_dict(json.loads(text))
        self.assertEqual(again.models.keys(), self.bank.models.keys())
        person = {"age": 45, "sex": 0, "income_group": "middle", "bp_pills": 0}
        for knowledge in (BASE, RICH):
            for released in ({}, {"high_chol": 1}, {"bmi_over_30": 1, "high_bp": 0, "high_chol": 1}):
                self.assertEqual(again.prob(knowledge, released, person),
                                 self.bank.prob(knowledge, released, person))
        self.assertEqual(again.model(BASE, []).n, self.bank.model(BASE, []).n)


if __name__ == "__main__":
    unittest.main()
