import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests.fake_data import fake_frame
from twinprior import config, models, survey, synth

BINARY = ("sex", "bp_pills", "diabetes", "bmi_over_30", "high_bp", "high_chol")
CHECK_ROWS = [
    "prevalence_diabetes", "prevalence_bp_pills", "prevalence_low_income",
    "prevalence_bmi_over_30", "prevalence_high_bp", "prevalence_high_chol",
    "or_diabetes_low_income", "or_diabetes_bp_pills",
    "or_diabetes_bmi_over_30", "or_diabetes_high_bp", "or_diabetes_high_chol",
]


class SynthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fake_frame(n=1500, strata=15)
        cls.params = synth.fit(cls.frame)
        cls.population = synth.draw(cls.params, n=2000, seed=7)

    def test_columns_and_dtypes(self):
        self.assertEqual(list(self.population.columns), list(synth.COLUMNS))
        self.assertEqual(self.population["income_group"].dtype, object)
        for column in ("age",) + BINARY:
            self.assertEqual(self.population[column].dtype, np.float64, column)
        self.assertEqual(self.population["person_id"].iloc[0], "S00001")
        self.assertTrue(self.population["person_id"].is_unique)

    def test_valid_values(self):
        pop = self.population
        self.assertEqual(len(pop), 2000)
        self.assertFalse(pop.isna().any().any())
        self.assertTrue(pop["age"].between(config.ADULT_AGE, 80).all())
        self.assertTrue((pop["age"] == pop["age"].round()).all())
        self.assertTrue(set(pop["income_group"]) <= {"low", "middle", "high"})
        for column in BINARY:
            self.assertTrue(set(pop[column]) <= {0.0, 1.0}, column)

    def test_same_seed_same_people(self):
        again = synth.draw(self.params, n=2000, seed=7)
        pd.testing.assert_frame_equal(again, self.population)
        other = synth.draw(self.params, n=2000, seed=8)
        self.assertFalse(other.drop(columns="person_id").equals(
            self.population.drop(columns="person_id")))

    def test_params_survive_json(self):
        params = json.loads(json.dumps(self.params))
        pd.testing.assert_frame_equal(synth.draw(params, n=2000, seed=7), self.population)

    def test_parameters_are_aggregate(self):
        shares = [row["share"] for row in self.params["age_sex"]]
        self.assertAlmostEqual(sum(shares), 1.0)
        for cell, groups in self.params["income_given_cell"].items():
            self.assertAlmostEqual(sum(groups.values()), 1.0, msg=cell)
        self.assertEqual([step for step, _ in synth.STEPS], list(self.params["models"]))
        self.assertIn("diabetes_x_old", self.params["models"]["high_chol"]["columns"])
        self.assertIn("bp_pills_x_diabetes", self.params["models"]["high_bp"]["columns"])

    def test_no_identifiers(self):
        self.assertNotIn("SEQN", self.population.columns)
        self.assertNotIn("SEQN", json.dumps(self.params))
        for column in ("weight", "stratum", "psu"):
            self.assertNotIn(column, self.population.columns)

    def test_refit_recovers_a_step(self):
        # Refitting step 3 (pills given cell and income) on a large draw
        # gives back the fitted coefficients.
        big = synth.draw(self.params, n=100000, seed=3)
        model = self.params["models"]["bp_pills"]
        X = synth._design(big, synth._cell_dummies(big), dict(synth.STEPS)["bp_pills"])
        self.assertEqual(list(X.columns), model["columns"])
        refit = survey.fit_logit(X, big["bp_pills"], np.ones(len(big)))
        np.testing.assert_allclose(np.asarray(refit), np.asarray(model["params"]), atol=0.1)

    def test_follows_the_fitted_model(self):
        # With many people the drawn diabetes share is close to the weighted one.
        sample = synth.analysis_sample(self.frame)
        expected = np.average(sample["diabetes"], weights=sample["weight"])
        big = synth.draw(self.params, n=20000, seed=1)
        self.assertAlmostEqual(big["diabetes"].mean(), expected, delta=0.03)

    def test_loader_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            table = pd.DataFrame({"statistic": ["x"]})
            synth.save(self.population, self.params, table, folder)
            loaded = synth.load_population(Path(folder) / "population.csv")
        pd.testing.assert_frame_equal(loaded.drop(columns="weight"), self.population)
        self.assertTrue((loaded["weight"] == 1.0).all())
        bank = models.fit_bank(loaded, config.KNOWLEDGE_SETS, config.INDICATORS)
        self.assertEqual(bank.model(config.RICH_KNOWLEDGE, ()).n, len(loaded))

    def test_check_table(self):
        table = synth.check(self.frame, self.population)
        self.assertEqual(list(table.columns),
                         ["statistic", "nhanes", "ci_low", "ci_high", "synthetic", "inside"])
        self.assertEqual(table["statistic"].tolist(), CHECK_ROWS)
        self.assertTrue((table["ci_low"] < table["nhanes"]).all())
        self.assertTrue((table["nhanes"] < table["ci_high"]).all())
        expected = (table["ci_low"] <= table["synthetic"]) & (table["synthetic"] <= table["ci_high"])
        self.assertEqual(table["inside"].tolist(), expected.tolist())
        low = (self.population["income_group"] == "low").mean()
        self.assertAlmostEqual(table.set_index("statistic").loc["prevalence_low_income", "synthetic"],
                               low)

    def test_main_writes_files(self):
        manifest = pd.DataFrame([{"name": "DEMO_L", "bytes": 1, "sha256": "0" * 64}])
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("twinprior.nhanes.download") as download, \
                mock.patch("twinprior.nhanes.load_raw"), \
                mock.patch("twinprior.nhanes.build_frame", return_value=self.frame), \
                mock.patch("twinprior.nhanes.file_manifest", return_value=manifest), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(synth.main(out_dir=folder, n=500, seed=3), 0)
            folder = Path(folder)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["check.csv", "params.json", "population.csv"])
            params = json.loads((folder / "params.json").read_text())
            self.assertEqual((params["seed"], params["n"]), (3, 500))
            self.assertEqual(len(synth.load_population(folder / "population.csv")), 500)
            self.assertEqual(len(pd.read_csv(folder / "check.csv")), len(CHECK_ROWS))
        download.assert_called_once()
        self.assertIn("statistics inside the NHANES 95% CI", out.getvalue())


if __name__ == "__main__":
    unittest.main()
